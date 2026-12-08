//! Training loop of Logos-Cortex (feature `gpu`).
//!
//! - CPU: `streams` readers, each with its own stream state over the shared context tables.
//!   For every window of `window` steps they compute, before each byte, the table features
//!   and distributions (the cortex's inputs), let the linear mixer learn (tables-only
//!   reference kept in the same brain), read the byte and add it to the table counts (logged;
//!   the logs are applied after the window).
//! - GPU: the window is trained in micro-batches of `micro` streams (forward, loss, backward,
//!   clipping, one AdamW step each), while the CPU already prepares the next window.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, DeviceRepr, PinnedHostSlice, ValidAsZeroBits};
use rayon::prelude::*;

use crate::context_tables::TableLog;
use crate::cortex::{self, Cortex, Dims, FLAG_VALID, K_TABLES};
use crate::cortex_gpu::{Batch, GpuCortex, Hyper};
use crate::memory::{BYTE_VOCAB, Memory};
use crate::trainer::{LogosTrainer, MixCursor, TrainLimits, WeightedSource, next_mixed_sample};

/// Options of `logos entrenar --cortex`.
#[derive(Clone, Copy, Debug)]
pub struct CortexOptions {
    pub streams: usize,
    pub micro: usize,
    pub window: usize,
    /// Number of GRU layers when creating a new `CRT3` cortex (`--capas`).
    pub layers: usize,
    /// Hidden dimension when creating a new `CRT3` cortex (`--dim`).
    pub dim: usize,
    pub hyper: Hyper,
    /// Probability of hiding the 24 and 48-byte contexts from the cortex at a step.
    pub table_dropout: f32,
    /// Linear warm-up of the learning rate, in optimizer steps (`None` = scaled with width `d`:
    /// `200 * (d / 512)` so 512→200, 1024→400, 1280→500, 1536→600).
    pub warmup: Option<u64>,
    pub seed: u64,
    pub tf32: bool,
    /// Loss weight of the first `answer_span` bytes of every answer (`--peso-respuesta`).
    pub answer_weight: f32,
    pub answer_span: usize,
    /// Loss weight of the question bytes (`--peso-pregunta`). 0.25: the first 16 answer bytes
    /// improve 0.07-0.09 BPB with two seeds at 20 MB, at no clear cost (DISENO_CORTEX.md).
    pub prompt_weight: f32,
    /// Layers that receive the question vector in a new cortex (see `Dims::q`).
    pub q_layers: usize,
}

impl Default for CortexOptions {
    fn default() -> Self {
        Self {
            streams: 512,
            micro: 128,
            window: 64,
            layers: Dims::DEFAULT.l,
            dim: Dims::DEFAULT.d,
            hyper: Hyper::default(),
            table_dropout: 0.15,
            warmup: None,
            seed: 1,
            tf32: true,
            q_layers: 1,
            answer_weight: 1.0,
            answer_span: 64,
            prompt_weight: 0.25,
        }
    }
}

impl CortexOptions {
    /// Effective AdamW warm-up steps: explicit `--warmup` if given, otherwise scaled linearly
    /// with hidden width `d` (`200` at `d=512`, `400` at `d=1024`, `500` at `d=1280`, `600` at `d=1536`).
    pub fn effective_warmup(&self, dims: Dims) -> u64 {
        self.warmup
            .unwrap_or_else(|| ((200u64 * dims.d as u64) / 512).max(200))
            .max(1)
    }
}

/// Allocates page-locked, CPU-cacheable host memory (`flags = 0`, NOT write-combined so host
/// random writes and `flags`/`weight` reads stay fast) and initializes every element to `val`.
fn alloc_pinned_filled<T: DeviceRepr + ValidAsZeroBits + Copy>(ctx: &Arc<CudaContext>, len: usize, val: T) -> Result<PinnedHostSlice<T>> {
    // SAFETY: `alloc_pinned_with_flags` returns uninitialized page-locked host memory; we
    // immediately initialize every element with `fill(val)` before returning it.
    let mut buf = unsafe { ctx.alloc_pinned_with_flags::<T>(len, 0) }.context("no se pudo reservar memoria host pineada CUDA")?;
    buf.as_mut_slice()?.fill(val);
    Ok(buf)
}

/// Inputs of one window for all streams in CUDA page-locked host memory, laid out micro-batch
/// by micro-batch and time-major inside each one (`row = mb * (micro * window) + t * micro + j`).
/// `logp` is packed as IEEE-754 `f16` (`u16`) to halve pinned host RAM and PCIe transfer time.
struct HostWindow {
    in_byte: PinnedHostSlice<i32>,
    target: PinnedHostSlice<i32>,
    flags: PinnedHostSlice<i32>,
    feat: PinnedHostSlice<f32>,
    logp: PinnedHostSlice<u16>,
    weight: PinnedHostSlice<f32>,
    bytes: u64,
}

impl HostWindow {
    fn new(ctx: &Arc<CudaContext>, rows: usize, f: usize) -> Result<Self> {
        let uniform_f16 = cortex::f32_to_f16(-(BYTE_VOCAB as f32).ln());
        Ok(Self {
            in_byte: alloc_pinned_filled(ctx, rows, 0)?,
            target: alloc_pinned_filled(ctx, rows, 0)?,
            flags: alloc_pinned_filled(ctx, rows, 0)?,
            feat: alloc_pinned_filled(ctx, rows * f, 0.0)?,
            logp: alloc_pinned_filled(ctx, rows * K_TABLES * BYTE_VOCAB, uniform_f16)?,
            weight: alloc_pinned_filled(ctx, rows, 1.0)?,
            bytes: 0,
        })
    }
}

/// Raw pointer that rayon tasks may share: every stream writes only its own rows.
#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

/// Reads `window` bytes of every stream into `w` (skips the legacy linear mixer, which
/// `--cortex` does not use). Packs `logp` into IEEE-754 `f16` (`u16`).
fn produce(readers: &mut [Memory], carry: &[Vec<u8>], w: &mut HostWindow, opts: &CortexOptions, dims: Dims, feat_v3: bool, step0: u64) -> Result<()> {
    let (micro, window, f) = (opts.micro, opts.window, dims.f);
    let kv = K_TABLES * BYTE_VOCAB;
    let ptrs = (
        SyncPtr(w.in_byte.as_mut_ptr()?),
        SyncPtr(w.target.as_mut_ptr()?),
        SyncPtr(w.flags.as_mut_ptr()?),
        SyncPtr(w.feat.as_mut_ptr()?),
        SyncPtr(w.logp.as_mut_ptr()?),
        SyncPtr(w.weight.as_mut_ptr()?),
    );
    let total: u64 = readers
        .par_iter_mut()
        .zip(carry.par_iter())
        .enumerate()
        .map(|(s, (mem, bytes))| {
            let p = ptrs;
            let (mb, j) = (s / micro, s % micro);
            let mut n = 0u64;
            for t in 0..window {
                let r = mb * micro * window + t * micro + j;
                // SAFETY: row `r` belongs to stream `s` only.
                let (inb, tgt, fl, feat, logp, wt) = unsafe {
                    (
                        &mut *p.0.0.add(r),
                        &mut *p.1.0.add(r),
                        &mut *p.2.0.add(r),
                        std::slice::from_raw_parts_mut(p.3.0.add(r * f), f),
                        std::slice::from_raw_parts_mut(p.4.0.add(r * kv), kv),
                        &mut *p.5.0.add(r),
                    )
                };
                let Some(&byte) = bytes.get(t) else {
                    *fl = 0;
                    *inb = 0;
                    *tgt = 0;
                    continue;
                };
                let pre_history = mem.history;
                let mut scores = mem.component_scores(&mem.history);
                if mem.tables_active && opts.table_dropout > 0.0 && cortex::coin(opts.seed, s as u64, step0 + t as u64, opts.table_dropout) {
                    cortex::drop_long_contexts(&mut scores, mem.in_response_segment);
                }
                let (prev, flags) = cortex::step_inputs_f16(&scores, mem, feat, logp, feat_v3);
                *inb = prev as i32;
                *tgt = byte as i32;
                *fl = flags;
                *wt = if mem.in_response_segment && mem.answer_offset < opts.answer_span {
                    opts.answer_weight
                } else if mem.in_prompt_segment {
                    opts.prompt_weight
                } else {
                    1.0
                };
                mem.read_byte(byte);
                mem.apply_table_plasticity(&pre_history, byte);
                n += 1;
            }
            n
        })
        .sum();
    w.bytes = total;
    Ok(())
}

/// Applies the table logs of every reader and merges the rest of what they learned.
fn merge(base: &mut Memory, readers: &mut [Memory]) {
    let mut logs: Vec<TableLog> = Vec::with_capacity(readers.len());
    for r in readers.iter_mut() {
        logs.push(r.table_log.take().unwrap_or_default());
        r.tables = None;
    }
    if base.tables_active {
        let refs: Vec<&TableLog> = logs.iter().collect();
        base.tables_mut().apply_logs(&refs);
    }
    {
        let refs: Vec<&Memory> = readers.iter().collect();
        base.merge_stream_learning(&refs);
    }
    let mut touched: Vec<u32> = readers.iter().flat_map(|r| r.word_df_log.as_deref().unwrap_or(&[]).iter().copied()).collect();
    touched.sort_unstable();
    touched.dedup();
    let b = &*base;
    readers.par_iter_mut().zip(logs.into_par_iter()).for_each(|(r, mut log)| {
        log.clear();
        r.table_log = Some(log);
        r.tables = b.tables.clone();
        r.copy_stream_learning_from(b, &touched);
    });
}

impl LogosTrainer {
    /// Trains the cortex (GPU) and the tables (CPU) on the dataset mix until a limit or Ctrl+C.
    pub fn train_cortex(&mut self, sources: &mut [WeightedSource], limits: TrainLimits, stop: Arc<AtomicBool>, opts: CortexOptions) -> Result<()> {
        anyhow::ensure!(opts.streams % opts.micro == 0, "--flujos debe ser múltiplo de --micro");
        self.memory.learning_enabled = true;
        let tables_active = self.memory.tables_active;
        let cortex = self.cortex.take().unwrap_or_else(|| {
            let l = opts.layers.max(1);
            let d = opts.dim.max(16);
            let q = opts.q_layers.clamp(1, l);
            let mut c = Cortex::new(Dims { d, l, q, ..Dims::DEFAULT }, opts.seed);
            if !tables_active {
                c.arch_flags |= cortex::CRT3_FLAG_PURE_CORTEX;
            }
            c
        });
        let dims = cortex.dims();
        let feat_v3 = cortex.uses_feat_v3();
        let eff_warmup = opts.effective_warmup(dims);
        // When `--warmup N` is explicitly requested on a resumed/fine-tuned checkpoint, apply
        // the ramp over this session's optimizer steps (`session_step`) so Phase 2 fine-tunes
        // warm up cleanly even when `adam_step` is already large.
        let session_warmup = opts.warmup.is_some() && cortex.adam_step > 0;
        let mut gpu = GpuCortex::new(&cortex, opts.streams, opts.micro, opts.window, opts.hyper, opts.tf32)?;
        let start_step = gpu.step_count;
        let (cc_maj, cc_min) = gpu.compute_cap;
        let vram_gib = gpu.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let tables_mib = self.memory.tables().approx_bytes() as f64 / (1024.0 * 1024.0);
        self.cortex = Some(cortex);
        let rows = opts.streams * opts.window;
        let n_mb = opts.streams / opts.micro;
        let mb_rows = opts.micro * opts.window;
        let mut readers: Vec<Memory> = (0..opts.streams)
            .map(|_| {
                let mut m = self.memory.clone();
                m.table_log = Some(TableLog::default());
                m.word_df_log = Some(Vec::new());
                m
            })
            .collect();
        let mut carry: Vec<Vec<u8>> = vec![Vec::new(); opts.streams];
        let mut cur = HostWindow::new(gpu.context(), rows, dims.f)?;
        let mut next = HostWindow::new(gpu.context(), rows, dims.f)?;

        println!("==========================================================================================");
        println!(
            "  LOGOS-CORTEX :: ENTRENAMIENTO {} ({} capas GRU x {}, q en {} | {} flujos x {} pasos | micro-lotes de {} | {})",
            if feat_v3 { "CRT3" } else { "CRT2" },
            dims.l,
            dims.d,
            dims.q,
            opts.streams,
            opts.window,
            opts.micro,
            if opts.tf32 && cc_maj >= 8 { "TF32" } else { "FP32" }
        );
        println!(
            "  {} parámetros | GPU sm_{}{} (VRAM est. {:.2} GiB, logp f16) | tablas {} | lr {} (warmup {}) | aux {} | abandono {:.0}%",
            self.cortex.as_ref().map_or(0, |c| c.layout.total),
            cc_maj,
            cc_min,
            vram_gib,
            if tables_active {
                format!("{:.0} MiB", tables_mib)
            } else {
                "modo Córtex puro (0 MiB activas)".to_string()
            },
            opts.hyper.lr,
            eff_warmup,
            opts.hyper.aux_weight,
            100.0 * opts.table_dropout
        );
        println!("==========================================================================================");

        // Initialize the dataset cursor and budgets BEFORE starting the session clock so lazy
        // `InstruccionesJsonl` byte counting does not skew window #0 throughput.
        let mut cursor = MixCursor::new(sources);
        // Session budget of each dataset (as the pacing sees it), for the mix telemetry.
        let budgets: Vec<Option<u64>> = sources.iter().map(|w| w.source.remaining_training_bytes()).collect();
        let start = Instant::now();
        let mut last_save = Instant::now();
        let mut session_bytes: u64 = 0;
        let mut handed_out: u64 = 0;
        let mut next_telemetry = self.config.telemetry_interval as u64;
        let (mut t_gpu, mut t_cpu, mut t_merge) = (0.0f64, 0.0f64, 0.0f64);
        let mut window_idx: u64 = 0;
        let mut data_left = true;

        // Hands every stream enough bytes for the next window.
        let mut refill = |carry: &mut Vec<Vec<u8>>, sources: &mut [WeightedSource], handed_out: &mut u64, elapsed: std::time::Duration| -> Result<bool> {
            let mut any = false;
            for c in carry.iter_mut() {
                while c.len() < opts.window {
                    if limits.max_bytes.is_some_and(|m| *handed_out >= m) {
                        break;
                    }
                    let progress = limits.progress(*handed_out, elapsed);
                    let Some(sample) = next_mixed_sample(sources, &mut cursor, progress)? else { break };
                    *handed_out += sample.len() as u64;
                    c.extend_from_slice(sample.as_bytes());
                }
                any |= !c.is_empty();
            }
            Ok(any)
        };

        // First window.
        data_left &= refill(&mut carry, sources, &mut handed_out, start.elapsed())?;
        let t0 = Instant::now();
        produce(&mut readers, &carry, &mut cur, &opts, dims, feat_v3, 0)?;
        for c in carry.iter_mut() {
            let k = opts.window.min(c.len());
            c.drain(..k);
        }
        merge(&mut self.memory, &mut readers);
        t_cpu += t0.elapsed().as_secs_f64();

        loop {
            if cur.bytes == 0 {
                println!("\n[Datos] No quedan bytes (límite de la sesión o max_vueltas).");
                break;
            }
            let stopping = stop.load(Ordering::Relaxed) || limits.max_duration.is_some_and(|d| start.elapsed() >= d);
            // Next window's bytes (sequential: the dataset cursor is shared).
            let produce_next = !stopping && data_left;
            if produce_next {
                data_left &= refill(&mut carry, sources, &mut handed_out, start.elapsed())?;
            }
            let progress = limits.progress(session_bytes, start.elapsed());
            let base_lr = opts.hyper.lr;
            let decay = if limits.max_bytes.is_some() || limits.max_duration.is_some() { 0.1 + 0.9 * (1.0 - progress as f32) } else { 1.0 };

            // GPU on `cur` while the CPU prepares `next`.
            let step0 = (window_idx + 1) * opts.window as u64;
            let (gpu_res, cpu_secs) = std::thread::scope(|scope| {
                let producer = if produce_next {
                    let readers = &mut readers;
                    let carry = &carry;
                    let next = &mut next;
                    Some(scope.spawn(move || -> Result<f64> {
                        let t = Instant::now();
                        produce(readers, carry, next, &opts, dims, feat_v3, step0)?;
                        Ok(t.elapsed().as_secs_f64())
                    }))
                } else {
                    None
                };
                let tg = Instant::now();
                let mut res: Result<()> = (|| -> Result<()> {
                    let cur_in_byte = cur.in_byte.as_slice()?;
                    let cur_target = cur.target.as_slice()?;
                    let cur_flags = cur.flags.as_slice()?;
                    let cur_feat = cur.feat.as_slice()?;
                    let cur_logp = cur.logp.as_slice()?;
                    let cur_weight = cur.weight.as_slice()?;
                    for mb in 0..n_mb {
                        let r = mb * mb_rows..(mb + 1) * mb_rows;
                        let batch = Batch {
                            in_byte: &cur_in_byte[r.clone()],
                            target: &cur_target[r.clone()],
                            flags: &cur_flags[r.clone()],
                            feat: &cur_feat[r.start * dims.f..r.end * dims.f],
                            logp: &cur_logp[r.start * K_TABLES * BYTE_VOCAB..r.end * K_TABLES * BYTE_VOCAB],
                            weight: &cur_weight[r.clone()],
                        };
                        if !batch.flags.iter().any(|&x| x & FLAG_VALID != 0) {
                            continue;
                        }
                        let step_for_warm = if session_warmup {
                            (gpu.step_count - start_step) + 1
                        } else {
                            gpu.step_count + 1
                        };
                        let warm = (step_for_warm as f32 / eff_warmup as f32).min(1.0);
                        gpu.forward_backward(mb, &batch)?;
                        gpu.optimizer_step(base_lr * warm * decay)?;
                    }
                    Ok(())
                })();
                if res.is_ok() {
                    res = gpu.synchronize();
                }
                let g = tg.elapsed().as_secs_f64();
                let c: Result<f64> = match producer {
                    Some(h) => h
                        .join()
                        .map_err(|_| anyhow::anyhow!("el hilo productor de CPU terminó con pánico"))
                        .and_then(|r| r),
                    None => Ok(0.0),
                };
                (res.map(|_| g), c)
            });
            t_gpu += gpu_res?;
            t_cpu += cpu_secs?;
            session_bytes += cur.bytes;
            window_idx += 1;

            if produce_next {
                for c in carry.iter_mut() {
                    let k = opts.window.min(c.len());
                    c.drain(..k);
                }
                let tm = Instant::now();
                merge(&mut self.memory, &mut readers);
                t_merge += tm.elapsed().as_secs_f64();
                std::mem::swap(&mut cur, &mut next);
            } else {
                cur.bytes = 0;
            }

            if session_bytes >= next_telemetry {
                next_telemetry = session_bytes + self.config.telemetry_interval as u64;
                let st = gpu.take_stats()?;
                let el = start.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "\n[{:>10} bytes | {:>6.0} B/s | GPU {:.0}% CPU {:.0}% fusión {:.0}%] BPB córtex (entrenando): {:.3} | cabeza propia: {:.3} | acierto {:.1}% | paso {}",
                    session_bytes,
                    session_bytes as f64 / el,
                    100.0 * t_gpu / el,
                    100.0 * t_cpu / el,
                    100.0 * t_merge / el,
                    st.bpb,
                    st.aux_bpb,
                    100.0 * st.accuracy,
                    gpu.step_count
                );
                // Share of its session budget each dataset has given (they should all follow
                // the session's progress).
                let mix: Vec<String> = sources
                    .iter()
                    .zip(budgets.iter())
                    .filter_map(|(ws, b)| {
                        let total = (*b)?;
                        (total > 0).then(|| format!("{} {:.0}%", ws.source.name, 100.0 * ws.source.session_bytes as f64 / total as f64))
                    })
                    .collect();
                println!(
                    "  └─ mezcla (parte de su presupuesto ya leída; sesión al {:.0}%): {}",
                    100.0 * limits.progress(session_bytes, start.elapsed()),
                    mix.join(" | ")
                );
            }
            if last_save.elapsed() >= self.config.checkpoint_every {
                self.memory.adopt_stream_state(&readers[0]);
                gpu.download(self.cortex.as_mut().expect("córtex"))?;
                self.save_all(sources, session_bytes, start.elapsed())?;
                last_save = Instant::now();
            }
            if stopping {
                println!("\n[Fin] Deteniendo y guardando...");
                break;
            }
        }

        self.memory.adopt_stream_state(&readers[0]);
        gpu.download(self.cortex.as_mut().expect("córtex"))?;
        self.save_all(sources, session_bytes, start.elapsed())?;
        let el = start.elapsed().as_secs_f64().max(1e-6);
        println!("==========================================================================================");
        println!(
            "  Sesión terminada: {} bytes en {:.1} min ({:.0} B/s; GPU {:.0}%, CPU {:.0}% solapada, fusión {:.0}%) | {} pasos de AdamW",
            session_bytes,
            el / 60.0,
            session_bytes as f64 / el,
            100.0 * t_gpu / el,
            100.0 * t_cpu / el,
            100.0 * t_merge / el,
            gpu.step_count
        );
        println!("==========================================================================================");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_host_window_feeds_gpu_forward_backward() -> Result<()> {
        let dims = Dims { d: 8, l: 1, e: 4, f: 64, k: K_TABLES, q: 1 };
        let c = Cortex::new(dims, 23);
        let (bm, t) = (2, 4);
        let mut gpu = GpuCortex::new(&c, bm, bm, t, Hyper::default(), false)?;
        let mut win = HostWindow::new(gpu.context(), bm * t, dims.f)?;
        win.flags.as_mut_slice()?.fill(FLAG_VALID);
        let batch = Batch {
            in_byte: win.in_byte.as_slice()?,
            target: win.target.as_slice()?,
            flags: win.flags.as_slice()?,
            feat: win.feat.as_slice()?,
            logp: win.logp.as_slice()?,
            weight: win.weight.as_slice()?,
        };
        gpu.forward_backward(0, &batch)?;
        gpu.synchronize()?;
        let stats = gpu.take_stats()?;
        assert!(stats.bpb.is_finite() && stats.bpb > 0.0);
        Ok(())
    }
}
