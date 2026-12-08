//! # Module: `trainer`
//! Training loop of the tables-only model (read a byte, predict it with the mixed context
//! tables, learn the mixer and the exact counts), streaming curriculum over the datasets in
//! `datasets.json`, held-out evaluation, and open-ended byte-by-byte generation.
//!
//! Every output is produced byte by byte from the learned tables; there are no canned
//! answers, templates, or intent classifiers anywhere in this module.

use crate::context_tables::TableLog;
use crate::datasets::{Reserva, SampleSource, collect_holdout_split};
use crate::cortex::{Cortex, CortexScratch, CortexState};
use crate::memory::{BYTE_VOCAB, END_OF_SAMPLE, HISTORY_LEN, Memory};
use anyhow::Result;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Configuration shared by every command.
#[derive(Clone, Debug)]
pub struct TrainerConfig {
    /// Path where the persistent brain checkpoint is stored.
    pub checkpoint_path: PathBuf,
    /// Path where the training progress log is appended.
    pub progress_log_path: PathBuf,
    /// Path of the JSON file that records how many samples of each dataset were consumed.
    pub progress_state_path: PathBuf,
    /// Bytes between console telemetry frames.
    pub telemetry_interval: usize,
    /// Time between automatic checkpoints while training.
    pub checkpoint_every: Duration,
    /// Length of the rolling READ/WRITE windows shown in telemetry.
    pub window_len: usize,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            checkpoint_path: PathBuf::from("checkpoints/logos_brain.bin"),
            progress_log_path: PathBuf::from("checkpoints/logos_progress.log"),
            progress_state_path: PathBuf::from("checkpoints/progreso.json"),
            telemetry_interval: 20_000,
            checkpoint_every: Duration::from_secs(10 * 60),
            window_len: 64,
        }
    }
}

/// When a training session stops by itself (it can always be stopped with Ctrl+C).
#[derive(Clone, Copy, Debug, Default)]
pub struct TrainLimits {
    pub max_bytes: Option<u64>,
    pub max_duration: Option<Duration>,
}

impl TrainLimits {
    /// Fraction of the session already done (bytes or time, whichever is further along), or 1
    /// when the session has no limit.
    pub(crate) fn progress(&self, bytes: u64, elapsed: Duration) -> f64 {
        let mut p: Option<f64> = None;
        if let Some(m) = self.max_bytes {
            p = Some(bytes as f64 / m.max(1) as f64);
        }
        if let Some(d) = self.max_duration {
            let t = elapsed.as_secs_f64() / d.as_secs_f64().max(1e-9);
            p = Some(p.map_or(t, |x| x.max(t)));
        }
        p.unwrap_or(1.0).min(1.0)
    }
}

/// One dataset in the training mix and how many samples it contributes per round.
pub struct WeightedSource {
    pub source: SampleSource,
    pub weight: usize,
}

/// Accumulated wall time of each part of a training step (`logos medir`).
#[derive(Clone, Copy, Debug, Default)]
pub struct StepTiming {
    pub steps: u64,
    pub scores: f64,
    pub mix: f64,
    pub read: f64,
    pub plasticity: f64,
    pub total: f64,
}

/// The Logos-Cortex trainer (tables-only baseline).
pub struct LogosTrainer {
    pub config: TrainerConfig,
    pub memory: Memory,
    /// Exponential moving averages of the argmax accuracy and of the bits per byte.
    pub ema_accuracy: f32,
    pub ema_bits: f32,
    /// When `Some`, `step` accumulates per-phase timings.
    pub timing: Option<StepTiming>,
    /// Controlled sampling options (`--temp`/`--temperatura`, `--top-p`, `--min-p`).
    /// `temperature <= 0.0` is greedy (always the strongest byte).
    pub sample_opts: SampleOptions,
    /// Seed of the deterministic sampler used when `sample_opts.temperature` > 0.
    pub seed: u64,
    /// The Latent Cortex, if this brain has one (trained with `entrenar --cortex`).
    pub cortex: Option<crate::cortex::Cortex>,
    /// Recurrent state of the cortex during chat and generation.
    pub cortex_state: Option<CortexState>,
    /// Held-out split used by `evaluar` and `diagnosticar` (`--reserva-limites`, `--reserva-comun`).
    pub reserva: Reserva,
    /// Contrastive guidance and word reranking when answering (`--guia`, `--guia-cola`,
    /// `--releer`, `--inhibir`; alpha 0 = off).
    pub guide_opts: GuideOptions,
}

/// Small piece of `Memory` state that generation temporarily modifies.
struct GenerationSnapshot {
    conv_history: [u8; crate::memory::CONV_HISTORY_LEN],
    brace_depth: i32,
    paren_depth: i32,
    bracket_depth: i32,
    answer_offset: usize,
}

/// Why [`LogosTrainer::generate_bytes`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The model emitted the end-of-sample byte.
    EndByte,
    /// The model started another turn (` R: ` or ` P: `).
    Marker,
    /// The length limit was reached.
    Length,
}

impl LogosTrainer {
    pub fn new(config: TrainerConfig, memory: Memory) -> Self {
        Self {
            config,
            memory,
            ema_accuracy: 0.10,
            ema_bits: 8.0,
            timing: None,
            sample_opts: SampleOptions::default(),
            seed: 1,
            cortex: None,
            cortex_state: None,
            guide_opts: GuideOptions::default(),
            reserva: Reserva::default(),
        }
    }

    /// Loads the checkpoint if it exists. Returns `true` if a trained brain was loaded.
    pub fn load_checkpoint_if_present(&mut self) -> Result<bool> {
        if !self.config.checkpoint_path.exists() {
            return Ok(false);
        }
        let mut rest = self.memory.load_checkpoint(&self.config.checkpoint_path)?;
        self.cortex = crate::cortex::Cortex::read_from(&mut rest)?;
        Ok(true)
    }

    pub fn save_checkpoint(&self) -> Result<()> {
        match &self.cortex {
            Some(c) => self.memory.save_checkpoint(&self.config.checkpoint_path, Some(&|w: &mut dyn Write| c.write_to(w))),
            None => self.memory.save_checkpoint(&self.config.checkpoint_path, None),
        }
    }

    /// Reads `progreso.json` (samples consumed per dataset name).
    pub fn load_progress_state(&self) -> BTreeMap<String, u64> {
        Self::progress_from_path(&self.config.progress_state_path)
    }

    /// Reads a progress file without needing a trainer (used by `logos estado`).
    /// Warns explicitly if an existing progress file cannot be read or parsed.
    pub fn progress_from_path(path: &std::path::Path) -> BTreeMap<String, u64> {
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return BTreeMap::new(),
            Err(e) => {
                eprintln!("[Aviso] No se pudo leer '{}': {}", path.display(), e);
                return BTreeMap::new();
            }
        };
        match serde_json::from_str(&raw) {
            Ok(map) => map,
            Err(e) => {
                eprintln!(
                    "[Aviso] '{}' está corrupto y se ignorará (se reanudará desde 0): {}",
                    path.display(),
                    e
                );
                BTreeMap::new()
            }
        }
    }

    fn save_progress_state(&self, sources: &[WeightedSource]) -> Result<()> {
        let mut state = self.load_progress_state();
        for ws in sources {
            state.insert(ws.source.name.clone(), ws.source.consumed);
        }
        if let Some(parent) = self.config.progress_state_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(
            &self.config.progress_state_path,
            serde_json::to_string_pretty(&state)?,
        )?;
        Ok(())
    }

    /// One training step on the incoming byte `target_byte`: predict it from the tables
    /// (mixed potentials), let the mixer learn from the true byte, read it, and add it to the
    /// counts of every table. Returns the predicted (argmax) byte.
    pub fn step(&mut self, target_byte: u8) -> u8 {
        let t_start = Instant::now();
        let pre_history = self.memory.history;
        let scores = self.memory.component_scores(&self.memory.history);
        let t_scores = Instant::now();
        let potentials = Memory::mix_components(&scores, &self.memory.active_mix(&scores));
        let predicted = argmax(&potentials);
        self.memory.update_mixer(&scores, &potentials, target_byte);
        let t_mix = Instant::now();
        self.memory.read_byte(target_byte);
        let t_read = Instant::now();
        self.memory.apply_table_plasticity(&pre_history, target_byte);
        let t_plastic = Instant::now();

        let bits = (nll_at(&potentials, target_byte, 1.0) / std::f64::consts::LN_2) as f32;
        let hit = if predicted == target_byte { 1.0 } else { 0.0 };
        self.ema_accuracy = 0.99 * self.ema_accuracy + 0.01 * hit;
        self.ema_bits = 0.999 * self.ema_bits + 0.001 * bits;

        if let Some(t) = self.timing.as_mut() {
            t.steps += 1;
            t.scores += (t_scores - t_start).as_secs_f64();
            t.mix += (t_mix - t_scores).as_secs_f64();
            t.read += (t_read - t_mix).as_secs_f64();
            t.plasticity += (t_plastic - t_read).as_secs_f64();
            t.total += t_start.elapsed().as_secs_f64();
        }
        predicted
    }

    // -----------------------------------------------------------------------------------------
    // Training
    // -----------------------------------------------------------------------------------------

    /// Streams the weighted dataset mix through the mirror cycle until a limit is reached or
    /// `stop` is raised (Ctrl+C). Saves the checkpoint and the per-dataset progress on exit.
    pub fn train(
        &mut self,
        sources: &mut [WeightedSource],
        limits: TrainLimits,
        stop: Arc<AtomicBool>,
    ) -> Result<()> {
        self.memory.learning_enabled = true;
        let start = Instant::now();
        let mut last_save = Instant::now();
        let mut session_bytes: u64 = 0;
        let mut next_telemetry = self.config.telemetry_interval as u64;
        let mut read_window: Vec<u8> = Vec::with_capacity(self.config.window_len);
        let mut write_window: Vec<u8> = Vec::with_capacity(self.config.window_len);

        println!("==========================================================================================");
        println!("  LOGOS-CORTEX :: ENTRENAMIENTO (tablas 1B..48B | palabras | puente | mezcla `confianza`)");
        println!(
            "  Cerebro: '{}' | Ctrl+C guarda y sale",
            self.config.checkpoint_path.display()
        );
        for ws in sources.iter() {
            let len = ws
                .source
                .known_len()
                .map(|n| format!("{} muestras", n))
                .unwrap_or_else(|| "streaming".to_string());
            println!(
                "  · {:<20} peso {} | {} | reanuda en la muestra {}{}",
                ws.source.name,
                ws.weight,
                len,
                ws.source.consumed,
                pass_budget_note(&ws.source)
            );
        }
        println!("==========================================================================================");

        let mut cursor = MixCursor::new(sources);
        loop {
            if stop.load(Ordering::Relaxed) {
                println!("
[Ctrl+C] Deteniendo y guardando...");
                break;
            }
            if limits.max_bytes.is_some_and(|m| session_bytes >= m)
                || limits.max_duration.is_some_and(|d| start.elapsed() >= d)
            {
                break;
            }

            let progress = limits.progress(session_bytes, start.elapsed());
            let Some(sample) = next_mixed_sample(sources, &mut cursor, progress)? else {
                println!("
[Datos] Todos los datasets dieron sus vueltas permitidas (max_vueltas).");
                break;
            };
            for byte in sample.bytes() {
                let emitted = self.step(byte);
                session_bytes += 1;
                push_window(&mut read_window, byte, self.config.window_len);
                push_window(&mut write_window, emitted, self.config.window_len);

                if session_bytes >= next_telemetry {
                    next_telemetry += self.config.telemetry_interval as u64;
                    self.print_telemetry(
                        session_bytes,
                        start.elapsed(),
                        &read_window,
                        &write_window,
                    );
                }
            }

            if last_save.elapsed() >= self.config.checkpoint_every {
                self.save_all(sources, session_bytes, start.elapsed())?;
                last_save = Instant::now();
            }
        }

        self.save_all(sources, session_bytes, start.elapsed())?;
        println!("==========================================================================================");
        println!(
            "  Sesión terminada: {} bytes en {:.1} min | Total aprendido: {} bytes | Acierto: {:.1}%",
            session_bytes,
            start.elapsed().as_secs_f64() / 60.0,
            self.memory.total_steps_trained,
            self.ema_accuracy * 100.0
        );
        println!("==========================================================================================");
        Ok(())
    }

    /// Multi-stream training. `workers` readers each get their own copy of the brain and their
    /// own stream state, and read different samples during a round (`round_bytes` each, in
    /// parallel threads). After every round their learning is merged into `self.memory`
    /// (see [`HdcMemory::merge_learning`]) and copied back to every reader.
    /// With a fixed seed the result does not depend on thread timing.
    pub fn train_parallel(
        &mut self,
        sources: &mut [WeightedSource],
        limits: TrainLimits,
        stop: Arc<AtomicBool>,
        workers: usize,
        round_bytes: usize,
        seed: u64,
        exact_round: Option<usize>,
    ) -> Result<()> {
        let workers = workers.max(1);
        self.memory.learning_enabled = true;
        let mut readers: Vec<LogosTrainer> = (0..workers)
            .map(|k| {
                let mut memory = self.memory.clone();
                // Readers share the context tables (read-only during a round) and write their
                // changes to a log that is applied after the round.
                memory.table_log = Some(TableLog::default());
                let mut r = LogosTrainer::new(self.config.clone(), memory);
                r.seed = seed.wrapping_add(k as u64);
                r
            })
            .collect();

        println!("==========================================================================================");
        match exact_round {
            Some(n) => println!(
                "  LOGOS-CORTEX :: ENTRENAMIENTO EN PARALELO ({} lectores, rondas de {} bytes por lector; las muestras continúan entre rondas)",
                workers, n
            ),
            None => println!(
                "  LOGOS-CORTEX :: ENTRENAMIENTO EN PARALELO ({} lectores, rondas de {} KB por lector)",
                workers,
                round_bytes / 1024
            ),
        }
        println!(
            "  Cerebro: '{}' | Ctrl+C guarda y sale",
            self.config.checkpoint_path.display()
        );
        for ws in sources.iter() {
            println!(
                "  · {:<20} peso {} | reanuda en la muestra {}{}",
                ws.source.name,
                ws.weight,
                ws.source.consumed,
                pass_budget_note(&ws.source)
            );
        }
        println!("==========================================================================================");

        let start = Instant::now();
        let mut last_save = Instant::now();
        let mut session_bytes: u64 = 0;
        let mut next_telemetry = self.config.telemetry_interval as u64;
        let mut cursor = MixCursor::new(sources);
        let mut merge_time = 0.0f64;
        // With exact rounds, the bytes of each reader's current sample that it has not read yet.
        let mut carry: Vec<Vec<u8>> = vec![Vec::new(); workers];

        loop {
            if stop.load(Ordering::Relaxed) {
                println!("\n[Ctrl+C] Deteniendo y guardando...");
                break;
            }
            if limits.max_duration.is_some_and(|d| start.elapsed() >= d) {
                break;
            }
            let per_round = exact_round.unwrap_or(round_bytes);
            let budget = match limits.max_bytes {
                Some(m) if session_bytes >= m => break,
                Some(m) => (((m - session_bytes) as usize).div_ceil(workers)).min(per_round),
                None => per_round,
            };

            // 1. Hand out this round's bytes, following the dataset weights: whole samples
            //    (about `round_bytes` per reader), or exactly `exact_round` bytes per reader,
            //    each reader continuing its sample in the next round.
            let mut batches: Vec<Vec<u8>> = vec![Vec::new(); workers];
            let mut handed_out = session_bytes;
            for (k, batch) in batches.iter_mut().enumerate() {
                match exact_round {
                    Some(_) => {
                        while carry[k].len() < budget {
                            let progress = limits.progress(handed_out, start.elapsed());
                            let Some(sample) = next_mixed_sample(sources, &mut cursor, progress)? else {
                                break;
                            };
                            handed_out += sample.len() as u64;
                            carry[k].extend_from_slice(sample.as_bytes());
                        }
                        let take = budget.min(carry[k].len());
                        batch.extend(carry[k].drain(..take));
                    }
                    None => {
                        while batch.len() < budget {
                            let progress = limits.progress(handed_out, start.elapsed());
                            let Some(sample) = next_mixed_sample(sources, &mut cursor, progress)? else {
                                break;
                            };
                            handed_out += sample.len() as u64;
                            batch.extend_from_slice(sample.as_bytes());
                        }
                    }
                }
            }

            if batches.iter().all(|b| b.is_empty()) {
                println!("\n[Datos] Todos los datasets dieron sus vueltas permitidas (max_vueltas).");
                break;
            }

            // 2. Every reader learns from its own samples, in parallel.
            let stop_ref = &stop;
            let processed: Vec<u64> = std::thread::scope(|scope| {
                let handles: Vec<_> = readers
                    .iter_mut()
                    .zip(batches.iter())
                    .map(|(reader, batch)| {
                        std::thread::Builder::new()
                            .stack_size(64 * 1024 * 1024)
                            .spawn_scoped(scope, move || {
                                let mut n = 0u64;
                                for &byte in batch {
                                    if n % 4096 == 0 && stop_ref.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    reader.step(byte);
                                    n += 1;
                                }
                                n
                            })
                            .expect("no se pudo crear un hilo lector")
                    })
                    .collect();
                handles
                    .into_iter()
                    .enumerate()
                    .map(|(k, h)| h.join().map_err(|_| anyhow::anyhow!("el hilo lector {} terminó con pánico", k + 1)))
                    .collect::<Result<Vec<u64>>>()
            })?;
            session_bytes += processed.iter().sum::<u64>();

            // 3. Merge what they learned and give everyone the merged brain. The table logs
            //    are applied in reader order, so the result does not depend on thread timing.
            let t_merge = Instant::now();
            {
                let mut logs: Vec<TableLog> = Vec::with_capacity(workers);
                for r in readers.iter_mut() {
                    logs.push(r.memory.table_log.take().unwrap_or_default());
                    r.memory.tables = None;
                }
                let log_refs: Vec<&TableLog> = logs.iter().collect();
                self.memory.tables_mut().apply_logs(&log_refs);
                let refs: Vec<&Memory> = readers.iter().map(|r| &r.memory).collect();
                self.memory.merge_learning(&refs, processed.iter().sum::<u64>());
                for (r, mut log) in readers.iter_mut().zip(logs) {
                    log.clear();
                    r.memory.table_log = Some(log);
                    r.memory.tables = self.memory.tables.clone();
                }
            }
            let base = &self.memory;
            readers.par_iter_mut().for_each(|r| r.memory.copy_learning_from(base));
            merge_time += t_merge.elapsed().as_secs_f64();

            let n = workers as f32;
            self.ema_bits = readers.iter().map(|r| r.ema_bits).sum::<f32>() / n;
            self.ema_accuracy = readers.iter().map(|r| r.ema_accuracy).sum::<f32>() / n;

            if session_bytes >= next_telemetry {
                next_telemetry = session_bytes + self.config.telemetry_interval as u64;
                let elapsed = start.elapsed().as_secs_f64().max(1e-6);
                let probe = readers[0].generate(60, true);
                println!(
                    "\n[{:>10} bytes (total {:>11}) | {:>6.0} B/s | fusión {:.0}% del tiempo] BPB (entrenando): {:.3} | Acierto: {:>4.1}%",
                    session_bytes,
                    self.memory.total_steps_trained,
                    session_bytes as f64 / elapsed,
                    100.0 * merge_time / elapsed,
                    self.ema_bits,
                    self.ema_accuracy * 100.0
                );
                println!("  └─ CONTINÚA (lector 1): \"{}\"", visible(probe.as_bytes()));
            }

            if last_save.elapsed() >= self.config.checkpoint_every {
                self.save_all(sources, session_bytes, start.elapsed())?;
                last_save = Instant::now();
            }
        }

        // Reader 1 continues as the saved stream.
        self.memory.adopt_stream_state(&readers[0].memory);
        self.save_all(sources, session_bytes, start.elapsed())?;
        let elapsed = start.elapsed().as_secs_f64().max(1e-6);
        println!("==========================================================================================");
        println!(
            "  Sesión terminada: {} bytes en {:.1} min ({:.0} B/s, fusión {:.0}% del tiempo) | Total aprendido: {} bytes",
            session_bytes,
            elapsed / 60.0,
            session_bytes as f64 / elapsed,
            100.0 * merge_time / elapsed,
            self.memory.total_steps_trained
        );
        println!("==========================================================================================");
        Ok(())
    }

    pub(crate) fn save_all(
        &self,
        sources: &[WeightedSource],
        session_bytes: u64,
        elapsed: Duration,
    ) -> Result<()> {
        self.save_checkpoint()?;
        self.save_progress_state(sources)?;
        self.append_progress_log(session_bytes, elapsed);
        println!(
            "  💾 [Guardado] '{}' (bytes aprendidos: {})",
            self.config.checkpoint_path.display(),
            self.memory.total_steps_trained
        );
        Ok(())
    }

    fn print_telemetry(&mut self, session_bytes: u64, elapsed: Duration, read_window: &[u8], write_window: &[u8]) {
        let bps = session_bytes as f64 / elapsed.as_secs_f64().max(1e-6);
        // Probe: let the model continue the bytes it is reading right now.
        let probe = self.generate(60, true);
        println!(
            "\n[{:>10} bytes (total {:>11}) | {:>6.0} B/s] BPB (entrenando): {:.3} | Acierto: {:>4.1}%",
            session_bytes,
            self.memory.total_steps_trained,
            bps,
            self.ema_bits,
            self.ema_accuracy * 100.0,
        );
        println!("  ├─ LEE      (X)  : \"{}\"", visible(read_window));
        println!("  ├─ PREDICE  (X̂)  : \"{}\"", visible(write_window));
        println!("  └─ CONTINÚA      : \"{}\"", visible(probe.as_bytes()));
    }

    fn append_progress_log(&self, session_bytes: u64, elapsed: Duration) {
        if let Some(parent) = self.config.progress_log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.config.progress_log_path)
        {
            let _ = writeln!(
                f,
                "[total {:>11} | sesión {:>10} bytes en {:>6.1} min] Acierto: {:>5.1}% | BPB (entrenando): {:.3}",
                self.memory.total_steps_trained,
                session_bytes,
                elapsed.as_secs_f64() / 60.0,
                self.ema_accuracy * 100.0,
                self.ema_bits
            );
        }
    }

    // -----------------------------------------------------------------------------------------
    // Evaluation on held-out samples
    // -----------------------------------------------------------------------------------------

    /// Measures next-byte prediction on samples that were never used for training
    /// (one in every `HOLDOUT_EVERY` of each dataset). Does not modify the saved checkpoint.
    ///
    /// Potentials become probabilities with a softmax whose temperature is fitted on one half of
    /// the held-out samples (calibration) and reported on the other half, so the reported
    /// bits per byte never see their own fitting data.
    pub fn evaluate(&mut self, sources: &mut [WeightedSource], samples_per_source: usize, gen_len: usize) -> Result<()> {
        self.memory.learning_enabled = false;
        let cfg_names = self.eval_configs();
        let n_cfg = cfg_names.len();

        // Collect held-out samples: even ones calibrate the temperature, odd ones are reported.
        // Stops after at most one full pass so small datasets never wrap around and leak.
        let mut calib: Vec<Vec<String>> = Vec::new();
        let mut report: Vec<Vec<String>> = Vec::new();
        for ws in sources.iter_mut() {
            let (c, r, scanned) = collect_holdout_split(&mut ws.source, self.reserva, samples_per_source)?;
            if self.reserva != Reserva::Actual {
                println!("  [{:?}] {}: {} muestras para calibrar y {} para medir ({} leídas)", self.reserva, ws.source.name, c.len(), r.len(), scanned);
            }
            calib.push(c);
            report.push(r);
        }

        // 1. Calibration pass: only run `sample_records` on the prefix of samples needed to reach
        //    `CALIBRATION_BYTES_PER_SOURCE` per source, stopping early at the exact byte budget.
        let mut stored: Vec<Vec<([f32; BYTE_VOCAB], u8)>> = vec![Vec::new(); n_cfg];
        for samples in &calib {
            let mut needed: Vec<(&str, usize)> = Vec::new();
            let mut rem = CALIBRATION_BYTES_PER_SOURCE;
            for smp in samples {
                if rem == 0 {
                    break;
                }
                let take = smp.len().min(rem);
                needed.push((smp.as_str(), take));
                rem -= take;
            }
            let recs: Vec<Vec<EvalRecord>> = needed
                .par_iter()
                .map(|&(smp, max_bytes)| self.sample_records_limit(smp, max_bytes))
                .collect();
            for r in recs.iter().flatten() {
                for (k, p) in r.pots.iter().enumerate() {
                    stored[k].push((*p, r.target));
                }
            }
        }
        let temps: Vec<f64> = stored.par_iter().map(|data| fit_temperature(data)).collect();
        let calib_bytes = stored[0].len();
        drop(stored);

        // 2. Report pass.
        println!("==========================================================================================");
        println!("  EVALUACIÓN con muestras reservadas (nunca entrenadas)");
        println!("  BPB = bits por byte (menor es mejor; 8 = no sabe nada). Temperatura ajustada en otra");
        println!("  mitad de las muestras reservadas ({} bytes). 'gzip' = deflate -9 de cada muestra por", calib_bytes);
        println!("  separado: no sabe nada del entrenamiento; el modelo debería superarlo con holgura.");
        println!("==========================================================================================");
        println!(
            "  {:<18} {:>8} | {:>9} {:>9} | {:>8} {:>9}",
            "dataset", "bytes", "BPB", "BPB gzip", "argmax", "constante"
        );
        let mut grand = EvalAcc::new(n_cfg);
        // Per dataset: bytes where each sparse table had the context (4..48 B over all bytes,
        // bridge over answer bytes).
        let mut found: Vec<(String, [u64; 8], u64, u64)> = Vec::new();
        for (si, ws) in sources.iter().enumerate() {
            let mut acc = EvalAcc::new(n_cfg);
            let mut hit_counts = [0u64; 8];
            let constant_byte = argmax(&self.memory.empirical_byte_dist);
            let recs: Vec<Vec<EvalRecord>> = report[si].par_iter().map(|smp| self.sample_records(smp)).collect();
            for r in recs.iter().flatten() {
                {
                    let (pots, target, in_answer, hits) = (&r.pots, r.target, r.in_answer, r.hits);
                    let predicted = argmax(&pots[0]);
                    acc.bytes += 1;
                    if in_answer && target == END_OF_SAMPLE {
                        let nll = nll_at(&pots[0], target, temps[0]);
                        acc.end_n += 1;
                        acc.end_bits += nll / std::f64::consts::LN_2;
                        acc.end_prob += (-nll).exp();
                        acc.end_hits += (predicted == target) as u64;
                    }
                    for (h, &x) in hit_counts.iter_mut().zip(hits.iter()) {
                        *h += x as u64;
                    }
                    acc.constant_hits += (constant_byte == target) as u64;
                    if in_answer {
                        acc.answer_bytes += 1;
                    }
                    for (k, p) in pots.iter().enumerate() {
                        let nll = nll_at(p, target, temps[k]);
                        acc.nll[k] += nll;
                        acc.argmax_hits[k] += (argmax(p) == target) as u64;
                        if in_answer {
                            acc.answer_nll[k] += nll;
                        }
                    }
                }
            }
            // Each sample compressed on its own, as the model also reads each one from scratch.
            acc.gzip_bits = report[si].iter().map(|smp| deflate_bits(smp.as_bytes())).sum();
            println!(
                "  {:<18} {:>8} | {:>9.3} {:>9.3} | {:>7.1}% {:>8.1}%",
                ws.source.name,
                acc.bytes,
                acc.bpb(0),
                acc.gzip_bits / acc.bytes.max(1) as f64,
                acc.pct(acc.argmax_hits[0]),
                acc.pct(acc.constant_hits)
            );
            found.push((ws.source.name.clone(), hit_counts, acc.bytes, acc.answer_bytes));
            grand.add(&acc);
        }
        println!("------------------------------------------------------------------------------------------");
        println!(
            "  {:<18} {:>8} | {:>9.3} {:>9.3} | {:>7.1}% {:>8.1}%",
            "TOTAL",
            grand.bytes,
            grand.bpb(0),
            grand.gzip_bits / grand.bytes.max(1) as f64,
            grand.pct(grand.argmax_hits[0]),
            grand.pct(grand.constant_hits)
        );

        println!("\n  CONTEXTOS ENCONTRADOS en las tablas (% de bytes; el puente, % de bytes de respuesta)");
        println!(
            "  {:<18} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6}",
            "dataset", "4B", "7B", "12B", "24B", "48B", "puente", "pal2", "palP"
        );
        for (name, h, bytes, answer) in &found {
            let pct = |x: u64, n: u64| 100.0 * x as f64 / n.max(1) as f64;
            println!(
                "  {:<18} {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>6.1}% {:>5.1}% {:>5.1}%",
                name,
                pct(h[0], *bytes),
                pct(h[1], *bytes),
                pct(h[2], *bytes),
                pct(h[3], *bytes),
                pct(h[4], *bytes),
                pct(h[5], *answer),
                pct(h[6], *bytes),
                pct(h[7], *answer)
            );
        }

        println!("\n  ABLACIÓN (mismo cerebro; BPB total y en respuestas; Δ respecto a la primera fila)");
        println!(
            "  {:<22} {:>7} {:>9} {:>9} {:>10} {:>9} {:>8}",
            "config", "temp", "BPB", "Δ", "BPB resp.", "Δ resp.", "argmax"
        );
        for (k, name) in cfg_names.iter().enumerate() {
            println!(
                "  {:<22} {:>7.3} {:>9.3} {:>+9.3} {:>10.3} {:>+9.3} {:>7.1}%",
                name,
                temps[k],
                grand.bpb(k),
                grand.bpb(k) - grand.bpb(0),
                grand.answer_bpb(k),
                grand.answer_bpb(k) - grand.answer_bpb(0),
                grand.pct(grand.argmax_hits[k])
            );
        }
        println!("  (Δ positivo = lo que se quitó sí aportaba; Δ ≈ 0 = no aporta.)");
        if self.cortex.is_some() {
            // Index 2 in `CORTEX_CONFIGS` is `"córtex: cabeza propia"`.
            let own_idx = 2usize.min(n_cfg - 1);
            if !self.memory.tables_active {
                println!(
                    "  [Modo Córtex puro (--tablas-mb 0)] Tablas inactivas: cabeza propia = {:.3} BPB total / {:.3} BPB resp. | argmax {:.1}%",
                    grand.bpb(own_idx),
                    grand.answer_bpb(own_idx),
                    grand.pct(grand.argmax_hits[own_idx])
                );
            } else {
                println!(
                    "  Cabeza propia del Córtex (sin tablas): {:.3} BPB total / {:.3} BPB resp. | argmax {:.1}%",
                    grand.bpb(own_idx),
                    grand.answer_bpb(own_idx),
                    grand.pct(grand.argmax_hits[own_idx])
                );
            }
        }
        if self.memory.tables_active {
            let occ: Vec<String> = self
                .memory
                .tables()
                .occupancy()
                .iter()
                .map(|(name, used, total, _, _)| {
                    format!("{} {:.1}% de {:.1} M", name, 100.0 * *used as f64 / *total as f64, *total as f64 / 1e6)
                })
                .collect();
            println!("  Ocupación de las tablas dispersas: {}", occ.join(" | "));
        } else {
            println!("  Ocupación de las tablas dispersas: inactivas (modo Córtex puro)");
        }
        let names: Vec<String> = sources.iter().map(|ws| ws.source.name.clone()).collect();
        let end_n = grand.end_n.max(1) as f64;
        println!(
            "\n  FIN DE RESPUESTA (byte 0x03 justo al final de las {} respuestas reales, texto real delante):\n  {:.2} bits de media; es el byte más probable en el {:.0} % de los casos; probabilidad media {:.3}",
            grand.end_n,
            grand.end_bits / end_n,
            100.0 * grand.end_hits as f64 / end_n,
            grand.end_prob / end_n
        );
        self.generation_report(&names, &report, temps[0] as f32, gen_len);
        Ok(())
    }

    /// Answers every held-out question with several decodings and measures the answers
    /// against the real ones (see [`GenAcc`]).
    fn generation_report(&mut self, names: &[String], report: &[Vec<String>], fitted_temp: f32, gen_len: usize) {
        // Length of the real answers, to read the "límite" column.
        let mut ref_lens: Vec<usize> = report
            .iter()
            .flatten()
            .filter_map(|smp| smp.find(" R: ").map(|i| smp[i + 4..].trim_end_matches(char::from(END_OF_SAMPLE)).len()))
            .collect();
        ref_lens.sort_unstable();
        println!("\n  GENERACIÓN: respuestas a las preguntas reservadas (hasta {} bytes cada una)", gen_len);
        if !ref_lens.is_empty() {
            let over = ref_lens.iter().filter(|&&l| l > gen_len).count();
            println!(
                "  Respuestas reales: mediana {} bytes, media {:.0}; el {:.0} % pasa de {} bytes.",
                ref_lens[ref_lens.len() / 2],
                ref_lens.iter().sum::<usize>() as f64 / ref_lens.len() as f64,
                100.0 * over as f64 / ref_lens.len() as f64,
                gen_len
            );
        }
        println!("  fin = cómo terminó (byte de fin / empezó otro turno ' R: ' o ' P: ' / llegó al límite);");
        println!("  idioma = mismo idioma que la respuesta real; F1 = palabras de contenido en común con ella;");
        println!("  repet. = trigramas de palabras repetidos dentro de la respuesta. Compara versiones, no es nota absoluta.");
        println!(
            "  {:<22} {:>4} {:>6} {:>6} {:>6} {:>7} {:>6} {:>7} {:>6}",
            "decodificación", "n", "0x03", "turno", "límite", "idioma", "F1", "repet.", "bytes"
        );
        let mut examples: Vec<String> = Vec::new();
        let mut per_dataset: Vec<String> = Vec::new();
        let mut eval_rows: Vec<(f32, bool)> = Vec::with_capacity(3);
        for &factor in GEN_EVAL_FACTORS.iter() {
            eval_rows.push((factor, false));
            if factor == 0.0 && self.guide_opts.alpha > 0.0 {
                eval_rows.push((0.0, true));
            }
        }
        let primary_guided = self.guide_opts.alpha > 0.0;
        for &(factor, use_guide) in &eval_rows {
            let label = if factor == 0.0 && use_guide {
                let o = self.guide_opts;
                format!("voraz+guía {}{}{}{}{}", o.alpha, if o.tail { "" } else { " corta" }, if o.rerank >= 2 { format!(" rel{}", o.rerank) } else { String::new() }, if o.inhibit > 0.0 { format!(" inh{}", o.inhibit) } else { String::new() }, if o.plaus > 0.0 { format!(" pl{}", o.plaus) } else { String::new() })
            } else if factor == 0.0 {
                "voraz".to_string()
            } else {
                let mut extra = String::new();
                if self.sample_opts.top_p < 1.0 {
                    extra.push_str(&format!(" top-p={:.2}", self.sample_opts.top_p));
                }
                if self.sample_opts.min_p > 0.0 {
                    extra.push_str(&format!(" min-p={:.2}", self.sample_opts.min_p));
                }
                format!("muestreo T={:.2} (×{:.1}){}", factor * fitted_temp, factor, extra)
            };
            let mut acc = GenAcc::default();
            let sample_opts = if factor == 0.0 {
                SampleOptions::greedy()
            } else {
                SampleOptions {
                    temperature: factor * fitted_temp,
                    top_p: self.sample_opts.top_p,
                    min_p: self.sample_opts.min_p,
                }
            };
            for (si, samples) in report.iter().enumerate() {
                let qa: Vec<(String, &str)> = samples
                    .iter()
                    .filter_map(|sample| {
                        let idx = sample.find(" R: ")?;
                        let question = sample[..idx].trim_start_matches("P: ").to_string();
                        Some((question, sample[idx + 4..].trim_end_matches(char::from(END_OF_SAMPLE))))
                    })
                    .collect();
                let answers: Vec<(Vec<u8>, StopReason)> = qa
                    .par_iter()
                    .map(|(question, _)| {
                        let mut mem = self.memory.clone();
                        let mut st = self.cortex.as_ref().map(|c| CortexState::new(c.dims()));
                        let cx = self.cortex.as_ref().zip(st.as_mut());
                        let mut cx = cx;
                        read_input_into(&mut mem, cx.as_mut().map(|(c, s)| (*c, &mut **s)), &format!("P: {} R: ", question));
                        let o = self.guide_opts;
                        // Contrastive guidance applies only to the greedy guided row; both `voraz`
                        // and temperature sampling rows stay strictly unguided.
                        let mut uncond = if use_guide { guidance_side(&mem, self.cortex.as_ref(), o.alpha) } else { None };
                        let guide = uncond.as_mut().map(|(m, s)| Guide {
                            alpha: o.alpha,
                            mem: m,
                            st: s,
                            decay: GuideDecay::from_tail(o.tail),
                            rerank: o.rerank,
                            inhibit: o.inhibit,
                            plaus: o.plaus,
                        });
                        let (b, r, _) = generate_answer_rule(&mut mem, cx.as_mut().map(|(c, s)| (*c, &mut **s)), gen_len, true, sample_opts, self.seed, EndRule::default(), guide);
                        (b, r)
                    })
                    .collect();
                let (mut ds_n, mut ds_end, mut ds_len) = (0usize, 0usize, 0usize);
                for (k, ((question, reference), (bytes, reason))) in qa.iter().zip(answers).enumerate() {
                    let answer = String::from_utf8_lossy(&bytes).into_owned();
                    ds_n += 1;
                    ds_end += (reason != StopReason::Length) as usize;
                    ds_len += bytes.len();
                    acc.add(&answer, reference, reason);
                    if k == 0 {
                        let short: String = answer.trim().chars().take(150).collect();
                        let q: String = question.chars().take(70).collect();
                        examples.push(format!("  [{}] {} | {}\n      → {}", label, names[si], q, short.replace('\n', " ")));
                    }
                }
                if factor == 0.0 && use_guide == primary_guided && ds_n > 0 {
                    per_dataset.push(format!("{} {:.0} % ({:.0} B)", names[si], 100.0 * ds_end as f64 / ds_n as f64, ds_len as f64 / ds_n as f64));
                }
            }
            if acc.n == 0 {
                println!("  (ningún dataset de conversación entre los evaluados)");
                break;
            }
            let pct = |x: u64| 100.0 * x as f64 / acc.n as f64;
            println!(
                "  {:<22} {:>4} {:>5.0}% {:>5.0}% {:>5.0}% {:>6.0}% {:>6.3} {:>6.1}% {:>6.0}",
                label,
                acc.n,
                pct(acc.end_byte),
                pct(acc.marker),
                pct(acc.length),
                100.0 * acc.lang_ok as f64 / acc.lang_n.max(1) as f64,
                acc.f1_sum / acc.n as f64,
                100.0 * acc.rep_sum / acc.n as f64,
                acc.len_sum as f64 / acc.n as f64
            );
        }
        if !per_dataset.is_empty() {
            println!("  Terminan solas (voraz) por dataset: {}", per_dataset.join(" | "));
        }
        if !examples.is_empty() {
            println!("\n  Ejemplos (primera pregunta reservada de cada dataset):");
            for e in &examples {
                println!("{}", e);
            }
        }
    }

    /// Names of the configurations `evaluar` compares (first row = the model itself).
    fn eval_configs(&self) -> Vec<String> {
        match &self.cortex {
            Some(_) => CORTEX_CONFIGS.iter().map(|s| s.to_string()).collect(),
            None => ABLATIONS.iter().map(|(n, _)| n.to_string()).collect(),
        }
    }

    /// Reads one held-out sample byte by byte (on a copy of the stream state, so samples can
    /// run in parallel). Before each byte it records the potentials of every configuration of
    /// [`Self::eval_configs`], the true byte, whether it belongs to an answer and which sparse
    /// tables had the context.
    fn sample_records(&self, sample: &str) -> Vec<EvalRecord> {
        self.sample_records_limit(sample, sample.len())
    }

    /// Like [`Self::sample_records`], stopping after at most `max_bytes` bytes (used by
    /// calibration so we never evaluate trailing bytes beyond `CALIBRATION_BYTES_PER_SOURCE`).
    fn sample_records_limit(&self, sample: &str, max_bytes: usize) -> Vec<EvalRecord> {
        let mut mem = self.memory.clone();
        mem.learning_enabled = false;
        mem.table_log = None;
        mem.reset_stream_state();
        mem.read_byte(END_OF_SAMPLE);
        let limit = sample.len().min(max_bytes);
        let mut out = Vec::with_capacity(limit);
        match &self.cortex {
            None => {
                for target in sample.bytes().take(limit) {
                    let in_answer = mem.in_response_segment;
                    let scores = mem.component_scores(&mem.history);
                    let pots = ABLATIONS
                        .iter()
                        .map(|(_, off)| {
                            let mut w = mem.active_mix(&scores);
                            for &i in off.iter() {
                                w[i] = 0.0;
                            }
                            Memory::mix_components(&scores, &w)
                        })
                        .collect();
                    out.push(EvalRecord { pots, target, in_answer, hits: scores.hits });
                    mem.read_byte(target);
                }
            }
            Some(cx) => {
                let dims = cx.dims();
                let feat_v3 = cx.uses_feat_v3();
                let (mut st, mut st_drop) = (CortexState::new(dims), CortexState::new(dims));
                let mut scratch = CortexScratch::new(dims);
                let mut feat = vec![0.0f32; dims.f];
                let mut logp = vec![0.0f32; dims.k * BYTE_VOCAB];
                for target in sample.bytes().take(limit) {
                    let in_answer = mem.in_response_segment;
                    let scores = mem.component_scores(&mem.history);
                    let mix = Memory::mix_components(&scores, &mem.active_mix(&scores));
                    let mut w = mem.active_mix(&scores);
                    for i in [4, 5, 6] {
                        w[i] = 0.0;
                    }
                    let mix_short = Memory::mix_components(&scores, &w);
                    let (prev, flags) = crate::cortex::step_inputs_for(&scores, &mem, &mut feat, &mut logp, feat_v3);
                    let (full, own) = cx.step_full_with_scratch(&mut st, prev, &feat, &logp, flags, &mut scratch);
                    let full_drop = if mem.tables_active {
                        let mut dropped = scores.clone();
                        crate::cortex::drop_long_contexts(&mut dropped, in_answer);
                        crate::cortex::step_inputs_for(&dropped, &mem, &mut feat, &mut logp, feat_v3);
                        cx.step_full_with_scratch(&mut st_drop, prev, &feat, &logp, flags, &mut scratch).0
                    } else {
                        full
                    };
                    out.push(EvalRecord { pots: vec![full, full_drop, own, mix, mix_short], target, in_answer, hits: scores.hits });
                    mem.read_byte(target);
                }
            }
        }
        out
    }

    /// Times each part of a training step on `data` (after `warmup` bytes) and prints a table.
    pub fn benchmark(&mut self, data: &[u8], warmup: usize) {
        for &b in data.iter().take(warmup) {
            self.step(b);
        }
        self.timing = Some(StepTiming::default());
        let wall = Instant::now();
        for &b in data.iter().skip(warmup) {
            self.step(b);
        }
        let wall = wall.elapsed().as_secs_f64();
        let t = self.timing.take().unwrap_or_default();
        let n = t.steps.max(1) as f64;
        let us = |x: f64| x / n * 1e6;
        let other = t.total - t.scores - t.mix - t.read - t.plasticity;
        println!("==========================================================================================");
        println!("  MEDICIÓN DE VELOCIDAD ({} bytes medidos tras {} de calentamiento)", t.steps, warmup);
        println!("==========================================================================================");
        println!("  lectura de tablas y puente     {:>9.1} µs/byte", us(t.scores));
        println!("  mezcla y mezclador             {:>9.1} µs/byte", us(t.mix));
        println!("  lectura del byte (estado)      {:>9.1} µs/byte", us(t.read));
        println!("  aprendizaje de las tablas      {:>9.1} µs/byte", us(t.plasticity));
        println!("  resto                          {:>9.1} µs/byte", us(other));
        println!("  ---------------------------------------------");
        println!("  TOTAL                          {:>9.1} µs/byte", us(t.total));
        println!(
            "  Velocidad real                 {:>9.0} B/s  ({:.2} KB/s)",
            t.steps as f64 / wall,
            t.steps as f64 / wall / 1024.0
        );
    }

    // -----------------------------------------------------------------------------------------
    // Generation
    // -----------------------------------------------------------------------------------------

    /// Reads `input` (prefixed by an end-of-sample byte, exactly as samples look during
    /// training) without learning from it; with a cortex, its state follows the input.
    fn read_input(&mut self, input: &str) {
        self.cortex_state = self.cortex.as_ref().map(|c| CortexState::new(c.dims()));
        let cx = self.cortex.as_ref().zip(self.cortex_state.as_mut());
        read_input_into(&mut self.memory, cx, input);
    }

    /// Generates up to `max_len` bytes from the current state (see [`generate_answer_rule`]).
    pub fn generate(&mut self, max_len: usize, stop_at_end: bool) -> String {
        let (bytes, _) = self.generate_bytes(max_len, stop_at_end);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Like [`Self::generate`], returning the raw bytes and why generation stopped.
    pub fn generate_bytes(&mut self, max_len: usize, stop_at_end: bool) -> (Vec<u8>, StopReason) {
        if self.cortex.is_some() && self.cortex_state.is_none() {
            self.cortex_state = self.cortex.as_ref().map(|c| CortexState::new(c.dims()));
        }
        let cx = self.cortex.as_ref().zip(self.cortex_state.as_mut());
        let o = self.guide_opts;
        let mut uncond = guidance_side(&self.memory, self.cortex.as_ref(), o.alpha);
        let guide = uncond.as_mut().map(|(m, s)| Guide {
            alpha: o.alpha,
            mem: m,
            st: s,
            decay: GuideDecay::from_tail(o.tail),
            rerank: o.rerank,
            inhibit: o.inhibit,
            plaus: o.plaus,
        });
        let (b, r, _) = generate_answer_rule(&mut self.memory, cx, max_len, stop_at_end, self.sample_opts, self.seed, EndRule::default(), guide);
        (b, r)
    }

    /// Answers a question: reads `P: <pregunta> R: ` and generates until the model ends the turn.
    pub fn answer(&mut self, question: &str, max_len: usize, show_details: bool) -> Result<String> {
        let question = crate::datasets::collapse_whitespace(question);
        let input = format!("P: {} R: ", question);
        self.answer_raw_input(&input, max_len, show_details)
    }

    /// Answers a question grounded in an external memory block (Kaltsit / RayCull):
    /// reads `[MEMORIA] <contexto> [PREGUNTA] <pregunta> [RESPUESTA] ` and generates byte by byte.
    pub fn answer_with_memory(&mut self, memory_ctx: &str, question: &str, max_len: usize, show_details: bool) -> Result<String> {
        let mem_clean = crate::datasets::collapse_whitespace(memory_ctx);
        let q_clean = crate::datasets::collapse_whitespace(question);
        let input = format!("[MEMORIA] {} [PREGUNTA] {} [RESPUESTA] ", mem_clean, q_clean);
        self.answer_raw_input(&input, max_len, show_details)
    }

    fn answer_raw_input(&mut self, input: &str, max_len: usize, show_details: bool) -> Result<String> {
        self.read_input(input);

        if show_details {
            let weights = self.memory.prompt_word_weights();
            println!(
                "  · palabras clave: {} de {} conocidas{}",
                weights.len(),
                self.memory.prompt_words.len(),
                if self.memory.has_memory_context {
                    format!(" | memoria externa: {} bytes", self.memory.memory_bytes)
                } else {
                    String::new()
                }
            );
            if weights.is_empty() {
                println!("  · ninguna palabra de la pregunta apareció en el entrenamiento: responde solo con n-gramas");
            }
        }

        let response = self.generate(max_len, true);
        Ok(response.trim().to_string())
    }

    /// Continues a raw text (story, code...) without the `P:`/`R:` conversational protocol.
    pub fn continue_text(&mut self, text: &str, max_len: usize) -> String {
        self.read_input(text);
        self.generate(max_len, true)
    }

    /// Interactive REPL. When `run_rust` is true (`--ejecutar-rust`), compiles and runs fenced
    /// Rust blocks with `fn main` found in generated replies.
    pub fn run_chat(&mut self, max_len: usize, show_details: bool, run_rust: bool) -> Result<()> {
        let mode_desc = if self.sample_opts.temperature > 0.0 {
            format!(
                "muestreo (temp={:.2}, top-p={:.2}, min-p={:.2})",
                self.sample_opts.temperature, self.sample_opts.top_p, self.sample_opts.min_p
            )
        } else {
            "voraz (temp=0)".to_string()
        };
        let guide_desc = if self.cortex.is_some() && self.guide_opts.alpha > 0.0 {
            format!(" | guía α={} (plaus={})", self.guide_opts.alpha, self.guide_opts.plaus)
        } else {
            String::new()
        };
        println!("==========================================================================================");
        println!("  LOGOS-CORTEX :: CHAT (bytes aprendidos: {})", self.memory.total_steps_trained);
        println!("  Decodificación: {}{} | anti-bucles 1-4 B + 12 B", mode_desc, guide_desc);
        println!("  Escribe una pregunta. '/continuar <texto>' continúa un texto sin formato pregunta/respuesta.");
        println!("  'salir' para terminar. Cada respuesta se genera byte a byte desde lo aprendido.");
        println!("==========================================================================================\n");

        let stdin = io::stdin();
        loop {
            print!("tú> ");
            io::stdout().flush()?;
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if matches!(trimmed.to_lowercase().as_str(), "salir" | "exit" | "quit" | ":q") {
                break;
            }
            if let Some(rest) = trimmed.strip_prefix("/continuar ") {
                let out = self.continue_text(rest, max_len);
                println!("logos> {}{}\n", rest, out);
                continue;
            }
            let response = self.answer(trimmed, max_len, show_details)?;
            println!("logos> {}\n", response);
            if run_rust {
                compile_rust_block_if_present(&response);
            }
        }
        Ok(())
    }
}

/// Position in the weighted round-robin over the datasets, and how many bytes each dataset
/// may still give in this session (`None` = no pass limit).
pub(crate) struct MixCursor {
    source: usize,
    taken: usize,
    budgets: Vec<Option<u64>>,
}

impl MixCursor {
    pub(crate) fn new(sources: &[WeightedSource]) -> Self {
        Self {
            source: 0,
            taken: 0,
            budgets: sources
                .iter()
                .map(|w| w.source.remaining_training_bytes())
                .collect(),
        }
    }

    /// `true` when dataset `i` already gave more than its share of the session so far.
    /// Spreading each dataset's allowed passes over the whole session keeps the mix the same
    /// from the first byte to the last; spending them early made small datasets disappear
    /// halfway, and the brain forgot them (measured: rust-explicado 2.8 -> 5.2 BPB).
    fn ahead_of_pace(&self, i: usize, source: &SampleSource, progress: f64) -> bool {
        let Some(budget) = self.budgets[i] else {
            return false;
        };
        let slack = (budget as f64 * 0.01).max(64.0 * 1024.0);
        source.session_bytes as f64 > progress * budget as f64 + slack
    }
}

/// " | quedan X MB repartidos en la sesión" for datasets with a pass limit.
fn pass_budget_note(source: &SampleSource) -> String {
    match source.remaining_training_bytes() {
        Some(b) => format!(" | quedan {:.1} MB, repartidos en la sesión", b as f64 / 1e6),
        None => String::new(),
    }
}

/// Next training sample of the mix: `weight` samples from each dataset in turn, skipping
/// datasets that used up their passes or are ahead of their pace. If every dataset is ahead
/// of its pace, the pace is ignored for this sample. `None` when every dataset is used up.
pub(crate) fn next_mixed_sample(
    sources: &mut [WeightedSource],
    cursor: &mut MixCursor,
    progress: f64,
) -> Result<Option<String>> {
    let n = sources.len();
    for paced in [true, false] {
        for _ in 0..2 * n + 2 {
            let i = cursor.source;
            let usable = cursor.taken < sources[i].weight.max(1)
                && !sources[i].source.exhausted()
                && !(paced && cursor.ahead_of_pace(i, &sources[i].source, progress));
            if usable {
                if let Some(sample) = sources[i].source.next_training_sample()? {
                    cursor.taken += 1;
                    return Ok(Some(sample));
                }
            }
            cursor.source = (i + 1) % n;
            cursor.taken = 0;
        }
    }
    Ok(None)
}

/// The unconditioned copy for contrastive guidance: `mem`'s learned state having read the
/// protocol without a question. `None` without a cortex, with `alpha` 0, or outside an answer.
pub(crate) fn guidance_side(mem: &Memory, cortex: Option<&Cortex>, alpha: f32) -> Option<(Memory, CortexState)> {
    let c = cortex?;
    if alpha <= 0.0 || !mem.in_response_segment {
        return None;
    }
    let mut m = mem.clone();
    let mut st = CortexState::new(c.dims());
    let empty_proto = if mem.has_memory_context {
        "[PREGUNTA]  [RESPUESTA] "
    } else {
        "P:  R: "
    };
    read_input_into(&mut m, Some((c, &mut st)), empty_proto);
    Some((m, st))
}

/// Reads `input` after an end-of-sample byte into `mem` (and the cortex state, if any),
/// without learning.
pub(crate) fn read_input_into(mem: &mut Memory, mut cx: Option<(&Cortex, &mut CortexState)>, input: &str) {
    mem.learning_enabled = false;
    mem.reset_stream_state();
    mem.read_byte(END_OF_SAMPLE);
    let (mut feat, mut logp, mut scratch) = match &cx {
        Some((c, _)) => (vec![0.0f32; c.dims().f], vec![0.0f32; c.dims().k * BYTE_VOCAB], Some(CortexScratch::new(c.dims()))),
        None => (Vec::new(), Vec::new(), None),
    };
    for b in input.bytes() {
        if let (Some((c, st)), Some(sc)) = (cx.as_mut(), scratch.as_mut()) {
            let scores = mem.component_scores(&mem.history);
            let (prev, flags) = crate::cortex::step_inputs_for(&scores, mem, &mut feat, &mut logp, c.uses_feat_v3());
            c.step_with_scratch(st, prev, &feat, &logp, flags, sc);
        }
        mem.read_byte(b);
    }
}

/// Generates up to `max_len` bytes after what `mem` (and the cortex state) has read.
///
/// Each byte: the model's potentials (the cortex logits, or the tables' mixed potentials
/// without a cortex) minus the anti-loop penalty. With `temperature` 0 the strongest wins
/// (greedy); above 0 a byte is drawn with probability proportional to exp(wave / T), the
/// uniform number coming from SplitMix64 over the seed, the step and the bytes generated so
/// far (deterministic, no `rand`). With `stop_at_end`, generation also ends when the model
/// writes a protocol marker (` R: ` or ` P: `, i.e. it starts another turn): the marker is
/// not part of the answer.
/// How contrastive guidance weight decays inside a word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GuideDecay {
    /// Long tail: 1, 0.6, 0.35, 0.2, then 0.1 until the word ends (default).
    Tail,
    /// Short decay: 1, 0.5, 0.25, then 0 (`--guia-corta`).
    Short,
    /// Constant weight 1.0 on every byte (`diagnosticar` full-byte mode).
    Flat,
    /// Only at the first byte of a word: 1.0 at pos 0, else 0.0 (`diagnosticar` word-start mode).
    WordStartOnly,
}

impl GuideDecay {
    pub(crate) fn from_tail(tail: bool) -> Self {
        if tail { Self::Tail } else { Self::Short }
    }
}

/// The unconditioned side of contrastive guidance: a copy of the stream that read the protocol
/// without a question (`P:  R: `), and how strongly to steer away from it.
pub(crate) struct Guide<'a> {
    pub(crate) alpha: f32,
    pub(crate) mem: &'a mut Memory,
    pub(crate) st: &'a mut CortexState,
    /// In-word decay schedule of the guidance weight.
    pub(crate) decay: GuideDecay,
    /// Word reranking: at a word start, roll out the word for the best `rerank` first bytes and
    /// keep the one with the highest mean log-probability (0 or 1 = off).
    pub(crate) rerank: usize,
    /// Inhibition of return: score subtracted from a rolled-out word (4+ letters) already
    /// written in this answer.
    pub(crate) inhibit: f32,
    /// Plausibility threshold of the contrast (see [`contrast`]).
    pub(crate) plaus: f32,
}

/// Controlled sampling options when generating (`--temp` / `--temperatura`, `--top-p`, `--min-p`).
/// `temperature <= 0.0` is greedy (always selects the highest-scoring allowed byte).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleOptions {
    /// Softmax temperature over candidate waves: `0.0` = greedy, `> 0.0` = deterministic sampling.
    pub temperature: f32,
    /// Nucleus (top-p) probability mass cutoff in `(0.0, 1.0]`; `1.0` disables truncation.
    pub top_p: f32,
    /// Minimum probability relative to the top candidate in `[0.0, 1.0]`; `0.0` disables filtering.
    pub min_p: f32,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self::greedy()
    }
}

impl SampleOptions {
    #[inline]
    pub const fn greedy() -> Self {
        Self { temperature: 0.0, top_p: 1.0, min_p: 0.0 }
    }
}

/// Decoding options of the guidance (`--guia`, `--guia-cola`, `--releer`, `--inhibir`).
#[derive(Clone, Copy, Debug, Default)]
pub struct GuideOptions {
    pub alpha: f32,
    pub tail: bool,
    pub rerank: usize,
    pub inhibit: f32,
    /// Plausibility threshold (`--plausibilidad`, 0 = off).
    pub plaus: f32,
}

/// Default plausibility threshold of the guidance (`--plausibilidad`): only bytes whose
/// probability with the question is at least this fraction of the best one are steered.
pub const GUIDE_PLAUSIBILITY: f32 = 0.05;

/// Exact log-softmax of 256 logits in `f64` for shift-invariant log-probabilities.
#[inline]
fn log_softmax(logits: &[f32; BYTE_VOCAB]) -> [f32; BYTE_VOCAB] {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let sum: f64 = logits.iter().map(|&v| ((v - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    let mut out = [0.0f32; BYTE_VOCAB];
    for (o, &v) in out.iter_mut().zip(logits.iter()) {
        *o = (v as f64 - lse) as f32;
    }
    out
}

/// Contrastive combination `(1 + a) * log_softmax(lc) - a * log_softmax(lu)` with the adaptive
/// plausibility constraint of contrastive decoding (Li et al. 2023). Normalizing both streams to
/// log-probabilities removes any constant logit offset between conditional and unconditional
/// branches, keeping `END_OF_SAMPLE` on the exact same scale (`pot[0x03] = lp_c[0x03]`, without
/// contrastive boost or artificial suppression). Bytes with `lp_c[b] < max(lp_c) + ln(plaus)`
/// are masked to `-inf`. When `a <= 0.0`, `lc` is returned untouched. `plaus <= 0.0` disables
/// masking.
pub(crate) fn contrast(lc: &[f32; BYTE_VOCAB], lu: &[f32; BYTE_VOCAB], a: f32, plaus: f32) -> [f32; BYTE_VOCAB] {
    if a <= 0.0 {
        return *lc;
    }
    let lp_c = log_softmax(lc);
    let lp_u = log_softmax(lu);
    let end = END_OF_SAMPLE as usize;
    let max_c = lp_c.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut pot = [f32::NEG_INFINITY; BYTE_VOCAB];
    // If the conditional model already picked `END_OF_SAMPLE` as its top prediction, respect
    // the stop decision directly instead of letting a boosted continuation byte override `<= 0`
    // log-probabilities and suppress natural closure.
    if lp_c[end] >= max_c {
        if plaus <= 0.0 {
            return lp_c;
        }
        let thr = max_c + plaus.ln();
        for b in 0..BYTE_VOCAB {
            if lp_c[b] >= thr {
                pot[b] = lp_c[b];
            }
        }
        return pot;
    }
    if plaus <= 0.0 {
        for b in 0..BYTE_VOCAB {
            pot[b] = if b == end { lp_c[b] } else { (1.0 + a) * lp_c[b] - a * lp_u[b] };
        }
        return pot;
    }
    let thr = max_c + plaus.ln();
    for b in 0..BYTE_VOCAB {
        if lp_c[b] >= thr {
            pot[b] = if b == end { lp_c[b] } else { (1.0 + a) * lp_c[b] - a * lp_u[b] };
        }
    }
    pot
}

/// Anti-loop penalty scale computed over the unmasked 256 logits of `raw_potentials`: half the
/// gap between the maximum and mean finite logit. Computing this before `contrast()` masks
/// implausible bytes to `-inf` keeps the anti-loop penalty at full strength when `plaus > 0`.
#[inline]
pub(crate) fn repeat_penalty_scale(raw_potentials: &[f32; BYTE_VOCAB]) -> f32 {
    let mut max_r = f32::NEG_INFINITY;
    let mut sum_r = 0.0f32;
    let mut cnt_r = 0usize;
    for &v in raw_potentials.iter() {
        if v.is_finite() {
            max_r = max_r.max(v);
            sum_r += v;
            cnt_r += 1;
        }
    }
    if cnt_r > 1 {
        let mean_r = sum_r / cnt_r as f32;
        0.5 * (max_r - mean_r).max(1e-3)
    } else {
        0.0
    }
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 0x80
}

/// Detects immediate short-burst repetitions of period 1 to 4 bytes at the tail of `out` if `cand`
/// were appended, returning the burst excess count (`0` for normal text, `>= 1` for bursts).
///
/// Thresholds preserve normal Spanish/English/code sequences:
/// - `END_OF_SAMPLE`, `' '`, `'\n'`, `'\t'` are exempt (never suppresses closure or indentation).
/// - Period `1`: allows doubled letters (`"ll"`, `"rr"`, `"ee"`, `"oo"`), 3-byte punctuation
///   (`"..."`, `"```"`, `"---"`), and up to 4 identical digits (`"10000"`), penalizing longer runs
///   such as `"JJJ..."` or `"====..."`.
/// - Periods `2..=4`: penalizes starting at the 3rd full consecutive copy of a `p`-byte motif
///   (`"ababab"`, `"123123123"`, `"abcdabcdabcd"`), preserving natural words like `"banana"`.
pub(crate) fn short_burst_repeats(out: &[u8], cand: u8) -> u32 {
    if cand == END_OF_SAMPLE || cand == b' ' || cand == b'\n' || cand == b'\t' {
        return 0;
    }
    let n = out.len();
    if n < 2 {
        return 0;
    }
    let mut burst = 0u32;

    // Period 1: trailing run of identical bytes.
    if out[n - 1] == cand {
        let run = out.iter().rev().take_while(|&&b| b == cand).count();
        let limit = if cand.is_ascii_alphabetic() || cand >= 0x80 {
            2 // 3rd consecutive identical letter/UTF-8 byte (e.g. "JJ" + 'J')
        } else if cand.is_ascii_digit() {
            4 // 5th consecutive identical digit (preserves "1000", "10000")
        } else {
            3 // 4th consecutive identical punctuation/symbol (preserves "...", "```", "---")
        };
        if run >= limit {
            burst = burst.max((run - limit + 1) as u32);
        }
    }

    // Periods 2..=4: 3rd full consecutive copy of a p-byte motif (matched >= 2 * p).
    for p in 2..=4usize {
        if n + 1 < 3 * p || out[n - p] != cand {
            continue;
        }
        let mut matched = 1usize; // S[n] == S[n - p] already verified
        let mut idx = n;
        let max_scan = 6 * p;
        while idx > p && out[idx - 1] == out[idx - 1 - p] {
            matched += 1;
            idx -= 1;
            if matched >= max_scan {
                break;
            }
        }
        if matched >= 2 * p {
            let excess = ((matched - 2 * p) / p + 1) as u32;
            burst = burst.max(excess);
        }
    }

    burst
}

/// Applies dodecagram and 1–4 byte short-burst repeat penalties onto `potentials` into `waves`.
/// Returns `(best_byte, best_score, has_non_burst)` where `has_non_burst` is true if at least one
/// finite allowed candidate is not a short-burst repetition.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_candidate_waves(
    potentials: &[f32; BYTE_VOCAB],
    out_bytes: &[u8],
    recent_dodecagrams: &HashMap<(usize, u8), u32>,
    dodeca_bucket: usize,
    repeat_penalty: f32,
    end_allowed: bool,
    waves: &mut [f32; BYTE_VOCAB],
) -> (u8, f32, bool) {
    let mut best_b = b' ';
    let mut best_score = f32::NEG_INFINITY;
    let mut has_non_burst = false;
    for (b, &base_p) in potentials.iter().enumerate() {
        let cand = b as u8;
        waves[b] = f32::NEG_INFINITY;
        // Printable ASCII, newline, UTF-8 bytes and the end-of-sample byte are allowed
        if !base_p.is_finite() || (cand < 0x20 && cand != b'\n' && cand != END_OF_SAMPLE) {
            continue;
        }
        if cand == END_OF_SAMPLE && !end_allowed {
            continue;
        }
        let mut wave = base_p;
        let mut burst = 0u32;
        if cand != b' ' && cand != b'\n' && cand != END_OF_SAMPLE {
            let repeats = recent_dodecagrams.get(&(dodeca_bucket, cand)).copied().unwrap_or(0);
            burst = short_burst_repeats(out_bytes, cand);
            wave -= repeat_penalty * (repeats as f32 + 2.0 * burst as f32);
        }
        if burst == 0 {
            has_non_burst = true;
        }
        waves[b] = wave;
        if wave > best_score {
            best_score = wave;
            best_b = cand;
        }
    }
    (best_b, best_score, has_non_burst)
}

/// Guided potentials (no anti-loop penalty) for the rollouts of word reranking.
#[allow(clippy::too_many_arguments)]
fn guided_potentials(
    c: &Cortex,
    mem: &Memory,
    st: &mut CortexState,
    h: &[u8; HISTORY_LEN],
    gmem: &Memory,
    gst: &mut CortexState,
    gh: &[u8; HISTORY_LEN],
    alpha: f32,
    decay: GuideDecay,
    plaus: f32,
    feat: &mut [f32],
    logp: &mut [f32],
    scratch: &mut CortexScratch,
) -> [f32; BYTE_VOCAB] {
    let lc = cortex_potentials(c, mem, st, h, feat, logp, scratch);
    if alpha <= 0.0 {
        return lc;
    }
    let lu = cortex_potentials(c, gmem, gst, gh, feat, logp, scratch);
    contrast(&lc, &lu, alpha * word_decay(h, decay), plaus)
}

/// Greedy rollout of the word that starts with `first` (until the next non-word byte, at most
/// 12 more bytes) on copies of both states. Returns the word (lowercased) and the mean
/// log-probability of its bytes and of the byte that ends it. The streams are left as found.
#[allow(clippy::too_many_arguments)]
fn rollout_word(
    c: &Cortex,
    mem: &mut Memory,
    st: &CortexState,
    h0: &[u8; HISTORY_LEN],
    g: &mut Guide<'_>,
    gh0: &[u8; HISTORY_LEN],
    first: u8,
    first_lp: f32,
    feat: &mut [f32],
    logp: &mut [f32],
    scratch: &mut CortexScratch,
) -> (Vec<u8>, f32) {
    let snap = (mem.conv_history, mem.brace_depth, mem.paren_depth, mem.bracket_depth, mem.answer_offset);
    let gsnap = (g.mem.conv_history, g.mem.brace_depth, g.mem.paren_depth, g.mem.bracket_depth, g.mem.answer_offset);
    let (mut st2, mut gst2) = (st.clone(), g.st.clone());
    let (mut h, mut gh) = (*h0, *gh0);
    let mut word = vec![first.to_ascii_lowercase()];
    let (mut lp_sum, mut n) = (first_lp, 1usize);
    let mut b = first;
    for _ in 0..12 {
        mem.update_delimiter_depth(b);
        mem.advance_generation_cursor(b);
        if mem.in_response_segment {
            mem.answer_offset += 1;
        }
        g.mem.update_delimiter_depth(b);
        g.mem.advance_generation_cursor(b);
        if g.mem.in_response_segment {
            g.mem.answer_offset += 1;
        }
        h.copy_within(1..HISTORY_LEN, 0);
        h[HISTORY_LEN - 1] = b;
        gh.copy_within(1..HISTORY_LEN, 0);
        gh[HISTORY_LEN - 1] = b;
        let pot = guided_potentials(c, mem, &mut st2, &h, g.mem, &mut gst2, &gh, g.alpha, g.decay, g.plaus, feat, logp, scratch);
        let m = pot.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = pot.iter().filter(|v| v.is_finite()).map(|&v| (v - m).exp()).sum();
        let mut next = b' ';
        let mut best = f32::NEG_INFINITY;
        for (k, &v) in pot.iter().enumerate() {
            let cand = k as u8;
            if !v.is_finite() || (cand < 0x20 && cand != b'\n' && cand != END_OF_SAMPLE) {
                continue;
            }
            if v > best {
                best = v;
                next = cand;
            }
        }
        if best.is_finite() && z > 0.0 {
            lp_sum += best - m - z.ln();
        }
        n += 1;
        if !is_word_byte(next) {
            break;
        }
        word.push(next.to_ascii_lowercase());
        b = next;
    }
    mem.conv_history = snap.0;
    mem.brace_depth = snap.1;
    mem.paren_depth = snap.2;
    mem.bracket_depth = snap.3;
    mem.answer_offset = snap.4;
    g.mem.conv_history = gsnap.0;
    g.mem.brace_depth = gsnap.1;
    g.mem.paren_depth = gsnap.2;
    g.mem.bracket_depth = gsnap.3;
    g.mem.answer_offset = gsnap.4;
    (word, lp_sum / n as f32)
}

/// Guidance weight by position in the current word according to `decay`.
fn word_decay(history: &[u8; HISTORY_LEN], decay: GuideDecay) -> f32 {
    let pos = history.iter().rev().take_while(|&&b| is_word_byte(b)).count();
    match decay {
        GuideDecay::Tail => [1.0, 0.6, 0.35, 0.2].get(pos).copied().unwrap_or(0.1),
        GuideDecay::Short => [1.0, 0.5, 0.25].get(pos).copied().unwrap_or(0.0),
        GuideDecay::Flat => 1.0,
        GuideDecay::WordStartOnly => if pos == 0 { 1.0 } else { 0.0 },
    }
}

/// The cortex logits for the next byte after `history` while generating (`mem` holds the
/// conversation state, `st` the recurrent state, `scratch` reusable forward buffers).
pub(crate) fn cortex_potentials(
    c: &Cortex,
    mem: &Memory,
    st: &mut CortexState,
    history: &[u8; HISTORY_LEN],
    feat: &mut [f32],
    logp: &mut [f32],
    scratch: &mut CortexScratch,
) -> [f32; BYTE_VOCAB] {
    let scores = mem.component_scores(history);
    let prev = history[HISTORY_LEN - 1];
    crate::cortex::table_features_for(&scores, mem, prev, feat, c.uses_feat_v3());
    crate::cortex::table_logp(&scores, logp);
    let flags = crate::cortex::step_flags_for(mem, prev);
    c.step_with_scratch(st, prev, feat, logp, flags, scratch)
}

/// When the end byte may be chosen while generating (diagnostics; the default allows it always).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EndRule {
    /// The end byte is excluded unless its probability (softmax of the potentials) reaches this.
    pub(crate) min_prob: f32,
    /// The end byte is excluded before this many bytes.
    pub(crate) min_len: usize,
}

/// Generates up to `max_len` bytes with an [`EndRule`] and optional contrastive [`Guide`]; also returns the probability of the end byte at
/// the last step (when it stopped by itself, how sure it was).
pub(crate) fn generate_answer_rule(
    mem: &mut Memory,
    mut cx: Option<(&Cortex, &mut CortexState)>,
    max_len: usize,
    stop_at_end: bool,
    sample_opts: SampleOptions,
    seed: u64,
    rule: EndRule,
    mut guide: Option<Guide<'_>>,
) -> (Vec<u8>, StopReason, f32) {
    let mut p_end = 0.0f32;
    let mut guide_history = guide.as_ref().map_or([b' '; HISTORY_LEN], |g| g.mem.history);
    let snapshot = GenerationSnapshot {
        conv_history: mem.conv_history,
        brace_depth: mem.brace_depth,
        paren_depth: mem.paren_depth,
        bracket_depth: mem.bracket_depth,
        answer_offset: mem.answer_offset,
    };
    let (mut feat, mut logp, mut scratch) = match &cx {
        Some((c, _)) => (vec![0.0f32; c.dims().f], vec![0.0f32; c.dims().k * BYTE_VOCAB], Some(CortexScratch::new(c.dims()))),
        None => (Vec::new(), Vec::new(), None),
    };
    let mut out_bytes: Vec<u8> = Vec::with_capacity(max_len);
    let mut reason = StopReason::Length;
    let mut probe_history = mem.history;
    let mut recent_dodecagrams: HashMap<(usize, u8), u32> = HashMap::with_capacity(max_len);
    let mut stream_hash = 0xCBF2_9CE4_8422_2325u64;
    let mut waves = [f32::NEG_INFINITY; BYTE_VOCAB];
    // Content words already written in this answer (inhibition of return) and the current one.
    let mut written: std::collections::HashSet<Vec<u8>> = std::collections::HashSet::new();
    let mut cur_word: Vec<u8> = Vec::new();

    for step in 0..max_len {
        let raw_potentials = match (cx.as_mut(), scratch.as_mut()) {
            (Some((c, st)), Some(sc)) => cortex_potentials(c, mem, st, &probe_history, &mut feat, &mut logp, sc),
            _ => mem.predict(&probe_history),
        };
        // Contrastive guidance on the question: (1+a) log_softmax(with) - a log_softmax(without),
        // decayed inside each word according to `g.decay`.
        let (potentials, effective_a) = match (guide.as_mut(), cx.as_ref(), scratch.as_mut()) {
            (Some(g), Some((c, _)), Some(sc)) if g.alpha > 0.0 && mem.in_response_segment => {
                let lu = cortex_potentials(c, g.mem, g.st, &guide_history, &mut feat, &mut logp, sc);
                let a = g.alpha * word_decay(&probe_history, g.decay);
                (contrast(&raw_potentials, &lu, a, g.plaus), a)
            }
            _ => (raw_potentials, 0.0),
        };
        let dodeca_bucket = crate::context_tables::context_key(&probe_history, 0x0C00_0000_0000_000C) as usize;
        // Finite-only softmax stats for `p_end`: implausible bytes masked to -inf contribute 0
        // probability and never distort z or p_end.
        let mut max_p = f32::NEG_INFINITY;
        for &v in potentials.iter() {
            if v.is_finite() {
                max_p = max_p.max(v);
            }
        }
        {
            let z: f32 = potentials.iter().filter(|v| v.is_finite()).map(|&v| (v - max_p).exp()).sum();
            let end_v = potentials[END_OF_SAMPLE as usize];
            p_end = if end_v.is_finite() && z > 0.0 {
                (end_v - max_p).exp() / z
            } else {
                0.0
            };
        }
        let end_allowed = out_bytes.len() >= rule.min_len && p_end >= rule.min_prob;

        // Anti-loop penalty, scaled from the unmasked 256 logits of `raw_potentials` and matched
        // to the `(1 + effective_a)` logit scale of contrastive guidance so boosted tokens cannot
        // overwhelm the anti-loop penalty under `plaus > 0`. Masked (-inf) bytes are still skipped.
        let repeat_penalty = (1.0 + effective_a) * repeat_penalty_scale(&raw_potentials);

        let (mut best_b, mut best_score, has_non_burst) = score_candidate_waves(
            &potentials,
            &out_bytes,
            &recent_dodecagrams,
            dodeca_bucket,
            repeat_penalty,
            end_allowed,
            &mut waves,
        );
        // Fallback if all plausible bytes were disallowed control characters (or masked END_OF_SAMPLE),
        // or if the plausibility mask left only a 1-4 byte burst candidate trapped in a loop:
        // widen to the unmasked raw potentials with the same anti-loop penalties.
        if !best_score.is_finite() || (effective_a > 0.0 && !has_non_burst) {
            let raw_penalty = repeat_penalty_scale(&raw_potentials);
            let (fb_b, fb_score, _) = score_candidate_waves(
                &raw_potentials,
                &out_bytes,
                &recent_dodecagrams,
                dodeca_bucket,
                raw_penalty,
                end_allowed,
                &mut waves,
            );
            best_b = fb_b;
            best_score = fb_score;
        }

        let mut chosen = if sample_opts.temperature > 0.0 {
            let z = splitmix64(splitmix64(stream_hash ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ seed);
            let u = (z >> 11) as f64 / (1u64 << 53) as f64;
            sample_from_waves_opts(&waves, best_score, sample_opts, u)
        } else {
            best_b
        };

        // Word reranking at a word start (greedy only): roll out the word of the best first
        // bytes when they are close (or always, with inhibition of return) and keep the best.
        let at_word_start = !is_word_byte(probe_history[HISTORY_LEN - 1]);
        if let (Some((c, st)), Some(g), Some(sc)) = (cx.as_mut(), guide.as_mut(), scratch.as_mut()) {
            if sample_opts.temperature <= 0.0 && g.rerank >= 2 && mem.in_response_segment && at_word_start && is_word_byte(chosen) {
                let m = best_score;
                let z: f32 = waves.iter().filter(|v| v.is_finite()).map(|&v| (v - m).exp()).sum();
                let mut cands: Vec<(u8, f32)> = (0..BYTE_VOCAB)
                    .filter(|&b| waves[b].is_finite() && is_word_byte(b as u8))
                    .map(|b| (b as u8, waves[b]))
                    .collect();
                cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                cands.truncate(g.rerank);
                let contested = cands.len() >= 2 && (cands[1].1 - cands[0].1).exp() >= 0.3;
                if contested || g.inhibit > 0.0 {
                    let mut best_c = (chosen, f32::NEG_INFINITY);
                    for &(b, w) in &cands {
                        let lp = w - m - z.ln();
                        let (word, mean_lp) = rollout_word(c, mem, st, &probe_history, g, &guide_history, b, lp, &mut feat, &mut logp, sc);
                        let mut score = mean_lp;
                        if word.len() >= 4 && written.contains(&word) {
                            score -= g.inhibit;
                        }
                        if score > best_c.1 {
                            best_c = (b, score);
                        }
                    }
                    chosen = best_c.0;
                }
            }
        }
        if is_word_byte(chosen) {
            cur_word.push(chosen.to_ascii_lowercase());
        } else {
            if cur_word.len() >= 4 {
                written.insert(std::mem::take(&mut cur_word));
            }
            cur_word.clear();
        }

        if chosen == END_OF_SAMPLE && stop_at_end {
            reason = StopReason::EndByte;
            break;
        }
        mem.update_delimiter_depth(chosen);
        mem.advance_generation_cursor(chosen);
        if mem.in_response_segment {
            mem.answer_offset += 1;
        }
        if let Some(g) = guide.as_mut() {
            g.mem.update_delimiter_depth(chosen);
            g.mem.advance_generation_cursor(chosen);
            if g.mem.in_response_segment {
                g.mem.answer_offset += 1;
            }
            guide_history.copy_within(1..HISTORY_LEN, 0);
            guide_history[HISTORY_LEN - 1] = chosen;
        }
        out_bytes.push(chosen);
        stream_hash = (stream_hash ^ chosen as u64).wrapping_mul(0x0000_0100_0000_01B3);
        *recent_dodecagrams.entry((dodeca_bucket, chosen)).or_insert(0) += 1;

        if stop_at_end {
            let mlen = protocol_marker_suffix_len(&out_bytes);
            if mlen > 0 {
                out_bytes.truncate(out_bytes.len() - mlen);
                reason = StopReason::Marker;
                break;
            }
        }
        probe_history.copy_within(1..HISTORY_LEN, 0);
        probe_history[HISTORY_LEN - 1] = chosen;
    }

    mem.conv_history = snapshot.conv_history;
    mem.brace_depth = snapshot.brace_depth;
    mem.paren_depth = snapshot.paren_depth;
    mem.bracket_depth = snapshot.bracket_depth;
    mem.answer_offset = snapshot.answer_offset;
    (out_bytes, reason, p_end)
}

/// Potentials of every evaluation configuration before one held-out byte.
struct EvalRecord {
    pots: Vec<[f32; BYTE_VOCAB]>,
    target: u8,
    in_answer: bool,
    hits: [bool; 8],
}

/// Configurations compared by `evaluar` on a brain with a cortex.
const CORTEX_CONFIGS: [&str; 5] = ["córtex", "córtex sin 24-48B", "córtex: cabeza propia", "mezcla (solo tablas)", "mezcla sin 12-48B"];

/// Ablation configurations: name and the components switched off (see `COMPONENT_NAMES`).
const ABLATIONS: [(&str, &[usize]); 7] = [
    ("completo", &[]),
    ("sin puente", &[7]),
    ("sin 12-48B", &[4, 5, 6]),
    ("sin pal2", &[10]),
    ("sin palP", &[11]),
    ("sin palabras", &[10, 11]),
    ("solo 1-4B", &[3, 4, 5, 6, 7, 10, 11]),
];

/// Bytes per dataset used to fit the softmax temperature.
const CALIBRATION_BYTES_PER_SOURCE: usize = 3000;

struct EvalAcc {
    /// The end byte at the real end of answers: count, bits, argmax hits, probability.
    end_n: u64,
    end_bits: f64,
    end_hits: u64,
    end_prob: f64,
    bytes: u64,
    constant_hits: u64,
    answer_bytes: u64,
    nll: Vec<f64>,
    answer_nll: Vec<f64>,
    argmax_hits: Vec<u64>,
    gzip_bits: f64,
}

impl EvalAcc {
    fn new(n: usize) -> Self {
        Self {
            end_n: 0,
            end_bits: 0.0,
            end_hits: 0,
            end_prob: 0.0,
            bytes: 0,
            constant_hits: 0,
            answer_bytes: 0,
            nll: vec![0.0; n],
            answer_nll: vec![0.0; n],
            argmax_hits: vec![0; n],
            gzip_bits: 0.0,
        }
    }
    fn pct(&self, hits: u64) -> f64 {
        100.0 * hits as f64 / self.bytes.max(1) as f64
    }
    fn bpb(&self, k: usize) -> f64 {
        self.nll[k] / std::f64::consts::LN_2 / self.bytes.max(1) as f64
    }
    fn answer_bpb(&self, k: usize) -> f64 {
        self.answer_nll[k] / std::f64::consts::LN_2 / self.answer_bytes.max(1) as f64
    }
    fn add(&mut self, o: &EvalAcc) {
        self.end_n += o.end_n;
        self.end_bits += o.end_bits;
        self.end_hits += o.end_hits;
        self.end_prob += o.end_prob;
        self.bytes += o.bytes;
        self.constant_hits += o.constant_hits;
        self.answer_bytes += o.answer_bytes;
        self.gzip_bits += o.gzip_bits;
        for k in 0..self.nll.len() {
            self.nll[k] += o.nll[k];
            self.answer_nll[k] += o.answer_nll[k];
            self.argmax_hits[k] += o.argmax_hits[k];
        }
    }
}

/// Negative log-likelihood (nats) of `target` under softmax(potentials / temperature).
pub(crate) fn nll_at(potentials: &[f32; BYTE_VOCAB], target: u8, temperature: f64) -> f64 {
    let inv_t = 1.0 / temperature;
    let max = potentials.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) as f64;
    let sum: f64 = potentials
        .iter()
        .map(|&v| ((v as f64 - max) * inv_t).exp())
        .sum();
    sum.ln() - (potentials[target as usize] as f64 - max) * inv_t
}

/// Temperature minimizing the mean NLL on calibration data (golden-section search on log T).
fn fit_temperature(data: &[([f32; BYTE_VOCAB], u8)]) -> f64 {
    if data.is_empty() {
        return 1.0;
    }
    let loss = |log_t: f64| -> f64 {
        let t = log_t.exp();
        data.iter().map(|(p, y)| nll_at(p, *y, t)).sum::<f64>()
    };
    let (mut lo, mut hi) = ((0.01f64).ln(), (100.0f64).ln());
    let g = (5.0f64.sqrt() - 1.0) / 2.0;
    let mut x1 = hi - g * (hi - lo);
    let mut x2 = lo + g * (hi - lo);
    let (mut f1, mut f2) = (loss(x1), loss(x2));
    for _ in 0..40 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - g * (hi - lo);
            f1 = loss(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + g * (hi - lo);
            f2 = loss(x2);
        }
    }
    ((lo + hi) / 2.0).exp()
}

/// Size in bits of `data` compressed with raw deflate (gzip without headers) at maximum level.
fn deflate_bits(data: &[u8]) -> f64 {
    use flate2::{Compression, write::DeflateEncoder};
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::best());
    if enc.write_all(data).is_err() {
        return f64::NAN;
    }
    enc.finish().map(|v| v.len() as f64 * 8.0).unwrap_or(f64::NAN)
}

/// Index of the largest value (first one on ties).
fn argmax(values: &[f32]) -> u8 {
    let mut best = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as u8
}

/// If a generated answer contains a fenced ```rust block, tries to compile it with `rustc`
/// and runs it only if it compiles. Files go to `generado/`.
pub fn compile_rust_block_if_present(response: &str) {
    let Some(start) = response.find("```rust") else {
        return;
    };
    let after = &response[start + 7..];
    let code = after.split("```").next().unwrap_or(after);
    if !code.contains("fn main") {
        return;
    }
    let dir = PathBuf::from("generado");
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let src = dir.join("respuesta.rs");
    let exe = dir.join(if cfg!(windows) { "respuesta.exe" } else { "respuesta" });
    if fs::write(&src, code).is_err() {
        return;
    }
    match Command::new("rustc").arg(&src).arg("-o").arg(&exe).output() {
        Ok(out) if out.status.success() => {
            println!("  [rustc] el bloque Rust generado compila ({}). Salida al ejecutarlo:", src.display());
            if let Ok(run) = Command::new(&exe).output() {
                print!("{}", String::from_utf8_lossy(&run.stdout));
            }
        }
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr);
            let first = err.lines().find(|l| l.contains("error")).unwrap_or("error");
            println!("  [rustc] el bloque Rust generado no compila: {}", first.trim());
        }
        Err(e) => {
            eprintln!("  [rustc] no se pudo invocar rustc: {}", e);
        }
    }
}

fn push_window(window: &mut Vec<u8>, b: u8, len: usize) {
    if window.len() >= len {
        window.remove(0);
    }
    window.push(b);
}

/// Renders bytes for the console: valid UTF-8 is kept, newlines and sample ends are made visible.
fn visible(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .map(|c| match c {
            '\n' => '⏎',
            '\u{3}' => '¶',
            c if c.is_control() => '·',
            c => c,
        })
        .collect()
}

/// Longest answer generated per held-out question in `evaluar` (`--largo` changes it).
pub const GEN_EVAL_LEN: usize = 400;
/// Decodings compared in `evaluar`: 0 = greedy, otherwise a multiple of the fitted temperature.
/// At 1.0 the answers fill with rare bytes and broken UTF-8 (measured: 0.007 F1 vs 0.017
/// greedy), so it is not compared any more.
const GEN_EVAL_FACTORS: [f32; 2] = [0.0, 0.5];

/// Returns the byte length of a trailing turn-boundary protocol marker (` R: `, ` P: `,
/// `[MEMORIA] `, `[PREGUNTA] `, `[RESPUESTA] `, also with `\n`), or `0` if none matches.
pub(crate) fn protocol_marker_suffix_len(out: &[u8]) -> usize {
    let n = out.len();
    if n >= 4
        && (out[n - 3..] == *b"R: " || out[n - 3..] == *b"P: ")
        && (out[n - 4] == b' ' || out[n - 4] == b'\n')
    {
        return 4;
    }
    if n >= 10 && matches!(out[n - 1], b' ' | b'\n') {
        for tag in [b"[MEMORIA]".as_slice(), b"[PREGUNTA]".as_slice(), b"[RESPUESTA]".as_slice()] {
            let mlen = tag.len() + 1;
            if n >= mlen && &out[n - mlen..n - 1] == tag {
                return mlen;
            }
        }
    }
    0
}

/// Draws a byte from `waves` using softmax at `opts.temperature`, optionally filtered by
/// `opts.min_p` (relative to the highest probability candidate) and `opts.top_p` (nucleus
/// cumulative mass), using the deterministic uniform quantile `u` in `[0, 1)`.
pub(crate) fn sample_from_waves_opts(
    waves: &[f32; BYTE_VOCAB],
    max: f32,
    opts: SampleOptions,
    u: f64,
) -> u8 {
    let mut probs = [(0u8, 0.0f64); BYTE_VOCAB];
    let mut n = 0usize;
    let mut total = 0.0f64;
    let inv_t = 1.0 / (opts.temperature as f64);
    for (b, &v) in waves.iter().enumerate() {
        if v.is_finite() {
            let w = ((v as f64 - max as f64) * inv_t).exp();
            if w > 0.0 {
                probs[n] = (b as u8, w);
                n += 1;
                total += w;
            }
        }
    }
    if n == 0 || total <= 0.0 {
        return argmax(waves);
    }

    let use_min_p = opts.min_p > 0.0;
    let use_top_p = opts.top_p > 0.0 && opts.top_p < 1.0;
    if !use_min_p && !use_top_p {
        let mut target = u * total;
        let mut last = probs[0].0;
        for &(b, w) in &probs[..n] {
            last = b;
            if target < w {
                return b;
            }
            target -= w;
        }
        return last;
    }

    probs[..n].sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut kept = n;
    if use_min_p {
        let threshold = probs[0].1 * (opts.min_p.clamp(0.0, 1.0) as f64);
        kept = 1;
        while kept < n && probs[kept].1 >= threshold {
            kept += 1;
        }
    }

    if use_top_p && kept > 1 {
        let kept_total: f64 = probs[..kept].iter().map(|&(_, w)| w).sum();
        let cutoff = (opts.top_p.clamp(0.0, 1.0) as f64) * kept_total;
        let mut cum = 0.0f64;
        let mut nuc = 0usize;
        for &(_, w) in &probs[..kept] {
            cum += w;
            nuc += 1;
            if cum >= cutoff {
                break;
            }
        }
        kept = nuc.max(1);
    }

    let kept_total: f64 = probs[..kept].iter().map(|&(_, w)| w).sum();
    let mut target = u * kept_total;
    let mut last = probs[0].0;
    for &(b, w) in &probs[..kept] {
        last = b;
        if target < w {
            return b;
        }
        target -= w;
    }
    last
}

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Function words used only to measure generated answers in `evaluar` (language guess and
/// leaving them out of the content-word overlap). Generation never reads this list.
const EVAL_ES_WORDS: &[&str] = &[
    "el", "la", "los", "las", "de", "que", "y", "en", "un", "una", "es", "por", "para", "con",
    "se", "del", "al", "como", "más", "su", "lo", "sus", "pero", "este", "esta",
];
const EVAL_EN_WORDS: &[&str] = &[
    "the", "of", "and", "to", "in", "is", "that", "it", "for", "with", "as", "are", "on", "this",
    "be", "you", "was", "by", "or", "not", "can", "your", "have", "from", "an",
];

fn eval_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

/// `Some(true)` = Spanish, `Some(false)` = English, `None` = cannot tell.
fn guess_spanish(words: &[String]) -> Option<bool> {
    let es = words.iter().filter(|w| EVAL_ES_WORDS.contains(&w.as_str())).count();
    let en = words.iter().filter(|w| EVAL_EN_WORDS.contains(&w.as_str())).count();
    if es == en { None } else { Some(es > en) }
}

fn content_words(words: &[String]) -> std::collections::HashSet<&str> {
    words
        .iter()
        .filter(|w| {
            w.chars().count() >= 4
                && !EVAL_ES_WORDS.contains(&w.as_str())
                && !EVAL_EN_WORDS.contains(&w.as_str())
        })
        .map(|w| w.as_str())
        .collect()
}

/// Measures of generated answers against the real held-out answers.
#[derive(Default)]
pub(crate) struct GenAcc {
    pub(crate) n: u64,
    pub(crate) end_byte: u64,
    pub(crate) marker: u64,
    pub(crate) length: u64,
    pub(crate) lang_n: u64,
    pub(crate) lang_ok: u64,
    pub(crate) f1_sum: f64,
    pub(crate) rep_sum: f64,
    pub(crate) len_sum: u64,
}

impl GenAcc {
    pub(crate) fn add(&mut self, answer: &str, reference: &str, reason: StopReason) {
        self.n += 1;
        match reason {
            StopReason::EndByte => self.end_byte += 1,
            StopReason::Marker => self.marker += 1,
            StopReason::Length => self.length += 1,
        }
        self.len_sum += answer.len() as u64;
        let gen_words = eval_words(answer);
        let ref_words = eval_words(reference);
        if let Some(ref_es) = guess_spanish(&ref_words) {
            self.lang_n += 1;
            self.lang_ok += (guess_spanish(&gen_words) == Some(ref_es)) as u64;
        }
        let g = content_words(&gen_words);
        let r = content_words(&ref_words);
        let common = g.intersection(&r).count() as f64;
        if common > 0.0 {
            let p = common / g.len() as f64;
            let rc = common / r.len() as f64;
            self.f1_sum += 2.0 * p * rc / (p + rc);
        }
        if gen_words.len() >= 3 {
            let trigrams: Vec<&[String]> = gen_words.windows(3).collect();
            let mut seen = std::collections::HashSet::new();
            let repeated = trigrams.iter().filter(|t| !seen.insert(**t)).count();
            self.rep_sum += repeated as f64 / trigrams.len() as f64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contrast_alpha_zero_returns_lc_untouched() {
        let mut lc = [-8.0f32; BYTE_VOCAB];
        let mut lu = [-1.0f32; BYTE_VOCAB];
        lc[b'a' as usize] = 0.0;
        lc[b'e' as usize] = -3.1; // below ln(0.05) = -2.996
        lu[b'e' as usize] = -15.0;
        assert_eq!(contrast(&lc, &lu, 0.0, GUIDE_PLAUSIBILITY), lc);
        assert_eq!(contrast(&lc, &lu, -1.0, GUIDE_PLAUSIBILITY), lc);
    }

    #[test]
    fn contrast_plausibility_masks_implausible_bytes_to_neg_inf_and_zero_prob() {
        let mut lc = [-3.5f32; BYTE_VOCAB]; // exp(-3.5) ~= 0.030 < 0.05
        let mut lu = [0.0f32; BYTE_VOCAB];
        lc[b'a' as usize] = 0.0;  // plausible (ratio 1.0)
        lc[b'e' as usize] = -1.5; // plausible (ratio 0.223 >= 0.05)
        // Make an implausible byte look hugely boosted without the plausibility mask.
        lu[b'z' as usize] = -25.0;
        lu[b'a' as usize] = -0.2;
        lu[b'e' as usize] = -1.0;

        let pot = contrast(&lc, &lu, 2.0, GUIDE_PLAUSIBILITY);
        assert!(pot[b'a' as usize].is_finite());
        assert!(pot[b'e' as usize].is_finite());
        for b in 0..BYTE_VOCAB {
            if b != b'a' as usize && b != b'e' as usize {
                assert_eq!(
                    pot[b],
                    f32::NEG_INFINITY,
                    "implausible byte {} must be masked to -inf",
                    b
                );
            }
        }
        // Under sampling across 1000 uniform quantiles, masked bytes have exact probability 0.
        let max_p = pot[b'a' as usize].max(pot[b'e' as usize]);
        let unit_temp = SampleOptions { temperature: 1.0, ..SampleOptions::default() };
        for k in 0..1000 {
            let u = (k as f64 + 0.5) / 1000.0;
            let drawn = sample_from_waves_opts(&pot, max_p, unit_temp, u);
            assert!(
                drawn == b'a' || drawn == b'e',
                "masked implausible byte {} was sampled at u={}",
                drawn,
                u
            );
        }
        // Even with heavy repeat penalties on plausible bytes, no masked byte can beat them.
        let mut penalized = pot;
        penalized[b'a' as usize] -= 1000.0;
        penalized[b'e' as usize] -= 1000.0;
        let winner = argmax(&penalized);
        assert!(winner == b'a' || winner == b'e');
    }

    #[test]
    fn contrast_does_not_boost_end_of_sample_and_repeat_penalty_stays_stable() {
        let end = END_OF_SAMPLE as usize;
        let mut lc = [-10.0f32; BYTE_VOCAB];
        let mut lu = [-2.0f32; BYTE_VOCAB];
        lc[b'a' as usize] = 0.0;
        lc[b'x' as usize] = -1.0; // plausible (>= -2.996)
        lc[end] = -1.0;          // plausible (>= -2.996)
        lu[b'a' as usize] = -0.5;
        lu[b'x' as usize] = -4.0;
        // Extreme unconditional dip on END_OF_SAMPLE that previously caused premature stopping.
        lu[end] = -40.0;

        let lp_c = log_softmax(&lc);
        let lp_u = log_softmax(&lu);
        for plaus in [0.0, GUIDE_PLAUSIBILITY] {
            let pot = contrast(&lc, &lu, 2.0, plaus);
            assert_eq!(
                pot[end].to_bits(),
                lp_c[end].to_bits(),
                "END_OF_SAMPLE must keep lp_c[0x03] without contrastive boost (plaus={plaus})"
            );
            let expected_x = 3.0 * lp_c[b'x' as usize] - 2.0 * lp_u[b'x' as usize];
            assert!((pot[b'x' as usize] - expected_x).abs() < 1e-6);
        }

        // When END_OF_SAMPLE is implausible under plaus > 0, it stays masked to -inf.
        let mut lc_low_end = lc;
        lc_low_end[end] = -5.0; // exp(-5) ~= 0.0067 < 0.05
        let pot_low = contrast(&lc_low_end, &lu, 2.0, GUIDE_PLAUSIBILITY);
        assert_eq!(pot_low[end], f32::NEG_INFINITY);

        // `repeat_penalty_scale` computed on raw 256 logits stays at full scale even when
        // `contrast()` with `plaus = 0.05` masks 253 of 256 bytes to -inf.
        let raw_scale = repeat_penalty_scale(&lc);
        let masked = contrast(&lc, &lu, 2.0, GUIDE_PLAUSIBILITY);
        let masked_only_scale = repeat_penalty_scale(&masked);
        assert!(raw_scale > 4.5, "expected full scale (~4.9), got {raw_scale}");
        assert!(
            raw_scale > masked_only_scale,
            "raw scale ({raw_scale}) should stay larger than masked-only scale ({masked_only_scale})"
        );
    }

    #[test]
    fn contrast_is_shift_invariant_and_preserves_eos_balance() {
        let end = END_OF_SAMPLE as usize;
        let mut lc = [-9.0f32; BYTE_VOCAB];
        let mut lu = [-9.0f32; BYTE_VOCAB];
        lc[end] = 0.0;
        lc[b'a' as usize] = -0.3;
        lc[b'b' as usize] = -1.2;
        lu[end] = -0.4;
        lu[b'a' as usize] = -0.3;
        lu[b'b' as usize] = -0.8;

        // Large asymmetric constant offsets must leave `contrast()` invariant.
        let mut lc_shift = lc;
        let mut lu_shift = lu;
        for b in 0..BYTE_VOCAB {
            lc_shift[b] += 17.5;
            lu_shift[b] -= 23.0;
        }
        for plaus in [0.0, GUIDE_PLAUSIBILITY] {
            let p0 = contrast(&lc, &lu, 2.0, plaus);
            let p1 = contrast(&lc_shift, &lu_shift, 2.0, plaus);
            for b in 0..BYTE_VOCAB {
                if p0[b].is_finite() || p1[b].is_finite() {
                    assert!(
                        (p0[b] - p1[b]).abs() < 1e-4,
                        "shift invariance violated at byte {b} (plaus={plaus}): {} vs {}",
                        p0[b],
                        p1[b]
                    );
                } else {
                    assert_eq!(p0[b], p1[b]);
                }
            }
        }

        // Balance check 1: when conditional and unconditional distributions are identical up to
        // a large constant shift (e.g. lu shifted down by -10.0), EOS must NOT be suppressed
        // relative to other bytes when EOS is already the top conditional token.
        let mut lu_same_shifted = lc;
        for v in lu_same_shifted.iter_mut() {
            *v -= 10.0;
        }
        let pot_same = contrast(&lc, &lu_same_shifted, 2.0, GUIDE_PLAUSIBILITY);
        assert!(
            pot_same[end] > pot_same[b'a' as usize],
            "EOS was artificially suppressed by logit offset: eos={} vs 'a'={}",
            pot_same[end],
            pot_same[b'a' as usize]
        );

        // Balance check 1b: even if a lower-probability continuation token has a large
        // contrastive ratio `P_c/P_u`, when `END_OF_SAMPLE` is already the conditional argmax,
        // guidance must respect the stop decision (`pot[0x03] > pot['a']`).
        let mut lc_stop = [-9.0f32; BYTE_VOCAB];
        let mut lu_stop = [-9.0f32; BYTE_VOCAB];
        lc_stop[end] = 0.0;
        lc_stop[b'a' as usize] = -1.5;
        lu_stop[end] = -0.5;
        lu_stop[b'a' as usize] = -5.0;
        let pot_stop = contrast(&lc_stop, &lu_stop, 2.0, GUIDE_PLAUSIBILITY);
        assert!(
            pot_stop[end] > pot_stop[b'a' as usize],
            "EOS argmax was overridden by boosted continuation: eos={} vs 'a'={}",
            pot_stop[end],
            pot_stop[b'a' as usize]
        );

        // Balance check 2: when 'a' is the top conditional token and `lu[0x03]` plunges by -40,
        // EOS must NOT be artificially boosted above 'a'.
        let mut lc2 = [-9.0f32; BYTE_VOCAB];
        let mut lu2 = [-9.0f32; BYTE_VOCAB];
        lc2[b'a' as usize] = 0.0;
        lc2[end] = -1.0;
        lu2[b'a' as usize] = 0.0;
        lu2[end] = -40.0;
        let pot2 = contrast(&lc2, &lu2, 2.0, GUIDE_PLAUSIBILITY);
        assert!(
            pot2[b'a' as usize] > pot2[end],
            "EOS was artificially amplified above top token: 'a'={} vs eos={}",
            pot2[b'a' as usize],
            pot2[end]
        );
    }

    #[test]
    fn dodecagram_hashmap_matches_linear_scan_exact_parity() {
        // Verify O(1) HashMap counting matches the legacy O(L^2) Vec linear scan on every step
        // and every candidate byte, including repeated 12-byte contexts, spaces, and newlines.
        let mut hist = *b"abababababab";
        let mut map: HashMap<(usize, u8), u32> = HashMap::new();
        let mut vec_ref: Vec<(usize, u8)> = Vec::new();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;

        for step in 0..240usize {
            let bucket = crate::context_tables::context_key(&hist, 0x0C00_0000_0000_000C) as usize;
            let mut raw = [-8.0f32; BYTE_VOCAB];
            for b in b'a'..=b'f' {
                state = splitmix64(state ^ (step as u64) ^ (b as u64));
                raw[b as usize] = -((state % 500) as f32) / 100.0;
            }
            raw[b' ' as usize] = -2.0;
            raw[b'\n' as usize] = -3.0;
            let penalty = repeat_penalty_scale(&raw);

            let mut best_map = (b' ', f32::NEG_INFINITY);
            let mut best_vec = (b' ', f32::NEG_INFINITY);
            for (b, &base_p) in raw.iter().enumerate() {
                let cand = b as u8;
                if cand < 0x20 && cand != b'\n' && cand != END_OF_SAMPLE {
                    continue;
                }
                let mut w_map = base_p;
                let mut w_vec = base_p;
                if cand != b' ' && cand != b'\n' {
                    let r_map = map.get(&(bucket, cand)).copied().unwrap_or(0);
                    let r_vec = vec_ref.iter().filter(|&&(pb, pc)| pb == bucket && pc == cand).count() as u32;
                    assert_eq!(r_map, r_vec, "step {step} byte {cand}: count mismatch");
                    w_map -= penalty * r_map as f32;
                    w_vec -= penalty * r_vec as f32;
                }
                assert_eq!(w_map.to_bits(), w_vec.to_bits(), "step {step} byte {cand}: wave mismatch");
                if w_map > best_map.1 {
                    best_map = (cand, w_map);
                }
                if w_vec > best_vec.1 {
                    best_vec = (cand, w_vec);
                }
            }
            assert_eq!(best_map.0, best_vec.0, "step {step}: chosen byte mismatch");
            let chosen = best_map.0;
            *map.entry((bucket, chosen)).or_insert(0) += 1;
            vec_ref.push((bucket, chosen));
            // Periodically reset context to guarantee frequent collisions on the same dodecagram.
            if step % 16 == 15 {
                hist = *b"abababababab";
            } else {
                hist.copy_within(1..HISTORY_LEN, 0);
                hist[HISTORY_LEN - 1] = chosen;
            }
        }
        assert!(map.values().any(|&c| c > 1), "test must exercise repeated dodecagrams");
    }

    #[test]
    fn short_burst_guard_suppresses_1_to_4_byte_loops_and_preserves_normal_text() {
        // 1. Repetitive 1..=4 byte bursts are detected and escalate.
        assert_eq!(short_burst_repeats(b"JJ", b'J'), 1);
        assert_eq!(short_burst_repeats(b"JJJ", b'J'), 2);
        assert_eq!(short_burst_repeats(b"===", b'='), 1);
        assert_eq!(short_burst_repeats(b"0000", b'0'), 1);
        assert_eq!(short_burst_repeats(b"ababa", b'b'), 1);
        assert_eq!(short_burst_repeats(b"abababa", b'b'), 2);
        assert_eq!(short_burst_repeats(b"a a a ", b'a'), 1);
        assert_eq!(short_burst_repeats(b"12312312", b'3'), 1);
        assert_eq!(short_burst_repeats(b"abcdabcdabc", b'd'), 1);
        assert_eq!(short_burst_repeats(b"holaholahol", b'a'), 1);

        // 2. Normal text (doubled letters, "banana", "10000", "...", "```", indentation, EOS) is untouched.
        assert_eq!(short_burst_repeats(b"cal", b'l'), 0);
        assert_eq!(short_burst_repeats(b"per", b'r'), 0);
        assert_eq!(short_burst_repeats(b"banan", b'a'), 0);
        assert_eq!(short_burst_repeats(b"100", b'0'), 0);
        assert_eq!(short_burst_repeats(b"1000", b'0'), 0);
        assert_eq!(short_burst_repeats(b"..", b'.'), 0);
        assert_eq!(short_burst_repeats(b"``", b'`'), 0);
        assert_eq!(short_burst_repeats(b"        ", b' '), 0);
        assert_eq!(short_burst_repeats(b"\n\n\n\n", b'\n'), 0);
        assert_eq!(short_burst_repeats(b"JJJJ", END_OF_SAMPLE), 0);

        // Realistic Spanish/English/code sentence must incur zero burst penalty at every byte.
        let sample = b"La calle del perro tiene 10000 bananas... ```rust\n    let foo = 100;\n```";
        for i in 0..sample.len() {
            assert_eq!(
                short_burst_repeats(&sample[..i], sample[i]),
                0,
                "false positive at offset {i} ({:?})",
                sample[i] as char
            );
        }

        // 3. Wave scoring suppresses a dominant 'J' burst after "JJ" in favor of a clean byte,
        //    and flags `has_non_burst = false` if a plausibility mask left only the burst byte.
        let mut raw = [-10.0f32; BYTE_VOCAB];
        raw[b'J' as usize] = 0.0;
        raw[b'a' as usize] = -2.0;
        raw[END_OF_SAMPLE as usize] = -3.0;
        let penalty = repeat_penalty_scale(&raw);
        let empty_map = HashMap::new();
        let mut waves = [f32::NEG_INFINITY; BYTE_VOCAB];
        let (winner, _, has_non_burst) =
            score_candidate_waves(&raw, b"JJ", &empty_map, 0, penalty, true, &mut waves);
        assert!(has_non_burst);
        assert_eq!(winner, b'a', "short-burst guard must break 'JJJ' loop in favor of 'a'");
        assert_eq!(waves[END_OF_SAMPLE as usize], raw[END_OF_SAMPLE as usize]);

        // Trapped plausibility mask (only 'J' finite): `has_non_burst` is false so caller falls back.
        let mut trapped = [f32::NEG_INFINITY; BYTE_VOCAB];
        trapped[b'J' as usize] = -0.05;
        let (_, _, trapped_non_burst) =
            score_candidate_waves(&trapped, b"JJ", &empty_map, 0, penalty, true, &mut waves);
        assert!(!trapped_non_burst, "trapped single-byte burst must signal fallback");
    }

    #[test]
    fn controlled_sampling_top_p_min_p_and_guided_eos() {
        // Softmax weights at T = 1.0: 'a' = 1.0, 'b' = 0.5, 'c' = 0.2, 'd' = 0.05 (total = 1.75).
        // Normalized probs: 'a' = 0.5714, 'b' = 0.2857, 'c' = 0.1143, 'd' = 0.0286.
        let mut waves = [f32::NEG_INFINITY; BYTE_VOCAB];
        waves[b'a' as usize] = 0.0;
        waves[b'b' as usize] = (0.5f32).ln();
        waves[b'c' as usize] = (0.2f32).ln();
        waves[b'd' as usize] = (0.05f32).ln();

        // min_p = 0.25 keeps w >= 0.25 * 1.0 -> {'a', 'b'} only ('c'=0.2 and 'd'=0.05 dropped).
        let min_p_opts = SampleOptions { temperature: 1.0, top_p: 1.0, min_p: 0.25 };
        let mut saw_a = false;
        let mut saw_b = false;
        for k in 0..1000 {
            let u = (k as f64 + 0.5) / 1000.0;
            let b = sample_from_waves_opts(&waves, 0.0, min_p_opts, u);
            assert!(b == b'a' || b == b'b', "min_p=0.25 leaked tail byte {:?}", b as char);
            saw_a |= b == b'a';
            saw_b |= b == b'b';
        }
        assert!(saw_a && saw_b);

        // top_p = 0.80: 'a' (0.571) < 0.80, 'a'+'b' (0.857) >= 0.80 -> nucleus is {'a', 'b'}.
        let top_p_opts = SampleOptions { temperature: 1.0, top_p: 0.80, min_p: 0.0 };
        for k in 0..1000 {
            let u = (k as f64 + 0.5) / 1000.0;
            let b = sample_from_waves_opts(&waves, 0.0, top_p_opts, u);
            assert!(b == b'a' || b == b'b', "top_p=0.80 leaked byte {:?}", b as char);
        }

        // Tiny top_p = 0.01 always preserves at least the top-1 byte ('a').
        let tiny_top_p = SampleOptions { temperature: 1.0, top_p: 0.01, min_p: 0.0 };
        for k in 0..100 {
            let u = (k as f64 + 0.5) / 100.0;
            assert_eq!(sample_from_waves_opts(&waves, 0.0, tiny_top_p, u), b'a');
        }

        // Guidance + controlled sampling must preserve EOS (0x03) closure when conditional argmax is 0x03.
        let end = END_OF_SAMPLE as usize;
        let mut lc = [-10.0f32; BYTE_VOCAB];
        let mut lu = [-10.0f32; BYTE_VOCAB];
        lc[end] = 0.0;
        lc[b'a' as usize] = -1.8;
        lu[end] = -0.5;
        lu[b'a' as usize] = -5.0;
        let guided = contrast(&lc, &lu, 2.0, GUIDE_PLAUSIBILITY);
        let max_g = guided[end].max(guided[b'a' as usize]);
        let controlled = SampleOptions { temperature: 0.6, top_p: 0.8, min_p: 0.1 };
        let mut eos_hits = 0usize;
        for k in 0..1000 {
            let u = (k as f64 + 0.5) / 1000.0;
            if sample_from_waves_opts(&guided, max_g, controlled, u) == END_OF_SAMPLE {
                eos_hits += 1;
            }
        }
        assert!(
            eos_hits > 900,
            "guided controlled sampling must preserve strong EOS closure (got {eos_hits}/1000)"
        );
    }
}
