//! # Module: `cortex`
//! The Latent Cortex: a recurrent byte model (3 stacked GRU layers with residual connections
//! and pre-LayerNorm) that reads one byte per step together with a compact summary of what the
//! context tables predict, and outputs
//!
//! ```text
//! Logits_t = W_out h_t + b_out + Σ_k g_k(h_t) · log P_k(·)
//! ```
//!
//! where `P_k` are the distributions of the K = 10 context tables (1..48 B, bridge, pal2,
//! palP) and `g_k = softplus(W_g h_t + b_g) ≥ 0` are learned gates. It is trained on the GPU
//! by truncated BPTT (`cortex_gpu`); this module holds the parameter layout, the deterministic
//! initialization, the input features and a CPU forward step used for evaluation and chat.
//!
//! Not an LLM: no attention, no pretrained weights or tokenizer; one raw byte per step.

use crate::memory::{BYTE_VOCAB, ComponentScores, END_OF_SAMPLE, MAX_PROMPT_WORDS, Memory, read_f32_slice, write_f32_slice};
use anyhow::{Result, bail};
use std::io::{Read, Write};

/// Number of table distributions the cortex combines (`log P_k`).
pub const K_TABLES: usize = 10;
/// Index in [`ComponentScores::c`] of each table distribution: 1, 2, 4, 7, 12, 24, 48 B,
/// bridge, pal2, palP.
pub const TABLE_COMPONENTS: [usize; K_TABLES] = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11];
/// Names, for ablations and reports.
pub const TABLE_NAMES: [&str; K_TABLES] = ["1B", "2B", "4B", "7B", "12B", "24B", "48B", "puente", "pal2", "palP"];

/// Flags of each step (bit field shared with the GPU kernels).
pub const FLAG_RESET: i32 = 1;
pub const FLAG_PROMPT: i32 = 2;
pub const FLAG_RESP: i32 = 4;
pub const FLAG_VALID: i32 = 8;
/// Reading an external `[MEMORIA] ...` context block (Kaltsit / RayCull).
pub const FLAG_MEMORY: i32 = 16;

/// Marks the cortex block at the end of a checkpoint:
/// - `CRTX` (V1): first version, question vector into 1 layer only;
/// - `CRT2` (V2): stores `Dims::q`;
/// - `CRT3` (V3): stores `Dims::q` + `arch_flags` (scaled dims, fixed `longest == 0`
///   confidence feature, extended `[MEMORIA]` / lexical features `46..64`).
const CORTEX_MAGIC_V3: &[u8; 4] = b"CRT3";
const CORTEX_MAGIC_V2: &[u8; 4] = b"CRT2";
const CORTEX_MAGIC_V1: &[u8; 4] = b"CRTX";

/// `arch_flags` bit 0: uses the `CRT3` feature layout (no `longest == 0` confidence collision,
/// plus slots `46..64` for `[MEMORIA]` / conversation structure / lexical boundaries / Kaltsit).
pub const CRT3_FLAG_FEAT_V3: u32 = 1 << 0;
/// `arch_flags` bit 1: trained in pure-Cortex mode (`--tablas-mb 0`).
pub const CRT3_FLAG_PURE_CORTEX: u32 = 1 << 1;

/// Metadata parsed from the header of a serialized `CRTX` / `CRT2` / `CRT3` block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CortexHeader {
    pub format_version: u8,
    pub dims: Dims,
    pub arch_flags: u32,
    pub adam_step: u64,
}

/// Sizes of the cortex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    /// Hidden size.
    pub d: usize,
    /// Number of GRU layers.
    pub l: usize,
    /// Byte embedding size.
    pub e: usize,
    /// Table-summary features per step.
    pub f: usize,
    /// Table distributions.
    pub k: usize,
    /// Layers that receive the question vector, each through its own `W_q,l` (1 = only the
    /// output of the first layer, as in the first version; `l` = after every layer).
    pub q: usize,
}

impl Dims {
    /// The design of `docs/DISENO_CORTEX.md`: 3 GRU layers of 512, 128-dim byte embedding,
    /// 64 table features, 10 tables (5.26 M parameters).
    /// `q` = 1: the question vector into the first layer only. In every layer (`--q-capas 3`)
    /// it did not help at 20 MB (DISENO_CORTEX.md, section 9).
    pub const DEFAULT: Dims = Dims { d: 512, l: 3, e: 128, f: 64, k: K_TABLES, q: 1 };
    pub fn g(&self) -> usize {
        3 * self.d
    }
    pub fn x(&self) -> usize {
        self.e + self.f
    }
}

/// Offsets of one GRU layer's tensors in the flat parameter vector.
#[derive(Clone, Copy, Debug)]
pub struct LayerOff {
    pub w_x: usize,
    pub w_h: usize,
    pub b_x: usize,
    pub b_h: usize,
    pub ln_g: usize,
    pub ln_b: usize,
}

/// Where every tensor lives in the flat parameter vector. Matrices with weight decay come
/// first (`decay_len`), then embeddings, biases and LayerNorm parameters (no decay).
#[derive(Clone, Debug)]
pub struct Layout {
    pub dims: Dims,
    pub w_in: usize,
    pub w_q: usize,
    pub w_out: usize,
    pub w_g: usize,
    pub emb: usize,
    pub b_in: usize,
    pub lno_g: usize,
    pub lno_b: usize,
    pub b_out: usize,
    pub b_g: usize,
    pub layers: Vec<LayerOff>,
    pub decay_len: usize,
    pub total: usize,
}

impl Layout {
    pub fn new(dims: Dims) -> Self {
        let Dims { d, l, e, f, k, q } = dims;
        let g = 3 * d;
        let mut off = 0usize;
        let mut take = |n: usize| {
            let o = off;
            off += n;
            o
        };
        let w_in = take(d * (e + f));
        // One question projection per receiving layer, contiguous.
        let w_q = take(q * d * d);
        let mut wx = Vec::new();
        for _ in 0..l {
            wx.push((take(g * d), take(g * d)));
        }
        let w_out = take(BYTE_VOCAB * d);
        let w_g = take(k * d);
        // Everything before the embedding has weight decay.
        let emb = take(BYTE_VOCAB * e);
        let decay_len = emb;
        let b_in = take(d);
        let mut layers = Vec::new();
        for &(w_x, w_h) in &wx {
            layers.push(LayerOff { w_x, w_h, b_x: take(g), b_h: take(g), ln_g: take(d), ln_b: take(d) });
        }
        let lno_g = take(d);
        let lno_b = take(d);
        let b_out = take(BYTE_VOCAB);
        let b_g = take(k);
        Layout { dims, w_in, w_q, w_out, w_g, emb, b_in, lno_g, lno_b, b_out, b_g, layers, decay_len, total: off }
    }
}

/// Starting table gates: the hand-tuned weights of the linear mixer (`DEFAULT_MIX`) for the
/// 10 tables, so the untrained cortex already predicts like the tables.
pub const INITIAL_GATES: [f32; K_TABLES] = [0.10, 0.15, 0.20, 0.20, 0.20, 0.15, 0.15, 0.20, 0.15, 0.15];

/// The cortex parameters (flat, in [`Layout`] order).
#[derive(Clone)]
pub struct Cortex {
    pub layout: Layout,
    pub params: Vec<f32>,
    /// AdamW state (first and second moments) and step count, kept so training can resume.
    pub adam_m: Vec<f32>,
    pub adam_v: Vec<f32>,
    pub adam_step: u64,
    /// `CRT3` architecture / feature flags (`0` when loaded from legacy `CRTX`/`CRT2`).
    pub arch_flags: u32,
}

/// Recurrent state of one stream.
#[derive(Clone)]
pub struct CortexState {
    /// State of each GRU layer (`l x d`).
    pub s: Vec<f32>,
    /// Sum and count of the first layer's states over the current prompt (question vector).
    pub q_sum: Vec<f32>,
    pub q_cnt: f32,
}

impl CortexState {
    pub fn new(dims: Dims) -> Self {
        Self { s: vec![0.0; dims.l * dims.d], q_sum: vec![0.0; dims.d], q_cnt: 0.0 }
    }
}

/// Reusable scratch buffers for CPU forward steps (zero heap allocations per byte).
#[derive(Clone)]
pub struct CortexScratch {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub a: Vec<f32>,
    pub gx: Vec<f32>,
    pub gh: Vec<f32>,
    pub q: Vec<f32>,
    pub yq: Vec<f32>,
    pub h: Vec<f32>,
    pub graw: Vec<f32>,
    pub gates: Vec<f32>,
}

impl CortexScratch {
    pub fn new(dims: Dims) -> Self {
        let g = dims.g();
        Self {
            x: vec![0.0; dims.e + dims.f],
            y: vec![0.0; dims.d],
            a: vec![0.0; dims.d],
            gx: vec![0.0; g],
            gh: vec![0.0; g],
            q: vec![0.0; dims.d],
            yq: vec![0.0; dims.d],
            h: vec![0.0; dims.d],
            graw: vec![0.0; dims.k],
            gates: vec![0.0; dims.k],
        }
    }
}

/// Deterministic uniform numbers in [-1, 1) (SplitMix64; no `rand`).
struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// `ln(exp(y) - 1)`: the softplus input that gives `y`.
fn softplus_inv(y: f32) -> f32 {
    (y.exp() - 1.0).max(1e-12).ln()
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Cortex {
    /// New cortex with deterministic weights from `seed`.
    /// - GRU matrices: uniform ±1/√d (PyTorch's GRU default); update-gate input bias +1 so the
    ///   layers start by keeping their state.
    /// - Input projection uniform ±1/√(e+f); byte embedding uniform ±0.5.
    /// - Question projection, output projection and gate matrix start at zero: the first
    ///   prediction is the tables' (gates = [`INITIAL_GATES`]).
    pub fn new(dims: Dims, seed: u64) -> Self {
        let layout = Layout::new(dims);
        let mut p = vec![0.0f32; layout.total];
        let mut rng = SplitMix(seed ^ 0xC0E7_EC5E_ED00_0001);
        let Dims { d, e, f, .. } = dims;
        let g = 3 * d;
        let mut fill = |p: &mut [f32], off: usize, n: usize, a: f32| {
            for x in &mut p[off..off + n] {
                *x = a * rng.next();
            }
        };
        fill(&mut p, layout.w_in, d * (e + f), 1.0 / ((e + f) as f32).sqrt());
        fill(&mut p, layout.emb, BYTE_VOCAB * e, 0.5);
        for lo in &layout.layers {
            fill(&mut p, lo.w_x, g * d, 1.0 / (d as f32).sqrt());
            fill(&mut p, lo.w_h, g * d, 1.0 / (d as f32).sqrt());
        }
        for lo in &layout.layers {
            for i in 0..d {
                p[lo.b_x + d + i] = 1.0;
                p[lo.ln_g + i] = 1.0;
            }
        }
        for i in 0..d {
            p[layout.lno_g + i] = 1.0;
        }
        for k in 0..dims.k {
            p[layout.b_g + k] = softplus_inv(INITIAL_GATES[k % K_TABLES]);
        }
        let n = layout.total;
        Cortex {
            layout,
            params: p,
            adam_m: vec![0.0; n],
            adam_v: vec![0.0; n],
            adam_step: 0,
            arch_flags: CRT3_FLAG_FEAT_V3,
        }
    }

    pub fn dims(&self) -> Dims {
        self.layout.dims
    }

    /// True when this cortex uses the `CRT3` feature layout (fixed `longest == 0` confidence
    /// plus slots `46..64`). Legacy `CRTX`/`CRT2` brains return `false` for bit-exact parity.
    #[inline]
    pub fn uses_feat_v3(&self) -> bool {
        self.arch_flags & CRT3_FLAG_FEAT_V3 != 0
    }

    /// True when this cortex was initialized/trained in pure-Cortex mode (`--tablas-mb 0`).
    #[inline]
    pub fn is_pure_cortex(&self) -> bool {
        self.arch_flags & CRT3_FLAG_PURE_CORTEX != 0
    }

    /// Prepares a pure-Cortex (`CRT3_FLAG_PURE_CORTEX`) checkpoint for shock-free grafting onto
    /// populated context tables (`logos acoplar`):
    /// 1. Function-preserving constant-folding of all `table_features` columns that were constant
    ///    during pure-Cortex training (`0..41`, `54`, `59`) into `b_in`, then zero-initializing
    ///    those `W_in` columns (and their AdamW moments) so active tables cause zero `y_0` shock.
    /// 2. Setting `W_g = 0`, `b_g = softplus_inv(init_gate)` (e.g. `0.03`) and resetting their
    ///    AdamW moments so `Logits = W_out h + 0.03 * Σ log P_k` starts smoothly without a loss
    ///    spike and opens only table gates that reduce cross-entropy.
    /// 3. Clearing `CRT3_FLAG_PURE_CORTEX`.
    pub fn prepare_for_table_graft(&mut self, init_gate: f32) {
        let lay = &self.layout;
        let Dims { d, e, f, k, .. } = lay.dims;
        let xd = e + f;
        let uniform_top = -(BYTE_VOCAB as f32).ln() / 4.0;
        let feat_v3 = self.uses_feat_v3();

        // Columns of `feat` that held a fixed constant value throughout pure-Cortex training:
        // `(feat_idx, constant_value_during_pure_cortex)`.
        let mut const_cols: Vec<(usize, f32)> = Vec::with_capacity(43);
        for tk in 0..k.min(K_TABLES) {
            let base = 3 * tk;
            if base + 2 < f {
                const_cols.push((base, uniform_top));
                const_cols.push((base + 1, 1.0));
                const_cols.push((base + 2, 0.0));
            }
        }
        if 30 < f {
            const_cols.push((30, 1.0));
        }
        for j in 31..41usize {
            if j < f {
                let c = if !feat_v3 && j == 36 { 1.0 } else { 0.0 };
                const_cols.push((j, c));
            }
        }
        if feat_v3 && f >= 64 {
            const_cols.push((54, 0.0)); // tables_active
            const_cols.push((59, 0.0)); // sparse_hit_ratio
        }

        for row in 0..d {
            let mut bias_delta = 0.0f32;
            let row_off = lay.w_in + row * xd;
            for &(fj, cval) in &const_cols {
                let idx = row_off + e + fj;
                bias_delta += self.params[idx] * cval;
                self.params[idx] = 0.0;
                self.adam_m[idx] = 0.0;
                self.adam_v[idx] = 0.0;
            }
            self.params[lay.b_in + row] += bias_delta;
        }

        // Small residual gate init so tables add a gentle signal without shocking `W_out h`.
        let g_bias = softplus_inv(init_gate.max(1e-4));
        for idx in lay.w_g..lay.w_g + k * d {
            self.params[idx] = 0.0;
            self.adam_m[idx] = 0.0;
            self.adam_v[idx] = 0.0;
        }
        for idx in lay.b_g..lay.b_g + k {
            self.params[idx] = g_bias;
            self.adam_m[idx] = 0.0;
            self.adam_v[idx] = 0.0;
        }
        self.arch_flags &= !CRT3_FLAG_PURE_CORTEX;
    }

    /// One forward step on the CPU (evaluation, chat). `in_byte` is the byte read before this
    /// step, `feat` the table features, `logp` the table distributions (`k x 256`), `flags` the
    /// step flags. Updates `state` and returns the 256 logits.
    pub fn step(&self, state: &mut CortexState, in_byte: u8, feat: &[f32], logp: &[f32], flags: i32) -> [f32; BYTE_VOCAB] {
        self.step_full(state, in_byte, feat, logp, flags).0
    }

    /// Zero-allocation CPU forward step using reusable `scratch` buffers.
    pub fn step_with_scratch(
        &self,
        state: &mut CortexState,
        in_byte: u8,
        feat: &[f32],
        logp: &[f32],
        flags: i32,
        scratch: &mut CortexScratch,
    ) -> [f32; BYTE_VOCAB] {
        self.step_diag_with_scratch(state, in_byte, feat, logp, flags, scratch).0
    }

    /// Like [`Self::step`], also returning the cortex's own head (`W_out h + b_out`, without
    /// the tables).
    pub fn step_full(&self, state: &mut CortexState, in_byte: u8, feat: &[f32], logp: &[f32], flags: i32) -> ([f32; BYTE_VOCAB], [f32; BYTE_VOCAB]) {
        let mut scratch = CortexScratch::new(self.layout.dims);
        self.step_diag_with_scratch(state, in_byte, feat, logp, flags, &mut scratch)
    }

    /// Zero-allocation [`Self::step_full`] using reusable `scratch` buffers.
    pub fn step_full_with_scratch(
        &self,
        state: &mut CortexState,
        in_byte: u8,
        feat: &[f32],
        logp: &[f32],
        flags: i32,
        scratch: &mut CortexScratch,
    ) -> ([f32; BYTE_VOCAB], [f32; BYTE_VOCAB]) {
        self.step_diag_with_scratch(state, in_byte, feat, logp, flags, scratch)
    }

    /// Like [`Self::step_full`], also returning the table gates `g_k` (diagnostics).
    pub fn step_diag(&self, state: &mut CortexState, in_byte: u8, feat: &[f32], logp: &[f32], flags: i32) -> ([f32; BYTE_VOCAB], [f32; BYTE_VOCAB], Vec<f32>) {
        let mut scratch = CortexScratch::new(self.layout.dims);
        let (logits, own) = self.step_diag_with_scratch(state, in_byte, feat, logp, flags, &mut scratch);
        (logits, own, scratch.gates)
    }

    /// Zero-allocation CPU forward step: writes the table gates `g_k` into `scratch.gates` and
    /// returns `(logits, own_head)` without heap allocations.
    pub fn step_diag_with_scratch(
        &self,
        state: &mut CortexState,
        in_byte: u8,
        feat: &[f32],
        logp: &[f32],
        flags: i32,
        sc: &mut CortexScratch,
    ) -> ([f32; BYTE_VOCAB], [f32; BYTE_VOCAB]) {
        let lay = &self.layout;
        let Dims { d, e, f, k, .. } = lay.dims;
        let g = 3 * d;
        let p = &self.params;
        let reset = flags & FLAG_RESET != 0;
        if reset {
            state.s.iter_mut().for_each(|x| *x = 0.0);
            state.q_sum.iter_mut().for_each(|x| *x = 0.0);
            state.q_cnt = 0.0;
        }
        // Input.
        sc.x[..e].copy_from_slice(&p[lay.emb + in_byte as usize * e..lay.emb + (in_byte as usize + 1) * e]);
        sc.x[e..e + f].copy_from_slice(&feat[..f]);
        gemv(&p[lay.w_in..lay.w_in + d * (e + f)], &sc.x[..e + f], &mut sc.y[..d]);
        for i in 0..d {
            sc.y[i] += p[lay.b_in + i];
        }
        for (li, lo) in lay.layers.iter().enumerate() {
            layer_norm(&sc.y[..d], &p[lo.ln_g..lo.ln_g + d], &p[lo.ln_b..lo.ln_b + d], &mut sc.a[..d]);
            gemv(&p[lo.w_x..lo.w_x + g * d], &sc.a[..d], &mut sc.gx[..g]);
            let s = &mut state.s[li * d..(li + 1) * d];
            gemv(&p[lo.w_h..lo.w_h + g * d], s, &mut sc.gh[..g]);
            for i in 0..d {
                let r = sigmoid(sc.gx[i] + p[lo.b_x + i] + sc.gh[i] + p[lo.b_h + i]);
                let z = sigmoid(sc.gx[d + i] + p[lo.b_x + d + i] + sc.gh[d + i] + p[lo.b_h + d + i]);
                let n = (sc.gx[2 * d + i] + p[lo.b_x + 2 * d + i] + r * (sc.gh[2 * d + i] + p[lo.b_h + 2 * d + i])).tanh();
                s[i] = (1.0 - z) * n + z * s[i];
                sc.y[i] += s[i];
            }
            if li == 0 && flags & FLAG_PROMPT != 0 {
                for i in 0..d {
                    state.q_sum[i] += s[i];
                }
                state.q_cnt += 1.0;
            }
            if li < lay.dims.q && flags & FLAG_RESP != 0 && state.q_cnt > 0.0 {
                for i in 0..d {
                    sc.q[i] = state.q_sum[i] / state.q_cnt;
                }
                let wq = lay.w_q + li * d * d;
                gemv(&p[wq..wq + d * d], &sc.q[..d], &mut sc.yq[..d]);
                for i in 0..d {
                    sc.y[i] += sc.yq[i];
                }
            }
        }
        layer_norm(&sc.y[..d], &p[lay.lno_g..lay.lno_g + d], &p[lay.lno_b..lay.lno_b + d], &mut sc.h[..d]);
        let mut logits = [0.0f32; BYTE_VOCAB];
        gemv(&p[lay.w_out..lay.w_out + BYTE_VOCAB * d], &sc.h[..d], &mut logits);
        gemv(&p[lay.w_g..lay.w_g + k * d], &sc.h[..d], &mut sc.graw[..k]);
        for b in 0..BYTE_VOCAB {
            logits[b] += p[lay.b_out + b];
        }
        let own = logits;
        for kk in 0..k {
            let gk = softplus(sc.graw[kk] + p[lay.b_g + kk]);
            sc.gates[kk] = gk;
            let row = &logp[kk * BYTE_VOCAB..(kk + 1) * BYTE_VOCAB];
            for b in 0..BYTE_VOCAB {
                logits[b] += gk * row[b];
            }
        }
        (logits, own)
    }

    /// Writes the cortex block in `CRT3` format (dims, `arch_flags`, `adam_step`, parameters,
    /// AdamW state). Legacy `CRT2` brains re-saved here preserve `arch_flags == 0`.
    pub fn write_to(&self, w: &mut dyn Write) -> Result<()> {
        w.write_all(CORTEX_MAGIC_V3)?;
        let dm = self.dims();
        for v in [dm.d, dm.l, dm.e, dm.f, dm.k, dm.q] {
            w.write_all(&(v as u32).to_le_bytes())?;
        }
        w.write_all(&self.arch_flags.to_le_bytes())?;
        w.write_all(&self.adam_step.to_le_bytes())?;
        write_f32_slice(w, &self.params)?;
        write_f32_slice(w, &self.adam_m)?;
        write_f32_slice(w, &self.adam_v)?;
        Ok(())
    }

    /// Reads only the header of a `CRTX` / `CRT2` / `CRT3` block (`Ok(None)` ONLY on clean
    /// 0-byte EOF; `Err` on truncated or unknown magic).
    pub fn read_header_from(r: &mut dyn Read) -> Result<Option<CortexHeader>> {
        let mut magic = [0u8; 4];
        loop {
            match r.read(&mut magic[..1]) {
                Ok(0) => return Ok(None),
                Ok(_) => break,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        r.read_exact(&mut magic[1..])
            .map_err(|e| anyhow::anyhow!("bloque del Córtex truncado al leer la cabecera: {}", e))?;
        let (version, fields, has_flags) = match &magic {
            m if m == CORTEX_MAGIC_V3 => (3u8, 6usize, true),
            m if m == CORTEX_MAGIC_V2 => (2u8, 6usize, false),
            m if m == CORTEX_MAGIC_V1 => (1u8, 5usize, false),
            _ => bail!("bloque desconocido al final del cerebro: {:?}", String::from_utf8_lossy(&magic)),
        };
        let mut v = [1usize; 6];
        let mut b4 = [0u8; 4];
        for x in v.iter_mut().take(fields) {
            r.read_exact(&mut b4)?;
            *x = u32::from_le_bytes(b4) as usize;
        }
        let arch_flags = if has_flags {
            r.read_exact(&mut b4)?;
            u32::from_le_bytes(b4)
        } else {
            0
        };
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let adam_step = u64::from_le_bytes(b8);
        let dims = Dims { d: v[0], l: v[1], e: v[2], f: v[3], k: v[4], q: v[5] };
        anyhow::ensure!(
            dims.d > 0 && dims.l > 0 && dims.e > 0 && dims.f >= 46 && dims.k > 0 && dims.q <= dims.l,
            "dimensiones del Córtex inválidas en el checkpoint: {:?}",
            dims
        );
        Ok(Some(CortexHeader { format_version: version, dims, arch_flags, adam_step }))
    }

    /// Reads a `CRTX`, `CRT2`, or `CRT3` cortex block; returns `Ok(None)` ONLY on a clean
    /// 0-byte EOF (checkpoint without a cortex block), and `Err` on truncated or corrupt blocks.
    pub fn read_from(r: &mut dyn Read) -> Result<Option<Self>> {
        let Some(hdr) = Self::read_header_from(r)? else {
            return Ok(None);
        };
        let mut c = Cortex::new(hdr.dims, 0);
        c.arch_flags = hdr.arch_flags;
        c.adam_step = hdr.adam_step;
        read_f32_slice(r, &mut c.params)?;
        read_f32_slice(r, &mut c.adam_m)?;
        read_f32_slice(r, &mut c.adam_v)?;
        Ok(Some(c))
    }
}

/// `out = W x` for a row-major `out.len() x x.len()` matrix.
pub fn gemv(w: &[f32], x: &[f32], out: &mut [f32]) {
    let n = x.len();
    for (i, o) in out.iter_mut().enumerate() {
        *o = crate::memory::dot_f32(&w[i * n..(i + 1) * n], x);
    }
}

/// LayerNorm (eps 1e-5) of `x` into `out`.
pub fn layer_norm(x: &[f32], g: &[f32], b: &[f32], out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let rstd = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * rstd * g[i] + b[i];
    }
}

/// Step flags from the stream state before reading the target byte (using `prev` as the
/// incoming byte to the cortex).
pub fn step_flags_for(m: &Memory, prev: u8) -> i32 {
    let mut f = FLAG_VALID;
    if prev == END_OF_SAMPLE {
        f |= FLAG_RESET;
    }
    if m.in_prompt_content() {
        f |= FLAG_PROMPT;
    }
    if m.in_response_segment {
        f |= FLAG_RESP;
    }
    if m.in_memory_segment {
        f |= FLAG_MEMORY;
    }
    f
}

/// Step flags from the stream state before reading the target byte.
pub fn step_flags(m: &Memory) -> i32 {
    step_flags_for(m, m.prev_byte)
}

/// Converts an `f32` to IEEE-754 binary16 (`u16`), round-to-nearest-even (deterministic pure
/// bit manipulation; halves PCIe H2D traffic for `logp` transfers).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        if unbiased < -25 {
            return sign;
        }
        if unbiased == -25 {
            return if mant > 0 { sign | 1 } else { sign };
        }
        let m = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13; // 14..=23
        let half = 1u32 << (shift - 1);
        let lsb = (m >> shift) & 1;
        let rounded = (m + (half - 1) + lsb) >> shift;
        return sign | (rounded as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let rounded = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if rounded >= 0x0080_0000 {
        let next_exp = (unbiased + 16) as u32;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp << 10) as u16);
    }
    sign | ((h_exp | (rounded >> 13)) as u16)
}

/// Converts an IEEE-754 binary16 (`u16`) back to `f32` (exact match with PTX `cvt.f32.f16`).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant == 0 { 0 } else { 0x0040_0000 | (mant << 13) };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Removes the 24 and 48-byte contexts from `scores` (table dropout while training): their
/// distributions become uniform and they count as not found, so the cortex cannot lean on
/// them every time and has to carry that information in its own state.
pub fn drop_long_contexts(scores: &mut ComponentScores, in_response: bool) {
    let uniform = -(BYTE_VOCAB as f32).ln();
    scores.c[5] = [uniform; BYTE_VOCAB];
    scores.c[6] = [uniform; BYTE_VOCAB];
    scores.conf[3] = 0;
    scores.conf[4] = 0;
    scores.hits[3] = false;
    scores.hits[4] = false;
    let longest = scores.conf[..5].iter().rposition(|&c| c > 0).map_or(0, |i| i + 1);
    scores.order_set = 2 * longest + in_response as usize;
    let longest_conf = if longest == 0 { 0 } else { scores.conf[longest - 1] as usize - 1 };
    scores.conf_set = scores.order_set * 5 + longest_conf;
}

/// Writes the `k x 256` table distributions of `scores` into `logp` (`f32`).
pub fn table_logp(scores: &ComponentScores, logp: &mut [f32]) {
    for (k, &c) in TABLE_COMPONENTS.iter().enumerate() {
        logp[k * BYTE_VOCAB..(k + 1) * BYTE_VOCAB].copy_from_slice(&scores.c[c]);
    }
}

/// Writes the `k x 256` table distributions of `scores` into `logp` packed as IEEE-754 `f16`
/// (`u16`), halving host RAM and PCIe H2D transfer volume during GPU training.
pub fn table_logp_f16(scores: &ComponentScores, logp: &mut [u16]) {
    for (k, &c) in TABLE_COMPONENTS.iter().enumerate() {
        let dst = &mut logp[k * BYTE_VOCAB..(k + 1) * BYTE_VOCAB];
        let src = &scores.c[c];
        for (o, &v) in dst.iter_mut().zip(src.iter()) {
            *o = f32_to_f16(v);
        }
    }
}

/// The table summary given to the cortex at each step (`feat.len()` values, zero-padded):
/// - `0..30`  per table (10 x 3): top log-probability (/4), entropy (/ln 256), confidence;
/// - `30..36` longest sparse context found (one-hot of 6: none, 4, 7, 12, 24, 48 B);
/// - `36..41` confidence of the longest sparse context (one-hot of 5; in `feat_v3`, all zero
///            when `longest == 0` to eliminate the `conf_set % 5 == 0` collision);
/// - `41..43` `in_prompt_segment`, `in_response_segment`;
/// - `43..46` code delimiter depth of `{`, `(`, `[` (each `min(depth, 4) / 4`);
/// - `46..64` (`CRT3` when `feat_v3 == true` and `feat.len() >= 64`):
///   - `46`: `in_memory_segment` (`[MEMORIA] ...`),
///   - `47`: `has_memory_context` (external memory block active on this turn),
///   - `48`: normalized external memory block length (`ln(1 + memory_bytes) / 8`),
///   - `49`: `in_prompt_content()` (excludes protocol markers),
///   - `50`: normalized prompt length (`ln(1 + prompt_bytes) / 8`),
///   - `51`: normalized answer offset (`ln(1 + answer_offset) / 8.5`),
///   - `52`: normalized prompt keyword density (`prompt_words / MAX_PROMPT_WORDS`),
///   - `53`: bridge keyword coverage inside answers (`known_prompt_words / prompt_words`),
///   - `54`: `tables_active` (`1.0` with active tables, `0.0` in pure-Cortex mode),
///   - `55..59`: `prev` byte class (word char, whitespace, sentence `.`/`!`/`?`, newline),
///   - `59`: sparse byte-table hit fraction (`4B..48B` hits / 5),
///   - `60..64`: reserved `external_memory_meta[0..4]` for Kaltsit / RayCull signals.
pub fn table_features_for(scores: &ComponentScores, m: &Memory, prev: u8, feat: &mut [f32], feat_v3: bool) {
    feat.iter_mut().for_each(|x| *x = 0.0);
    let ln256 = (BYTE_VOCAB as f32).ln();
    let mut i = 0usize;
    for (k, &c) in TABLE_COMPONENTS.iter().enumerate() {
        let lp = &scores.c[c];
        let top = lp.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
        let h: f32 = lp.iter().map(|&v| if v > -60.0 { -v.exp() * v } else { 0.0 }).sum();
        let conf = match k {
            0 | 1 => (top > -ln256 + 1e-3) as u8 as f32,
            2..=6 => scores.conf[k - 2] as f32 / 5.0,
            7 => scores.conf[5] as f32,
            8 => scores.conf[6] as f32 / 5.0,
            _ => scores.conf[7] as f32 / 5.0,
        };
        feat[i] = top / 4.0;
        feat[i + 1] = h / ln256;
        feat[i + 2] = conf;
        i += 3;
    }
    let longest = scores.order_set / 2;
    feat[i + longest] = 1.0;
    i += 6;
    if !feat_v3 || longest > 0 {
        feat[i + scores.conf_set % 5] = 1.0;
    }
    i += 5;
    feat[i] = m.in_prompt_segment as u8 as f32;
    feat[i + 1] = m.in_response_segment as u8 as f32;
    i += 2;
    feat[i] = m.brace_depth.min(4) as f32 / 4.0;
    feat[i + 1] = m.paren_depth.min(4) as f32 / 4.0;
    feat[i + 2] = m.bracket_depth.min(4) as f32 / 4.0;
    i += 3;
    debug_assert!(i == 46 && i <= feat.len());

    if feat_v3 && feat.len() >= 64 {
        feat[46] = m.in_memory_segment as u8 as f32;
        feat[47] = m.has_memory_context as u8 as f32;
        feat[48] = if m.has_memory_context {
            ((m.memory_bytes as f32).ln_1p() / 8.0).min(1.0)
        } else {
            0.0
        };
        feat[49] = m.in_prompt_content() as u8 as f32;
        feat[50] = if m.in_prompt_segment || m.in_response_segment {
            ((m.prompt_bytes as f32).ln_1p() / 8.0).min(1.0)
        } else {
            0.0
        };
        feat[51] = if m.in_response_segment {
            ((m.answer_offset as f32).ln_1p() / 8.5).min(1.0)
        } else {
            0.0
        };
        feat[52] = (m.prompt_words.len() as f32 / MAX_PROMPT_WORDS as f32).min(1.0);
        feat[53] = if m.in_response_segment && !m.prompt_words.is_empty() {
            (m.prompt_word_weights_cache.len() as f32 / m.prompt_words.len() as f32).min(1.0)
        } else {
            0.0
        };
        feat[54] = m.tables_active as u8 as f32;
        feat[55] = (prev.is_ascii_alphanumeric() || prev >= 0x80) as u8 as f32;
        feat[56] = matches!(prev, b' ' | b'\n' | b'\r' | b'\t') as u8 as f32;
        feat[57] = matches!(prev, b'.' | b'!' | b'?') as u8 as f32;
        feat[58] = (prev == b'\n') as u8 as f32;
        feat[59] = scores.hits[..5].iter().filter(|&&h| h).count() as f32 / 5.0;
        feat[60..64].copy_from_slice(&m.external_memory_meta);
    }
}

/// Default `CRT3` table feature summary for `m.prev_byte`.
pub fn table_features(scores: &ComponentScores, m: &Memory, feat: &mut [f32]) {
    table_features_for(scores, m, m.prev_byte, feat, true);
}

/// Features, `f32` distributions and flags of the next step of a stream (`scores` already
/// computed on `m.history`), using the feature layout matching `feat_v3`.
pub fn step_inputs_for(scores: &ComponentScores, m: &Memory, feat: &mut [f32], logp: &mut [f32], feat_v3: bool) -> (u8, i32) {
    table_features_for(scores, m, m.prev_byte, feat, feat_v3);
    table_logp(scores, logp);
    (m.prev_byte, step_flags(m))
}

/// Features, `f16`-packed distributions and flags of the next step of a stream (GPU training).
pub fn step_inputs_f16(scores: &ComponentScores, m: &Memory, feat: &mut [f32], logp: &mut [u16], feat_v3: bool) -> (u8, i32) {
    table_features_for(scores, m, m.prev_byte, feat, feat_v3);
    table_logp_f16(scores, logp);
    (m.prev_byte, step_flags(m))
}

/// Features, `f32` distributions and flags (using the `CRT3` feature layout).
pub fn step_inputs(scores: &ComponentScores, m: &Memory, feat: &mut [f32], logp: &mut [f32]) -> (u8, i32) {
    step_inputs_for(scores, m, feat, logp, true)
}

/// Deterministic per-step coin (table dropout): true with probability `p`.
pub fn coin(seed: u64, stream: u64, step: u64, p: f32) -> bool {
    let mut r = SplitMix(seed ^ stream.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (r.next() * 0.5 + 0.5) < p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_counts_match_the_design() {
        let l = Layout::new(Dims::DEFAULT);
        assert_eq!(l.total, 5_262_090);
        assert_eq!(Layout::new(Dims { q: 3, ..Dims::DEFAULT }).total, 5_262_090 + 2 * 512 * 512);
        assert_eq!(l.decay_len, l.emb);
    }

    #[test]
    fn untrained_cortex_predicts_like_the_tables() {
        let dims = Dims { d: 16, l: 2, e: 8, f: 64, k: K_TABLES, q: 2 };
        let c = Cortex::new(dims, 7);
        let mut st = CortexState::new(dims);
        let mut logp = vec![-(BYTE_VOCAB as f32).ln(); K_TABLES * BYTE_VOCAB];
        // Table 3 (7 B) is sure about 'x'.
        for b in 0..BYTE_VOCAB {
            logp[3 * BYTE_VOCAB + b] = if b == b'x' as usize { -0.01 } else { -9.0 };
        }
        let feat = vec![0.1f32; 64];
        let out = c.step(&mut st, b'a', &feat, &logp, FLAG_VALID | FLAG_RESET);
        let best = (0..BYTE_VOCAB).max_by(|&a, &b| out[a].total_cmp(&out[b])).unwrap();
        assert_eq!(best, b'x' as usize);
    }

    #[test]
    fn checkpoint_block_round_trips() -> Result<()> {
        let dims = Dims { d: 8, l: 2, e: 4, f: 64, k: K_TABLES, q: 2 };
        let mut c = Cortex::new(dims, 3);
        c.adam_step = 42;
        c.adam_m[5] = 0.25;
        let mut buf = Vec::new();
        c.write_to(&mut buf)?;
        let r = Cortex::read_from(&mut buf.as_slice())?.expect("block");
        assert_eq!(r.dims(), dims);
        assert_eq!(r.params, c.params);
        assert_eq!(r.adam_m[5], 0.25);
        assert_eq!(r.adam_step, 42);

        // Clean 0-byte EOF -> Ok(None); truncated header or body -> Err.
        assert!(Cortex::read_from(&mut [].as_slice())?.is_none());
        assert!(Cortex::read_from(&mut b"CR".as_slice()).is_err());
        assert!(Cortex::read_from(&mut &buf[..buf.len() - 4]).is_err());
        Ok(())
    }

    #[test]
    fn crt3_round_trip_and_crt2_crtx_backward_compat() -> Result<()> {
        let dims = Dims { d: 24, l: 4, e: 8, f: 64, k: K_TABLES, q: 1 };
        let mut c3 = Cortex::new(dims, 13);
        c3.adam_step = 777;
        c3.arch_flags = CRT3_FLAG_FEAT_V3 | CRT3_FLAG_PURE_CORTEX;
        c3.adam_v[11] = 0.125;

        let mut buf3 = Vec::new();
        c3.write_to(&mut buf3)?;
        assert_eq!(&buf3[..4], b"CRT3");
        let hdr3 = Cortex::read_header_from(&mut buf3.as_slice())?.expect("hdr3");
        assert_eq!(hdr3.format_version, 3);
        assert_eq!(hdr3.dims, dims);
        assert_eq!(hdr3.arch_flags, c3.arch_flags);
        assert_eq!(hdr3.adam_step, 777);
        let r3 = Cortex::read_from(&mut buf3.as_slice())?.expect("crt3");
        assert!(r3.uses_feat_v3());
        assert!(r3.is_pure_cortex());
        assert_eq!(r3.params, c3.params);
        assert_eq!(r3.adam_v[11], 0.125);

        // Legacy CRT2 binary block must still load cleanly with arch_flags == 0 (`!uses_feat_v3`).
        let mut buf2 = Vec::new();
        buf2.extend_from_slice(b"CRT2");
        for v in [dims.d, dims.l, dims.e, dims.f, dims.k, dims.q] {
            buf2.extend_from_slice(&(v as u32).to_le_bytes());
        }
        buf2.extend_from_slice(&99u64.to_le_bytes());
        write_f32_slice(&mut buf2, &c3.params)?;
        write_f32_slice(&mut buf2, &c3.adam_m)?;
        write_f32_slice(&mut buf2, &c3.adam_v)?;
        let r2 = Cortex::read_from(&mut buf2.as_slice())?.expect("crt2");
        assert_eq!(r2.dims(), dims);
        assert_eq!(r2.adam_step, 99);
        assert_eq!(r2.arch_flags, 0);
        assert!(!r2.uses_feat_v3());
        assert_eq!(r2.params, c3.params);

        // Legacy CRTX (V1, 5 dim fields, implicit q=1) must also load cleanly.
        let mut buf1 = Vec::new();
        buf1.extend_from_slice(b"CRTX");
        for v in [dims.d, dims.l, dims.e, dims.f, dims.k] {
            buf1.extend_from_slice(&(v as u32).to_le_bytes());
        }
        buf1.extend_from_slice(&12u64.to_le_bytes());
        write_f32_slice(&mut buf1, &c3.params)?;
        write_f32_slice(&mut buf1, &c3.adam_m)?;
        write_f32_slice(&mut buf1, &c3.adam_v)?;
        let r1 = Cortex::read_from(&mut buf1.as_slice())?.expect("crtx");
        assert_eq!(r1.dims().q, 1);
        assert_eq!(r1.adam_step, 12);
        assert!(!r1.uses_feat_v3());
        Ok(())
    }

    #[test]
    fn f16_round_trip_logp_precision_and_edge_cases() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        // Smallest positive subnormal 2^-24.
        let sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16(sub), 0x0001);
        assert_eq!(f16_to_f32(0x0001), sub);

        // Log-probability range [-28.0, 0.0]: tight bounded quantization error.
        let mut max_err_typical = 0.0f32;
        for step in 0..=2800 {
            let x = -(step as f32) * 0.01;
            let y = f16_to_f32(f32_to_f16(x));
            let err = (x - y).abs();
            assert!(err <= 0.016, "f16 error too large at {x}: got {y} (err={err})");
            if x >= -6.0 {
                max_err_typical = max_err_typical.max(err);
            }
        }
        assert!(max_err_typical <= 0.0025, "typical logp f16 error too large: {max_err_typical}");
    }

    #[test]
    fn table_features_v3_longest_zero_fix_and_memory_slots() {
        let mut mem = Memory::with_table_divisor(4096);
        mem.reset_stream_state();
        mem.read_byte(END_OF_SAMPLE);
        let scores = mem.component_scores(&mem.history);
        assert_eq!(scores.order_set / 2, 0, "fresh tables must have longest == 0");

        let mut feat_v3 = [0.0f32; 64];
        let mut feat_v2 = [0.0f32; 64];
        table_features_for(&scores, &mem, mem.prev_byte, &mut feat_v3, true);
        table_features_for(&scores, &mem, mem.prev_byte, &mut feat_v2, false);

        // V3 eliminates the longest==0 collision on feat[36..41].
        assert_eq!(feat_v3[30], 1.0);
        assert!(feat_v3[36..41].iter().all(|&v| v == 0.0), "CRT3 must keep feat[36..41] zero when longest==0");
        // V2 keeps exact legacy compatibility for existing CRT2 checkpoints.
        assert_eq!(feat_v2[36], 1.0);
        assert!(feat_v2[46..64].iter().all(|&v| v == 0.0));

        // External [MEMORIA] ... [PREGUNTA] ... [RESPUESTA] feature slots 46..64.
        for &b in b"[MEMORIA] hecho kaltsit " {
            mem.read_byte(b);
        }
        mem.external_memory_meta = [0.9, 0.5, 0.25, 0.75];
        let sc_m = mem.component_scores(&mem.history);
        table_features_for(&sc_m, &mem, mem.prev_byte, &mut feat_v3, true);
        assert_eq!(feat_v3[46], 1.0, "in_memory_segment");
        assert_eq!(feat_v3[47], 1.0, "has_memory_context");
        assert!(feat_v3[48] > 0.0, "normalized memory_bytes");
        assert_eq!(feat_v3[60..64], [0.9, 0.5, 0.25, 0.75]);
        assert_ne!(step_flags(&mem) & FLAG_MEMORY, 0);
        assert_eq!(step_flags(&mem) & FLAG_PROMPT, 0);

        for &b in b"[PREGUNTA] que es rust? [RESPUESTA] un lenguaje." {
            mem.read_byte(b);
        }
        let sc_r = mem.component_scores(&mem.history);
        table_features_for(&sc_r, &mem, mem.prev_byte, &mut feat_v3, true);
        assert_eq!(feat_v3[46], 0.0, "exited memory segment");
        assert_eq!(feat_v3[47], 1.0, "has_memory_context persists through answer");
        assert_eq!(feat_v3[42], 1.0, "in_response_segment");
        assert!(feat_v3[50] > 0.0, "prompt_bytes recorded");
        assert!(feat_v3[51] > 0.0, "answer_offset recorded");
        assert_eq!(feat_v3[57], 1.0, "trailing '.' sets sentence-punctuation cue");
    }

    #[test]
    fn pure_cortex_table_graft_is_function_preserving_and_shock_free() {
        let dims = Dims { d: 32, l: 2, e: 16, f: 64, k: K_TABLES, q: 1 };
        let mut c = Cortex::new(dims, 41);
        c.arch_flags |= CRT3_FLAG_PURE_CORTEX;
        let lay = c.layout.clone();
        let mut rng = SplitMix(0x5555_AAAA_1234_5678);
        for idx in lay.w_out..lay.w_out + BYTE_VOCAB * dims.d {
            c.params[idx] = 0.3 * rng.next();
        }
        c.adam_m[lay.w_g] = 1.5;
        c.adam_v[lay.b_g] = 2.5;

        let mut pure_mem = Memory::with_table_budget_mib(0);
        for &b in b"P: hola gato R: mi" {
            pure_mem.read_byte(b);
        }
        let sc_pure = pure_mem.component_scores(&pure_mem.history);
        let mut feat_pure = vec![0.0f32; dims.f];
        let mut logp_pure = vec![0.0f32; dims.k * BYTE_VOCAB];
        let (prev, flags) = step_inputs_for(&sc_pure, &pure_mem, &mut feat_pure, &mut logp_pure, true);

        let mut st_before = CortexState::new(dims);
        let (_, own_before, _) = c.step_diag(&mut st_before, prev, &feat_pure, &logp_pure, flags);

        // Graft with zero-init residual (`init_gate = 0.03`).
        c.prepare_for_table_graft(0.03);
        assert!(!c.is_pure_cortex());
        assert_eq!(c.adam_m[lay.w_g], 0.0);
        assert_eq!(c.adam_v[lay.b_g], 0.0);

        // 1. On pure inputs, `W_out h` must be mathematically preserved (constant-folded into b_in).
        let mut st_after_pure = CortexState::new(dims);
        let (_, own_after_pure, gates_pure) = c.step_diag(&mut st_after_pure, prev, &feat_pure, &logp_pure, flags);
        for b in 0..BYTE_VOCAB {
            assert!(
                (own_before[b] - own_after_pure[b]).abs() < 1e-4,
                "constant-folding drift at byte {b}: {} vs {}",
                own_before[b],
                own_after_pure[b]
            );
        }
        for &g in &gates_pure {
            assert!((g - 0.03).abs() < 1e-5, "expected init gate 0.03, got {g}");
        }

        // 2. When populated tables suddenly turn on, `W_out h` must STILL match `own_before`
        //    exactly (zero y_0 shock!) and combined logits stay tightly bounded.
        let mut tab_mem = Memory::with_table_divisor(4096);
        for _ in 0..8 {
            for &b in b"P: hola gato R: miau\x03" {
                let h = tab_mem.history;
                tab_mem.read_byte(b);
                tab_mem.apply_table_plasticity(&h, b);
            }
        }
        for &b in b"P: hola gato R: mi" {
            tab_mem.read_byte(b);
        }
        let sc_tab = tab_mem.component_scores(&tab_mem.history);
        let mut feat_tab = vec![0.0f32; dims.f];
        let mut logp_tab = vec![0.0f32; dims.k * BYTE_VOCAB];
        let (prev_t, flags_t) = step_inputs_for(&sc_tab, &tab_mem, &mut feat_tab, &mut logp_tab, true);
        let mut st_after_tab = CortexState::new(dims);
        let (logits_tab, own_after_tab, _) = c.step_diag(&mut st_after_tab, prev_t, &feat_tab, &logp_tab, flags_t);
        for b in 0..BYTE_VOCAB {
            assert!(
                (own_before[b] - own_after_tab[b]).abs() < 1e-4,
                "table feature shock on W_out h at byte {b}: {} vs {}",
                own_before[b],
                own_after_tab[b]
            );
        }
        assert!(logits_tab.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn scratch_forward_is_bit_for_bit_identical_to_step_diag() {
        let dims = Dims { d: 32, l: 3, e: 16, f: 64, k: K_TABLES, q: 2 };
        let mut c = Cortex::new(dims, 17);
        // Populate w_q, w_out, w_g with deterministic non-zero weights so every path is exercised.
        let mut rng = SplitMix(0x1234_5678_9ABC_DEF0);
        let lay = c.layout.clone();
        for range in [
            lay.w_q..lay.w_q + dims.q * dims.d * dims.d,
            lay.w_out..lay.w_out + BYTE_VOCAB * dims.d,
            lay.w_g..lay.w_g + dims.k * dims.d,
        ] {
            for idx in range {
                c.params[idx] = 0.25 * rng.next();
            }
        }
        let mut st_ref = CortexState::new(dims);
        let mut st_sc = CortexState::new(dims);
        let mut scratch = CortexScratch::new(dims);
        let mut feat = vec![0.0f32; dims.f];
        let mut logp = vec![0.0f32; dims.k * BYTE_VOCAB];

        for step in 0..20usize {
            let in_byte = ((step * 37 + 11) % 256) as u8;
            for x in &mut feat {
                *x = 0.5 * rng.next();
            }
            for x in &mut logp {
                *x = -((rng.next() * 0.5 + 0.5) * 6.0);
            }
            let flags = match step {
                0 | 12 => FLAG_VALID | FLAG_RESET | FLAG_PROMPT,
                1..=5 | 13..=15 => FLAG_VALID | FLAG_PROMPT,
                _ => FLAG_VALID | FLAG_RESP,
            };
            let (ref_logits, ref_own, ref_gates) = c.step_diag(&mut st_ref, in_byte, &feat, &logp, flags);
            let (sc_logits, sc_own) = c.step_diag_with_scratch(&mut st_sc, in_byte, &feat, &logp, flags, &mut scratch);

            for b in 0..BYTE_VOCAB {
                assert_eq!(ref_logits[b].to_bits(), sc_logits[b].to_bits(), "step {step} logits[{b}] mismatch");
                assert_eq!(ref_own[b].to_bits(), sc_own[b].to_bits(), "step {step} own[{b}] mismatch");
            }
            assert_eq!(ref_gates.len(), scratch.gates.len());
            for kk in 0..dims.k {
                assert_eq!(ref_gates[kk].to_bits(), scratch.gates[kk].to_bits(), "step {step} gate[{kk}] mismatch");
            }
            for i in 0..st_ref.s.len() {
                assert_eq!(st_ref.s[i].to_bits(), st_sc.s[i].to_bits(), "step {step} s[{i}] mismatch");
            }
            for i in 0..st_ref.q_sum.len() {
                assert_eq!(st_ref.q_sum[i].to_bits(), st_sc.q_sum[i].to_bits(), "step {step} q_sum[{i}] mismatch");
            }
            assert_eq!(st_ref.q_cnt.to_bits(), st_sc.q_cnt.to_bits(), "step {step} q_cnt mismatch");
        }
    }
}
