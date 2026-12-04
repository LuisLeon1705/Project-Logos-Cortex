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

use crate::memory::{BYTE_VOCAB, ComponentScores, END_OF_SAMPLE, Memory, read_f32_slice, write_f32_slice};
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

/// Marks the cortex block at the end of a checkpoint.
/// Marks the cortex block at the end of a checkpoint (`CRTX`: first version, question
/// vector into one layer only; `CRT2` stores `Dims::q`).
const CORTEX_MAGIC: &[u8; 4] = b"CRT2";
const CORTEX_MAGIC_V1: &[u8; 4] = b"CRTX";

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
        Cortex { layout, params: p, adam_m: vec![0.0; n], adam_v: vec![0.0; n], adam_step: 0 }
    }

    pub fn dims(&self) -> Dims {
        self.layout.dims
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

    /// Writes the cortex block (dims, parameters, AdamW state).
    pub fn write_to(&self, w: &mut dyn Write) -> Result<()> {
        w.write_all(CORTEX_MAGIC)?;
        let dm = self.dims();
        for v in [dm.d, dm.l, dm.e, dm.f, dm.k, dm.q] {
            w.write_all(&(v as u32).to_le_bytes())?;
        }
        w.write_all(&self.adam_step.to_le_bytes())?;
        write_f32_slice(w, &self.params)?;
        write_f32_slice(w, &self.adam_m)?;
        write_f32_slice(w, &self.adam_v)?;
        Ok(())
    }

    /// Reads the cortex block written by [`Self::write_to`]; returns `Ok(None)` ONLY on a clean
    /// 0-byte EOF (checkpoint without a cortex block), and `Err` on truncated or corrupt blocks.
    pub fn read_from(r: &mut dyn Read) -> Result<Option<Self>> {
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
        let fields = match &magic {
            m if m == CORTEX_MAGIC => 6,
            m if m == CORTEX_MAGIC_V1 => 5,
            _ => bail!("bloque desconocido al final del cerebro: {:?}", String::from_utf8_lossy(&magic)),
        };
        let mut v = [1usize; 6];
        let mut b4 = [0u8; 4];
        for x in v.iter_mut().take(fields) {
            r.read_exact(&mut b4)?;
            *x = u32::from_le_bytes(b4) as usize;
        }
        let dims = Dims { d: v[0], l: v[1], e: v[2], f: v[3], k: v[4], q: v[5] };
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let mut c = Cortex::new(dims, 0);
        c.adam_step = u64::from_le_bytes(b8);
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
    f
}

/// Step flags from the stream state before reading the target byte.
pub fn step_flags(m: &Memory) -> i32 {
    step_flags_for(m, m.prev_byte)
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

/// Writes the `k x 256` table distributions of `scores` into `logp`.
pub fn table_logp(scores: &ComponentScores, logp: &mut [f32]) {
    for (k, &c) in TABLE_COMPONENTS.iter().enumerate() {
        logp[k * BYTE_VOCAB..(k + 1) * BYTE_VOCAB].copy_from_slice(&scores.c[c]);
    }
}

/// The table summary given to the cortex at each step (`feat.len()` values, zero-padded):
/// - per table (10 x 3): log-probability of its most likely byte (/4), entropy (/ln 256), and
///   how much its context can be trusted (confidence code / 5; for 1 and 2 B, 1 when the row
///   has data);
/// - longest sparse context found (one-hot of 6) and its confidence (one-hot of 5);
/// - inside the prompt, inside the answer;
/// - code depth of `{` `(` `[` (each min(depth, 4) / 4).
pub fn table_features(scores: &ComponentScores, m: &Memory, feat: &mut [f32]) {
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
    feat[i + scores.conf_set % 5] = 1.0;
    i += 5;
    feat[i] = m.in_prompt_segment as u8 as f32;
    feat[i + 1] = m.in_response_segment as u8 as f32;
    i += 2;
    feat[i] = m.brace_depth.min(4) as f32 / 4.0;
    feat[i + 1] = m.paren_depth.min(4) as f32 / 4.0;
    feat[i + 2] = m.bracket_depth.min(4) as f32 / 4.0;
    debug_assert!(i + 3 <= feat.len());
}

/// Features, distributions and flags of the next step of a stream (`scores` already computed
/// on `m.history`).
pub fn step_inputs(scores: &ComponentScores, m: &Memory, feat: &mut [f32], logp: &mut [f32]) -> (u8, i32) {
    table_features(scores, m, feat);
    table_logp(scores, logp);
    (m.prev_byte, step_flags(m))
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
