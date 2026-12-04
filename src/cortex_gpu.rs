//! Training of the Latent Cortex on the GPU (feature `gpu`): truncated BPTT over windows of
//! `T` steps for `B` streams, split into micro-batches of `Bm` streams. Each micro-batch runs
//! forward, loss, backward, gradient clipping and one AdamW step; every stream keeps its
//! recurrent state from one window to the next (without gradient).
//!
//! Layout: rows are time-major inside a micro-batch (`row = t * Bm + j`). GEMMs go through
//! cuBLAS (TF32 tensor cores with `tf32`); the element-wise parts are the kernels of
//! `src/cortex_kernels.cu`, compiled with NVRTC at startup.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cudarc::cublas::sys::{cublasMath_t, cublasOperation_t, cublasSetMathMode};
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::cortex::{Cortex, Dims, FLAG_VALID, Layout};
use crate::memory::BYTE_VOCAB;

const KERNELS: &str = include_str!("cortex_kernels.cu");
const V: usize = BYTE_VOCAB;

/// Training hyper-parameters.
#[derive(Clone, Copy, Debug)]
pub struct Hyper {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub clip: f32,
    /// Weight of the auxiliary loss on the cortex's own head (`W_out h`, without the tables).
    pub aux_weight: f32,
}

impl Default for Hyper {
    fn default() -> Self {
        Self { lr: 2e-3, beta1: 0.9, beta2: 0.99, eps: 1e-8, weight_decay: 0.01, clip: 1.0, aux_weight: 0.0 }
    }
}

/// Inputs of one micro-batch (host side), rows time-major.
pub struct Batch<'a> {
    pub in_byte: &'a [i32],
    pub target: &'a [i32],
    pub flags: &'a [i32],
    pub feat: &'a [f32],
    /// Table log-probabilities packed as IEEE-754 `f16` (`u16`), halving PCIe H2D traffic.
    pub logp: &'a [u16],
    /// Loss weight of each row (1 = normal).
    pub weight: &'a [f32],
}

struct Funcs {
    embed_concat: CudaFunction,
    fill_rows: CudaFunction,
    add2: CudaFunction,
    masked_add: CudaFunction,
    masked_copy: CudaFunction,
    layernorm_fwd: CudaFunction,
    ln_affine: CudaFunction,
    layernorm_bwd: CudaFunction,
    gru_fwd: CudaFunction,
    gru_bwd: CudaFunction,
    q_scan_fwd: CudaFunction,
    q_count_update: CudaFunction,
    q_scan_bwd: CudaFunction,
    loss_fwd_bwd: CudaFunction,
    emb_bwd: CudaFunction,
    sumsq: CudaFunction,
    adamw: CudaFunction,
}

/// Saved activations of one GRU layer (N x D each, `rs` N).
struct LayerBufs {
    xh: CudaSlice<f32>,
    rs: CudaSlice<f32>,
    r: CudaSlice<f32>,
    z: CudaSlice<f32>,
    nn: CudaSlice<f32>,
    hn: CudaSlice<f32>,
    s: CudaSlice<f32>,
    sp: CudaSlice<f32>,
}

/// Loss statistics accumulated since the last [`GpuCortex::take_stats`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Mean cross-entropy of the full output, in bits per byte.
    pub bpb: f64,
    /// Same for the cortex's own head (`W_out h`), in bits per byte.
    pub aux_bpb: f64,
    /// Fraction of rows whose most likely byte was right.
    pub accuracy: f64,
    pub rows: f64,
}

pub struct GpuCortex {
    pub dims: Dims,
    pub layout: Layout,
    /// Streams per micro-batch, steps per window, total streams.
    pub bm: usize,
    pub t: usize,
    pub btot: usize,
    pub hyper: Hyper,
    pub step_count: u64,
    /// CUDA compute capability `(major, minor)` of the active GPU (e.g. `(8, 6)` RTX 3070, `(8, 9)` L4).
    pub compute_cap: (i32, i32),
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    f: Funcs,
    params: CudaSlice<f32>,
    grads: CudaSlice<f32>,
    m1: CudaSlice<f32>,
    m2: CudaSlice<f32>,
    // Inputs.
    inb: CudaSlice<i32>,
    tgt: CudaSlice<i32>,
    flags: CudaSlice<i32>,
    feat: CudaSlice<f32>,
    logp: CudaSlice<u16>,
    wt: CudaSlice<f32>,
    // Forward.
    x: CudaSlice<f32>,
    ya: CudaSlice<f32>,
    yb: CudaSlice<f32>,
    layers: Vec<LayerBufs>,
    q: CudaSlice<f32>,
    qc: CudaSlice<f32>,
    /// Gradient reaching the question vector (summed over the receiving layers).
    dq: CudaSlice<f32>,
    xho: CudaSlice<f32>,
    rso: CudaSlice<f32>,
    hh: CudaSlice<f32>,
    log: CudaSlice<f32>,
    gr: CudaSlice<f32>,
    // Backward and temporaries.
    dy: CudaSlice<f32>,
    da: CudaSlice<f32>,
    ta: CudaSlice<f32>,
    tp: CudaSlice<f32>,
    dgx: CudaSlice<f32>,
    dgh: CudaSlice<f32>,
    dsp: CudaSlice<f32>,
    ghs: CudaSlice<f32>,
    scur: CudaSlice<f32>,
    dx: CudaSlice<f32>,
    ones: CudaSlice<f32>,
    // State carried between windows (all streams).
    sinit: Vec<CudaSlice<f32>>,
    qsum: CudaSlice<f32>,
    qcnt: CudaSlice<f32>,
    acc: CudaSlice<f64>,
    sq: CudaSlice<f64>,
}

/// Row-major `C = alpha * op(A) * op(B) + beta * C` (`op(A)` is m x k, `op(B)` k x n), with
/// each matrix's storage row length as its leading dimension.
#[allow(clippy::too_many_arguments)]
fn gemm<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
    blas: &CudaBlas,
    ta: bool,
    tb: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &A,
    lda: usize,
    b: &B,
    ldb: usize,
    beta: f32,
    c: &mut C,
    ldc: usize,
) -> Result<()> {
    let op = |t: bool| if t { cublasOperation_t::CUBLAS_OP_T } else { cublasOperation_t::CUBLAS_OP_N };
    // Column-major view: C^T = op(B)^T op(A)^T.
    let cfg = GemmConfig {
        transa: op(tb),
        transb: op(ta),
        m: n as i32,
        n: m as i32,
        k: k as i32,
        alpha: 1.0f32,
        lda: ldb as i32,
        ldb: lda as i32,
        beta,
        ldc: ldc as i32,
    };
    unsafe { blas.gemm(cfg, b, a, c) }.context("cuBLAS gemm")?;
    Ok(())
}

fn grid(n: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (n.div_ceil(256).clamp(1, 8192) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

fn rows(n: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

/// Launches a kernel; every argument lives until the end of the statement, so temporary
/// views (`&buf.slice(..)`) can be passed directly.
macro_rules! launch {
    ($s:expr, $f:expr, $cfg:expr, $($a:expr),* $(,)?) => {{
        unsafe { $s.launch_builder($f)$(.arg($a))*.launch($cfg) }.context(stringify!($f))?;
    }};
}

impl GpuCortex {
    /// Uploads `cortex` (weights and AdamW state) for `btot` streams in micro-batches of `bm`
    /// streams and windows of `t` steps.
    pub fn new(cortex: &Cortex, btot: usize, bm: usize, t: usize, hyper: Hyper, tf32: bool) -> Result<Self> {
        ensure!(btot % bm == 0, "los flujos ({btot}) deben ser múltiplo del micro-lote ({bm})");
        let dims = cortex.dims();
        ensure!(dims.k <= 32, "demasiadas tablas para el kernel CUDA ({})", dims.k);
        let layout = cortex.layout.clone();
        let Dims { d, l, f, k, .. } = dims;
        let (g, xd) = (dims.g(), dims.x());
        let n = bm * t;
        let cuda = CudaContext::new(0).context("no hay GPU CUDA disponible")?;
        let (major, minor) = cuda.compute_capability().context("no se pudo consultar la compute capability CUDA")?;
        let stream = cuda.default_stream();
        let arch_flag = format!("--gpu-architecture=compute_{major}{minor}");
        let opts = CompileOptions { options: vec![arch_flag], ..Default::default() };
        let ptx = compile_ptx_with_opts(KERNELS, opts)
            .with_context(|| format!("NVRTC no pudo compilar los kernels del Córtex para compute_{major}{minor}"))?;
        let module = cuda.load_module(ptx)?;
        let load = |name: &str| module.load_function(name).with_context(|| format!("kernel {name}"));
        let funcs = Funcs {
            embed_concat: load("embed_concat")?,
            fill_rows: load("fill_rows")?,
            add2: load("add2")?,
            masked_add: load("masked_add")?,
            masked_copy: load("masked_copy")?,
            layernorm_fwd: load("layernorm_fwd")?,
            ln_affine: load("ln_affine")?,
            layernorm_bwd: load("layernorm_bwd")?,
            gru_fwd: load("gru_fwd")?,
            gru_bwd: load("gru_bwd")?,
            q_scan_fwd: load("q_scan_fwd")?,
            q_count_update: load("q_count_update")?,
            q_scan_bwd: load("q_scan_bwd")?,
            loss_fwd_bwd: load("loss_fwd_bwd")?,
            emb_bwd: load("emb_bwd")?,
            sumsq: load("sumsq")?,
            adamw: load("adamw")?,
        };
        let blas = CudaBlas::new(stream.clone())?;
        if tf32 && major >= 8 {
            unsafe {
                cublasSetMathMode(*blas.handle(), cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH);
            }
        }
        let z = |len: usize| -> Result<CudaSlice<f32>> { Ok(stream.alloc_zeros::<f32>(len.max(1))?) };
        let mut layers = Vec::with_capacity(l);
        for _ in 0..l {
            layers.push(LayerBufs {
                xh: z(n * d)?,
                rs: z(n)?,
                r: z(n * d)?,
                z: z(n * d)?,
                nn: z(n * d)?,
                hn: z(n * d)?,
                s: z(n * d)?,
                sp: z(n * d)?,
            });
        }
        let mut sinit = Vec::with_capacity(l);
        for _ in 0..l {
            sinit.push(z(btot * d)?);
        }
        Ok(Self {
            dims,
            bm,
            t,
            btot,
            hyper,
            step_count: cortex.adam_step,
            compute_cap: (major, minor),
            params: stream.clone_htod(&cortex.params)?,
            grads: z(layout.total)?,
            m1: stream.clone_htod(&cortex.adam_m)?,
            m2: stream.clone_htod(&cortex.adam_v)?,
            inb: stream.alloc_zeros::<i32>(n)?,
            tgt: stream.alloc_zeros::<i32>(n)?,
            flags: stream.alloc_zeros::<i32>(n)?,
            feat: z(n * f)?,
            logp: stream.alloc_zeros::<u16>(n * k * V)?,
            wt: z(n)?,
            x: z(n * xd)?,
            ya: z(n * d)?,
            yb: z(n * d)?,
            layers,
            q: z(n * d)?,
            qc: z(n)?,
            dq: z(n * d)?,
            xho: z(n * d)?,
            rso: z(n)?,
            hh: z(n * d)?,
            log: z(n * V)?,
            gr: z(n * k)?,
            dy: z(n * d)?,
            da: z(n * d)?,
            ta: z(n * d)?,
            tp: z(n * d)?,
            dgx: z(n * g)?,
            dgh: z(n * g)?,
            dsp: z(bm * d)?,
            ghs: z(bm * g)?,
            scur: z(bm * d)?,
            dx: z(n * xd)?,
            ones: stream.clone_htod(&vec![1.0f32; n])?,
            sinit,
            qsum: z(btot * d)?,
            qcnt: z(btot)?,
            acc: stream.alloc_zeros::<f64>(4)?,
            sq: stream.alloc_zeros::<f64>(1)?,
            layout,
            stream,
            blas,
            f: funcs,
        })
    }

    /// Underlying CUDA context (for allocating page-locked host staging buffers).
    pub fn context(&self) -> &Arc<CudaContext> {
        self.stream.context()
    }

    /// Total GPU VRAM allocated by `GpuCortex` tensors, in bytes (excluding cuBLAS workspace).
    pub fn vram_bytes(&self) -> usize {
        let Dims { d, l, f, k, .. } = self.dims;
        let (g, xd) = (self.dims.g(), self.dims.x());
        let n = self.bm * self.t;
        let f32_elems = 4 * self.layout.total
            + n * f
            + n
            + n * xd * 2
            + n * d * 11
            + l * (7 * n * d + n)
            + n * 3
            + n * V
            + n * k
            + n * g * 2
            + self.bm * (d * 2 + g)
            + l * self.btot * d
            + self.btot * (d + 1);
        let i32_elems = 3 * n;
        let u16_elems = n * k * V;
        f32_elems * 4 + i32_elems * 4 + u16_elems * 2 + 5 * 8
    }

    /// Forward + loss + backward of micro-batch `mb` (streams `mb*bm ..`); leaves the gradient
    /// in `grads` (summed over calls until [`Self::optimizer_step`]) and the new recurrent state
    /// of those streams in the carried buffers.
    pub fn forward_backward(&mut self, mb: usize, batch: &Batch) -> Result<()> {
        let Dims { d, l, e, f, k, q: nq } = self.dims;
        let (g, xd) = (self.dims.g(), self.dims.x());
        let (bm, t) = (self.bm, self.t);
        let n = bm * t;
        ensure!(batch.in_byte.len() == n && batch.logp.len() == n * k * V && batch.feat.len() == n * f, "tamaño de lote incorrecto");
        let wsum: f64 = batch.flags.iter().zip(batch.weight).filter(|(f, _)| **f & FLAG_VALID != 0).map(|(_, w)| *w as f64).sum();
        let inv_count = (1.0 / wsum.max(1e-6)) as f32;
        let s = self.stream.clone();
        s.memcpy_htod(batch.in_byte, &mut self.inb)?;
        s.memcpy_htod(batch.target, &mut self.tgt)?;
        s.memcpy_htod(batch.flags, &mut self.flags)?;
        s.memcpy_htod(batch.feat, &mut self.feat)?;
        s.memcpy_htod(batch.logp, &mut self.logp)?;
        s.memcpy_htod(batch.weight, &mut self.wt)?;
        let lay = self.layout.clone();
        let (n_i, d_i, e_i, f_i, k_i, g_i, bm_i, t_i) = (n as i32, d as i32, e as i32, f as i32, k as i32, g as i32, bm as i32, t as i32);
        let v_i = V as i32;
        let p = |o: usize, len: usize| o..o + len;

        // ---------------- Forward ----------------
        launch!(s, &self.f.embed_concat, grid(n * xd), &self.inb, &self.params.slice(p(lay.emb, V * e)), &self.feat, &mut self.x, &n_i, &e_i, &f_i);
        launch!(s, &self.f.fill_rows, grid(n * d), &mut self.ya, &self.params.slice(p(lay.b_in, d)), &n_i, &d_i);
        gemm(&self.blas, false, true, n, d, xd, &self.x, xd, &self.params.slice(p(lay.w_in, d * xd)), xd, 1.0, &mut self.ya, d)?;
        for li in 0..l {
            let lo = lay.layers[li];
            let lb = &mut self.layers[li];
            launch!(s, &self.f.layernorm_fwd, rows(n), &self.ya, &self.params.slice(p(lo.ln_g, d)), &self.params.slice(p(lo.ln_b, d)), &mut self.ta, &mut lb.xh, &mut lb.rs, &n_i, &d_i);
            launch!(s, &self.f.fill_rows, grid(n * g), &mut self.dgx, &self.params.slice(p(lo.b_x, g)), &n_i, &g_i);
            gemm(&self.blas, false, true, n, g, d, &self.ta, d, &self.params.slice(p(lo.w_x, g * d)), d, 1.0, &mut self.dgx, g)?;
            s.memcpy_dtod(&self.sinit[li].slice(mb * bm * d..(mb + 1) * bm * d), &mut self.scur)?;
            for ts in 0..t {
                gemm(&self.blas, false, true, bm, g, d, &self.scur, d, &self.params.slice(p(lo.w_h, g * d)), d, 0.0, &mut self.ghs, g)?;
                let rr = ts * bm * d..(ts + 1) * bm * d;
                launch!(
                    s,
                    &self.f.gru_fwd,
                    grid(bm * d),
                    &self.dgx.slice(ts * bm * g..(ts + 1) * bm * g),
                    &self.ghs,
                    &self.params.slice(p(lo.b_h, g)),
                    &mut self.scur,
                    &self.flags.slice(ts * bm..(ts + 1) * bm),
                    &mut lb.r.slice_mut(rr.clone()),
                    &mut lb.z.slice_mut(rr.clone()),
                    &mut lb.nn.slice_mut(rr.clone()),
                    &mut lb.hn.slice_mut(rr.clone()),
                    &mut lb.s.slice_mut(rr.clone()),
                    &mut lb.sp.slice_mut(rr.clone()),
                    &bm_i,
                    &d_i
                );
            }
            s.memcpy_dtod(&self.scur, &mut self.sinit[li].slice_mut(mb * bm * d..(mb + 1) * bm * d))?;
            let nd = (n * d) as i64;
            launch!(s, &self.f.add2, grid(n * d), &mut self.yb, &self.ya, &lb.s, &nd);
            if li == 0 {
                let qr = mb * bm * d..(mb + 1) * bm * d;
                launch!(s, &self.f.q_scan_fwd, grid(bm * d), &lb.s, &self.flags, &mut self.qsum.slice_mut(qr), &self.qcnt.slice(mb * bm..(mb + 1) * bm), &mut self.q, &mut self.qc, &t_i, &bm_i, &d_i);
                launch!(s, &self.f.q_count_update, grid(bm), &mut self.qcnt.slice_mut(mb * bm..(mb + 1) * bm), &self.qc, &t_i, &bm_i);
            }
            if li < nq {
                gemm(&self.blas, false, true, n, d, d, &self.q, d, &self.params.slice(p(lay.w_q + li * d * d, d * d)), d, 0.0, &mut self.ta, d)?;
                launch!(s, &self.f.masked_add, grid(n * d), &mut self.yb, &self.ta, &self.flags, &n_i, &d_i);
            }
            std::mem::swap(&mut self.ya, &mut self.yb);
        }
        launch!(s, &self.f.layernorm_fwd, rows(n), &self.ya, &self.params.slice(p(lay.lno_g, d)), &self.params.slice(p(lay.lno_b, d)), &mut self.hh, &mut self.xho, &mut self.rso, &n_i, &d_i);
        launch!(s, &self.f.fill_rows, grid(n * V), &mut self.log, &self.params.slice(p(lay.b_out, V)), &n_i, &v_i);
        gemm(&self.blas, false, true, n, V, d, &self.hh, d, &self.params.slice(p(lay.w_out, V * d)), d, 1.0, &mut self.log, V)?;
        launch!(s, &self.f.fill_rows, grid(n * k), &mut self.gr, &self.params.slice(p(lay.b_g, k)), &n_i, &k_i);
        gemm(&self.blas, false, true, n, k, d, &self.hh, d, &self.params.slice(p(lay.w_g, k * d)), d, 1.0, &mut self.gr, k)?;
        let aux_w = self.hyper.aux_weight;
        launch!(s, &self.f.loss_fwd_bwd, rows(n), &mut self.log, &mut self.gr, &self.logp, &self.tgt, &self.flags, &self.wt, &k_i, &inv_count, &aux_w, &mut self.acc);

        // ---------------- Backward ----------------
        let gr_ = &mut self.grads;
        gemm(&self.blas, true, false, V, d, n, &self.log, V, &self.hh, d, 1.0, &mut gr_.slice_mut(p(lay.w_out, V * d)), d)?;
        gemm(&self.blas, false, false, 1, V, n, &self.ones, n, &self.log, V, 1.0, &mut gr_.slice_mut(p(lay.b_out, V)), V)?;
        gemm(&self.blas, true, false, k, d, n, &self.gr, k, &self.hh, d, 1.0, &mut gr_.slice_mut(p(lay.w_g, k * d)), d)?;
        gemm(&self.blas, false, false, 1, k, n, &self.ones, n, &self.gr, k, 1.0, &mut gr_.slice_mut(p(lay.b_g, k)), k)?;
        gemm(&self.blas, false, false, n, d, V, &self.log, V, &self.params.slice(p(lay.w_out, V * d)), d, 0.0, &mut self.da, d)?;
        gemm(&self.blas, false, false, n, d, k, &self.gr, k, &self.params.slice(p(lay.w_g, k * d)), d, 1.0, &mut self.da, d)?;
        let zero = 0i32;
        let one = 1i32;
        launch!(s, &self.f.layernorm_bwd, rows(n), &self.da, &self.xho, &self.rso, &self.params.slice(p(lay.lno_g, d)), &mut self.dy, &mut self.tp, &n_i, &d_i, &zero);
        gemm(&self.blas, false, false, 1, d, n, &self.ones, n, &self.tp, d, 1.0, &mut gr_.slice_mut(p(lay.lno_g, d)), d)?;
        gemm(&self.blas, false, false, 1, d, n, &self.ones, n, &self.da, d, 1.0, &mut gr_.slice_mut(p(lay.lno_b, d)), d)?;

        for li in (0..l).rev() {
            let lo = lay.layers[li];
            let lb = &self.layers[li];
            // Gradient reaching this layer's state: dY (residual), plus the question path.
            let ds_ext_is_da = li == 0;
            if li < nq {
                // dy of this layer's output reaches q through W_q,l (answer steps only); the
                // contributions of every receiving layer add up in `dq`.
                let wq = lay.w_q + li * d * d;
                let beta = if li + 1 == nq { 0.0 } else { 1.0 };
                launch!(s, &self.f.masked_copy, grid(n * d), &mut self.ta, &self.dy, &self.flags, &n_i, &d_i);
                gemm(&self.blas, true, false, d, d, n, &self.ta, d, &self.q, d, 1.0, &mut gr_.slice_mut(p(wq, d * d)), d)?;
                gemm(&self.blas, false, false, n, d, d, &self.ta, d, &self.params.slice(p(wq, d * d)), d, beta, &mut self.dq, d)?;
            }
            if li == 0 {
                s.memcpy_dtod(&self.dy, &mut self.da)?;
                launch!(s, &self.f.q_scan_bwd, grid(bm * d), &self.dq, &self.qc, &self.flags, &mut self.da, &t_i, &bm_i, &d_i);
            }
            for ts in (0..t).rev() {
                let rr = ts * bm * d..(ts + 1) * bm * d;
                let has_next = (ts + 1 < t) as i32;
                let fnext = if ts + 1 < t { (ts + 1) * bm..(ts + 2) * bm } else { ts * bm..(ts + 1) * bm };
                let dsext = if ds_ext_is_da { self.da.slice(rr.clone()) } else { self.dy.slice(rr.clone()) };
                launch!(
                    s,
                    &self.f.gru_bwd,
                    grid(bm * d),
                    &lb.r.slice(rr.clone()),
                    &lb.z.slice(rr.clone()),
                    &lb.nn.slice(rr.clone()),
                    &lb.hn.slice(rr.clone()),
                    &lb.sp.slice(rr.clone()),
                    &dsext,
                    &mut self.dsp,
                    &self.flags.slice(fnext),
                    &has_next,
                    &mut self.dgx.slice_mut(ts * bm * g..(ts + 1) * bm * g),
                    &mut self.dgh.slice_mut(ts * bm * g..(ts + 1) * bm * g),
                    &bm_i,
                    &d_i
                );
                if ts > 0 {
                    gemm(&self.blas, false, false, bm, d, g, &self.dgh.slice(ts * bm * g..(ts + 1) * bm * g), g, &self.params.slice(p(lo.w_h, g * d)), d, 1.0, &mut self.dsp, d)?;
                }
            }
            gemm(&self.blas, true, false, g, d, n, &self.dgh, g, &lb.sp, d, 1.0, &mut gr_.slice_mut(p(lo.w_h, g * d)), d)?;
            gemm(&self.blas, false, false, 1, g, n, &self.ones, n, &self.dgh, g, 1.0, &mut gr_.slice_mut(p(lo.b_h, g)), g)?;
            launch!(s, &self.f.ln_affine, grid(n * d), &lb.xh, &self.params.slice(p(lo.ln_g, d)), &self.params.slice(p(lo.ln_b, d)), &mut self.ta, &n_i, &d_i);
            gemm(&self.blas, true, false, g, d, n, &self.dgx, g, &self.ta, d, 1.0, &mut gr_.slice_mut(p(lo.w_x, g * d)), d)?;
            gemm(&self.blas, false, false, 1, g, n, &self.ones, n, &self.dgx, g, 1.0, &mut gr_.slice_mut(p(lo.b_x, g)), g)?;
            gemm(&self.blas, false, false, n, d, g, &self.dgx, g, &self.params.slice(p(lo.w_x, g * d)), d, 0.0, &mut self.ta, d)?;
            launch!(s, &self.f.layernorm_bwd, rows(n), &self.ta, &lb.xh, &lb.rs, &self.params.slice(p(lo.ln_g, d)), &mut self.dy, &mut self.tp, &n_i, &d_i, &one);
            gemm(&self.blas, false, false, 1, d, n, &self.ones, n, &self.tp, d, 1.0, &mut gr_.slice_mut(p(lo.ln_g, d)), d)?;
            gemm(&self.blas, false, false, 1, d, n, &self.ones, n, &self.ta, d, 1.0, &mut gr_.slice_mut(p(lo.ln_b, d)), d)?;
        }
        gemm(&self.blas, true, false, d, xd, n, &self.dy, d, &self.x, xd, 1.0, &mut gr_.slice_mut(p(lay.w_in, d * xd)), xd)?;
        gemm(&self.blas, false, false, 1, d, n, &self.ones, n, &self.dy, d, 1.0, &mut gr_.slice_mut(p(lay.b_in, d)), d)?;
        gemm(&self.blas, false, false, n, xd, d, &self.dy, d, &self.params.slice(p(lay.w_in, d * xd)), xd, 0.0, &mut self.dx, xd)?;
        launch!(s, &self.f.emb_bwd, grid(n * e), &self.inb, &self.dx, &mut gr_.slice_mut(p(lay.emb, V * e)), &n_i, &e_i, &f_i);
        Ok(())
    }

    /// Clips the accumulated gradient to the global norm `clip`, applies AdamW with learning
    /// rate `lr` and clears the gradient.
    pub fn optimizer_step(&mut self, lr: f32) -> Result<()> {
        let s = self.stream.clone();
        let h = self.hyper;
        self.step_count += 1;
        let tc = self.step_count as f64;
        let bc1 = (1.0 - (h.beta1 as f64).powf(tc)) as f32;
        let bc2 = (1.0 - (h.beta2 as f64).powf(tc)) as f32;
        let n = self.layout.total;
        let n_i = n as i64;
        let decay = self.layout.decay_len as i64;
        s.memset_zeros(&mut self.sq)?;
        launch!(s, &self.f.sumsq, grid(n), &self.grads, &n_i, &mut self.sq);
        launch!(s, &self.f.adamw, grid(n), &mut self.params, &self.grads, &mut self.m1, &mut self.m2, &self.sq, &n_i, &decay, &lr, &h.beta1, &h.beta2, &h.eps, &h.weight_decay, &bc1, &bc2, &h.clip);
        s.memset_zeros(&mut self.grads)?;
        Ok(())
    }

    /// Loss statistics since the last call (waits for the GPU).
    pub fn take_stats(&mut self) -> Result<Stats> {
        let a = self.stream.clone_dtoh(&self.acc)?;
        self.stream.memset_zeros(&mut self.acc)?;
        let rows = a[3].max(1.0);
        let ln2 = std::f64::consts::LN_2;
        Ok(Stats { bpb: a[0] / rows / ln2, aux_bpb: a[1] / rows / ln2, accuracy: a[2] / rows, rows: a[3] })
    }

    /// Downloads the weights and AdamW state into `cortex`.
    pub fn download(&self, cortex: &mut Cortex) -> Result<()> {
        cortex.params = self.stream.clone_dtoh(&self.params)?;
        cortex.adam_m = self.stream.clone_dtoh(&self.m1)?;
        cortex.adam_v = self.stream.clone_dtoh(&self.m2)?;
        cortex.adam_step = self.step_count;
        Ok(())
    }

    /// Downloads the accumulated gradient (tests).
    pub fn gradient(&self) -> Result<Vec<f32>> {
        Ok(self.stream.clone_dtoh(&self.grads)?)
    }

    /// Waits for the GPU.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cortex::{CortexState, FLAG_PROMPT, FLAG_RESET, FLAG_RESP, K_TABLES};

    /// A small random batch: `b` streams x `t` steps, a sample boundary, prompt and answer steps.
    /// `logp` is packed as IEEE-754 `f16` (`u16`), matching the production PCIe transfer path.
    fn toy_batch(dims: Dims, b: usize, t: usize, seed: u64) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<f32>, Vec<u16>) {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        let n = b * t;
        let (mut inb, mut tgt, mut flags) = (vec![0i32; n], vec![0i32; n], vec![0i32; n]);
        let mut feat = vec![0.0f32; n * dims.f];
        let mut logp = vec![0u16; n * dims.k * V];
        for ts in 0..t {
            for j in 0..b {
                let r = ts * b + j;
                inb[r] = (next() % 256) as i32;
                tgt[r] = (next() % 256) as i32;
                let mut fl = FLAG_VALID;
                if ts == 0 && j == 0 || ts == t / 2 {
                    fl |= FLAG_RESET;
                }
                fl |= if (ts % 7) < 3 { FLAG_PROMPT } else { FLAG_RESP };
                flags[r] = fl;
                for x in &mut feat[r * dims.f..(r + 1) * dims.f] {
                    *x = (next() % 1000) as f32 / 1000.0 - 0.5;
                }
                for kk in 0..dims.k {
                    // A normalized random distribution per table.
                    let raw: Vec<f32> = (0..V).map(|_| (next() % 1000) as f32 / 300.0).collect();
                    let m = raw.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
                    let lse = m + raw.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
                    for (bb, v) in raw.iter().enumerate() {
                        logp[(r * dims.k + kk) * V + bb] = crate::cortex::f32_to_f16(v - lse);
                    }
                }
            }
        }
        (inb, tgt, flags, feat, logp)
    }

    /// Mean cross-entropy (nats) of the CPU forward over the toy batch, starting from zero state.
    fn cpu_loss(c: &Cortex, b: usize, t: usize, data: &(Vec<i32>, Vec<i32>, Vec<i32>, Vec<f32>, Vec<u16>)) -> f64 {
        let dims = c.dims();
        let (inb, tgt, flags, feat, logp_f16) = data;
        let mut lp = vec![0.0f32; dims.k * V];
        let mut total = 0.0f64;
        for j in 0..b {
            let mut st = CortexState::new(dims);
            for ts in 0..t {
                let r = ts * b + j;
                for (o, &h) in lp.iter_mut().zip(&logp_f16[r * dims.k * V..(r + 1) * dims.k * V]) {
                    *o = crate::cortex::f16_to_f32(h);
                }
                let out = c.step(&mut st, inb[r] as u8, &feat[r * dims.f..(r + 1) * dims.f], &lp, flags[r]);
                let m = out.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v)) as f64;
                let lse = m + out.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
                total += lse - out[tgt[r] as usize] as f64;
            }
        }
        total / (b * t) as f64
    }

    /// The GPU loss equals the CPU forward, and the GPU gradient equals central finite
    /// differences of the CPU loss (FP32 GEMMs, small sizes).
    #[test]
    fn gradient_matches_finite_differences() -> Result<()> {
        let dims = Dims { d: 16, l: 2, e: 8, f: 64, k: K_TABLES, q: 2 };
        let (b, t) = (4, 12);
        let mut c = Cortex::new(dims, 11);
        // Non-zero output and question weights so every path carries gradient.
        let lay = c.layout.clone();
        let mut z = 5u64;
        for i in 0..lay.total {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((z >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            if (lay.w_q..lay.w_q + dims.q * dims.d * dims.d).contains(&i)
                || (lay.w_out..lay.w_out + V * dims.d).contains(&i)
                || (lay.w_g..lay.w_g + dims.k * dims.d).contains(&i)
            {
                c.params[i] = 0.3 * u;
            }
        }
        let data = toy_batch(dims, b, t, 99);
        let hyper = Hyper { aux_weight: 0.0, ..Default::default() };
        let mut gpu = GpuCortex::new(&c, b, b, t, hyper, false)?;
        let ones = vec![1.0f32; b * t];
        let batch = Batch { in_byte: &data.0, target: &data.1, flags: &data.2, feat: &data.3, logp: &data.4, weight: &ones };
        gpu.forward_backward(0, &batch)?;
        let stats = gpu.take_stats()?;
        let grad = gpu.gradient()?;
        let cpu = cpu_loss(&c, b, t, &data);
        let gpu_nats = stats.bpb * std::f64::consts::LN_2;
        assert!((gpu_nats - cpu).abs() < 1e-4 * cpu.max(1.0), "pérdida GPU {gpu_nats} frente a CPU {cpu}");

        // Check a spread of parameters from every tensor.
        let mut checks: Vec<(String, usize)> = Vec::new();
        let mut add = |name: &str, off: usize, len: usize| {
            for j in 0..4 {
                checks.push((name.to_string(), off + (j * 7919 + 13) % len));
            }
        };
        let (d, g, xd) = (dims.d, dims.g(), dims.x());
        add("w_in", lay.w_in, d * xd);
        add("w_q0", lay.w_q, d * d);
        add("w_q1", lay.w_q + d * d, d * d);
        add("w_out", lay.w_out, V * d);
        add("w_g", lay.w_g, dims.k * d);
        add("emb", lay.emb, V * dims.e);
        add("b_in", lay.b_in, d);
        add("lno_g", lay.lno_g, d);
        add("lno_b", lay.lno_b, d);
        add("b_out", lay.b_out, V);
        add("b_g", lay.b_g, dims.k);
        for (li, lo) in lay.layers.iter().enumerate() {
            add(&format!("w_x{li}"), lo.w_x, g * d);
            add(&format!("w_h{li}"), lo.w_h, g * d);
            add(&format!("b_x{li}"), lo.b_x, g);
            add(&format!("b_h{li}"), lo.b_h, g);
            add(&format!("ln_g{li}"), lo.ln_g, d);
            add(&format!("ln_b{li}"), lo.ln_b, d);
        }
        let eps = 1e-3f32;
        let mut worst = 0.0f64;
        for (name, i) in &checks {
            let mut cp = c.clone();
            cp.params[*i] += eps;
            let lp = cpu_loss(&cp, b, t, &data);
            cp.params[*i] -= 2.0 * eps;
            let lm = cpu_loss(&cp, b, t, &data);
            let fd = (lp - lm) / (2.0 * eps as f64);
            let an = grad[*i] as f64;
            // The finite difference of an FP32 forward carries ~1e-4 of noise (logits round at
            // ~1e-7, divided by 2 eps); beyond that, 3 % relative.
            let tol = 3e-4 + 0.03 * fd.abs().max(an.abs());
            worst = worst.max((fd - an).abs() / tol);
            assert!((fd - an).abs() < tol, "{name}[{i}]: diferencias finitas {fd:.6} frente a GPU {an:.6}");
        }
        eprintln!("peor error del gradiente: {worst:.3} de la tolerancia, en {} parámetros", checks.len());
        Ok(())
    }

    /// `adamw` must skip the update without corrupting `params`, `m1` or `m2` when the gradient
    /// norm is NaN or Inf.
    #[test]
    fn adamw_skips_nan_gradient() -> Result<()> {
        let dims = Dims { d: 8, l: 1, e: 4, f: 64, k: K_TABLES, q: 1 };
        let c = Cortex::new(dims, 19);
        let mut gpu = GpuCortex::new(&c, 2, 2, 4, Hyper::default(), false)?;
        let mut bad_grads = vec![0.01f32; c.layout.total];
        bad_grads[0] = f32::NAN;
        gpu.stream.memcpy_htod(&bad_grads, &mut gpu.grads)?;
        gpu.optimizer_step(1e-2)?;
        let mut after = c.clone();
        gpu.download(&mut after)?;
        assert_eq!(after.params, c.params, "NaN gradient corrupted parameters");
        assert!(after.adam_m.iter().all(|v| v.is_finite() && *v == 0.0));
        assert!(after.adam_v.iter().all(|v| v.is_finite() && *v == 0.0));
        Ok(())
    }

    /// Scaled 4-layer `CRT3` with `FLAG_MEMORY` + `f16` `logp` transfer: GPU loss and analytical
    /// gradients must match CPU forward and central finite differences across every layer.
    #[test]
    fn crt3_scaled_multilayer_f16_gradient_matches_finite_differences() -> Result<()> {
        let dims = Dims { d: 24, l: 4, e: 16, f: 64, k: K_TABLES, q: 1 };
        let (b, t) = (4, 10);
        let mut c = Cortex::new(dims, 29);
        assert!(c.uses_feat_v3());
        let lay = c.layout.clone();
        let mut z = 13u64;
        for i in 0..lay.total {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((z >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            if (lay.w_q..lay.w_q + dims.q * dims.d * dims.d).contains(&i)
                || (lay.w_out..lay.w_out + V * dims.d).contains(&i)
                || (lay.w_g..lay.w_g + dims.k * dims.d).contains(&i)
            {
                c.params[i] = 0.25 * u;
            }
        }
        let mut data = toy_batch(dims, b, t, 177);
        // Mark the opening steps of each stream with `FLAG_MEMORY` (`[MEMORIA]` block) too.
        for j in 0..b {
            data.2[j] = FLAG_VALID | FLAG_RESET | crate::cortex::FLAG_MEMORY;
            data.2[b + j] = FLAG_VALID | crate::cortex::FLAG_MEMORY;
        }
        let hyper = Hyper { aux_weight: 0.0, ..Default::default() };
        let mut gpu = GpuCortex::new(&c, b, b, t, hyper, false)?;
        let ones = vec![1.0f32; b * t];
        let batch = Batch { in_byte: &data.0, target: &data.1, flags: &data.2, feat: &data.3, logp: &data.4, weight: &ones };
        gpu.forward_backward(0, &batch)?;
        let stats = gpu.take_stats()?;
        let grad = gpu.gradient()?;
        let cpu = cpu_loss(&c, b, t, &data);
        let gpu_nats = stats.bpb * std::f64::consts::LN_2;
        assert!((gpu_nats - cpu).abs() < 1e-4 * cpu.max(1.0), "CRT3 pérdida GPU {gpu_nats} frente a CPU {cpu}");

        let (d, g, xd) = (dims.d, dims.g(), dims.x());
        let mut checks: Vec<(String, usize)> = Vec::new();
        let mut add = |name: &str, off: usize, len: usize| {
            for j in 0..2 {
                checks.push((name.to_string(), off + (j * 7919 + 17) % len));
            }
        };
        add("w_in", lay.w_in, d * xd);
        add("w_q0", lay.w_q, d * d);
        add("w_out", lay.w_out, V * d);
        add("w_g", lay.w_g, dims.k * d);
        add("emb", lay.emb, V * dims.e);
        for (li, lo) in lay.layers.iter().enumerate() {
            add(&format!("w_x{li}"), lo.w_x, g * d);
            add(&format!("w_h{li}"), lo.w_h, g * d);
            add(&format!("ln_g{li}"), lo.ln_g, d);
        }
        let eps = 1e-3f32;
        for (name, i) in &checks {
            let mut cp = c.clone();
            cp.params[*i] += eps;
            let lp = cpu_loss(&cp, b, t, &data);
            cp.params[*i] -= 2.0 * eps;
            let lm = cpu_loss(&cp, b, t, &data);
            let fd = (lp - lm) / (2.0 * eps as f64);
            let an = grad[*i] as f64;
            let tol = 3e-4 + 0.03 * fd.abs().max(an.abs());
            assert!((fd - an).abs() < tol, "CRT3 {name}[{i}]: FD {fd:.6} vs GPU {an:.6}");
        }
        Ok(())
    }
}
