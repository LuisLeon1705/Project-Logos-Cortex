// Kernels of the Latent Cortex (compiled with NVRTC at startup; see cortex_gpu.rs).
// Rows are time-major inside a micro-batch: row = t * B + j (stream j, step t).
// Step flags: 1 = reset (first step of a sample), 2 = prompt, 4 = answer, 8 = valid, 16 = memory.
// The GEMMs are done by cuBLAS (TF32 Tensor Cores on sm_80/sm_86/sm_89); these kernels handle
// the element-wise parts with 64-bit `long long` indexing (Windows LLP64 + Linux LP64 safe)
// and IEEE-754 f16 -> f32 PTX decoding for `logp` to halve PCIe and VRAM bandwidth.

#define FLAG_RESET 1
#define FLAG_PROMPT 2
#define FLAG_RESP 4
#define FLAG_VALID 8
#define FLAG_MEMORY 16

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// Hardware binary16 -> binary32 decode via inline PTX (zero external header dependencies,
// single F2F instruction on sm_53+, including T4 sm_75, A100 sm_80, RTX 3070 sm_86, L4 sm_89).
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

// Block-wide reductions for blockDim.x = 256 (8 warps). `sh` needs 32 floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float t = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
        if (l == 0) sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ float block_max(float v, float* sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float t = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : -3.0e38f;
    if (w == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, o));
        if (l == 0) sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

// X[n] = [emb[inb[n]] (E), feat[n] (F)]
extern "C" __global__ void embed_concat(const int* __restrict__ inb, const float* __restrict__ emb,
                                        const float* __restrict__ feat, float* __restrict__ X,
                                        int N, int E, int F) {
    int EF = E + F;
    long long total = (long long)N * EF;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        int n = (int)(i / EF), c = (int)(i % EF);
        X[i] = c < E ? emb[(long long)inb[n] * E + c] : feat[(long long)n * F + (c - E)];
    }
}

// Y[n][c] = b[c]
extern "C" __global__ void fill_rows(float* __restrict__ Y, const float* __restrict__ b, int N, int C) {
    long long total = (long long)N * C;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x)
        Y[i] = b[i % C];
}

// Out = A + B
extern "C" __global__ void add2(float* __restrict__ Out, const float* __restrict__ A, const float* __restrict__ B, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        Out[i] = A[i] + B[i];
}

// Y += (answer step) ? Yq : 0
extern "C" __global__ void masked_add(float* __restrict__ Y, const float* __restrict__ Yq,
                                      const int* __restrict__ flags, int N, int D) {
    long long total = (long long)N * D;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x)
        if (flags[i / D] & FLAG_RESP) Y[i] += Yq[i];
}

// Out = (answer step) ? In : 0
extern "C" __global__ void masked_copy(float* __restrict__ Out, const float* __restrict__ In,
                                       const int* __restrict__ flags, int N, int D) {
    long long total = (long long)N * D;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x)
        Out[i] = (flags[i / D] & FLAG_RESP) ? In[i] : 0.0f;
}

// LayerNorm forward, one block (256 threads) per row.
extern "C" __global__ void layernorm_fwd(const float* __restrict__ X, const float* __restrict__ g,
                                         const float* __restrict__ b, float* __restrict__ out,
                                         float* __restrict__ xhat, float* __restrict__ rstd, int N, int D) {
    __shared__ float sh[32];
    int n = blockIdx.x;
    if (n >= N) return;
    long long base = (long long)n * D;
    const float* x = X + base;
    float s = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) s += x[c];
    float invD = 1.0f / (float)D;
    float mean = block_sum(s, sh) * invD;
    float v = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) { float d = x[c] - mean; v += d * d; }
    float r = rsqrtf(block_sum(v, sh) * invD + 1e-5f);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float xh = (x[c] - mean) * r;
        xhat[base + c] = xh;
        out[base + c] = xh * g[c] + b[c];
    }
    if (threadIdx.x == 0) rstd[n] = r;
}

// out = xhat * g + b (recomputes a LayerNorm output for the weight gradient).
extern "C" __global__ void ln_affine(const float* __restrict__ xhat, const float* __restrict__ g,
                                     const float* __restrict__ b, float* __restrict__ out, int N, int D) {
    long long total = (long long)N * D;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        int c = (int)(i % D);
        out[i] = xhat[i] * g[c] + b[c];
    }
}

// LayerNorm backward: dx (= or +=) and P = dout * xhat (for the gain gradient).
extern "C" __global__ void layernorm_bwd(const float* __restrict__ dout, const float* __restrict__ xhat,
                                         const float* __restrict__ rstd, const float* __restrict__ g,
                                         float* __restrict__ dx, float* __restrict__ P,
                                         int N, int D, int accumulate) {
    __shared__ float sh[32];
    int n = blockIdx.x;
    if (n >= N) return;
    long long base = (long long)n * D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float dxh = dout[base + c] * g[c];
        s1 += dxh;
        s2 += dxh * xhat[base + c];
    }
    float invD = 1.0f / (float)D;
    float m1 = block_sum(s1, sh) * invD;
    float m2 = block_sum(s2, sh) * invD;
    float r = rstd[n];
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float xh = xhat[base + c];
        float do_v = dout[base + c];
        float dxh = do_v * g[c];
        float v = r * (dxh - m1 - xh * m2);
        if (accumulate) dx[base + c] += v; else dx[base + c] = v;
        P[base + c] = do_v * xh;
    }
}

// GRU step forward for B rows. GX = W_x a + b_x and GH = W_h s_prev (no bias), both B x 3D
// laid out [r | z | n]. `scur` holds s_prev on entry and s_t on exit (GH was computed from
// it). On a reset row the previous state is zero.
extern "C" __global__ void gru_fwd(const float* __restrict__ GX, const float* __restrict__ GH,
                                   const float* __restrict__ bh, float* __restrict__ scur,
                                   const int* __restrict__ flags,
                                   float* __restrict__ R, float* __restrict__ Z,
                                   float* __restrict__ Nn, float* __restrict__ HN,
                                   float* __restrict__ S, float* __restrict__ SP, int B, int D) {
    long long total = (long long)B * D;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        int b = (int)(i / D), d = (int)(i % D);
        long long g = (long long)b * 3 * D;
        bool reset = flags[b] & FLAG_RESET;
        float ghr = (reset ? 0.0f : GH[g + d]) + bh[d];
        float ghz = (reset ? 0.0f : GH[g + D + d]) + bh[D + d];
        float ghn = (reset ? 0.0f : GH[g + 2 * D + d]) + bh[2 * D + d];
        float r = sigmoidf_(GX[g + d] + ghr);
        float z = sigmoidf_(GX[g + D + d] + ghz);
        float n = tanhf(GX[g + 2 * D + d] + r * ghn);
        float sp = reset ? 0.0f : scur[i];
        R[i] = r; Z[i] = z; Nn[i] = n; HN[i] = ghn; SP[i] = sp;
        float s = (1.0f - z) * n + z * sp;
        S[i] = s;
        scur[i] = s;
    }
}

// GRU step backward. ds = dSext + (gradient from step t+1 if that step used this state).
// Writes dGX (for W_x, b_x and the input), dGH (for W_h, b_h) and DSP = ds * z (the direct
// part of the gradient to the previous state; the caller adds dGH * W_h).
extern "C" __global__ void gru_bwd(const float* __restrict__ R, const float* __restrict__ Z,
                                   const float* __restrict__ Nn, const float* __restrict__ HN,
                                   const float* __restrict__ SP, const float* __restrict__ dSext,
                                   float* __restrict__ DSP, const int* __restrict__ flags_next,
                                   int has_next, float* __restrict__ DGX, float* __restrict__ DGH,
                                   int B, int D) {
    long long total = (long long)B * D;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        int b = (int)(i / D), d = (int)(i % D);
        float ds = dSext[i];
        if (has_next && !(flags_next[b] & FLAG_RESET)) ds += DSP[i];
        float r = R[i], z = Z[i], n = Nn[i], hn = HN[i], sp = SP[i];
        float dn = ds * (1.0f - z);
        float dz = ds * (sp - n);
        float dnp = dn * (1.0f - n * n);
        float drp = dnp * hn * r * (1.0f - r);
        float dzp = dz * z * (1.0f - z);
        float dhn = dnp * r;
        long long g = (long long)b * 3 * D;
        DGX[g + d] = drp; DGX[g + D + d] = dzp; DGX[g + 2 * D + d] = dnp;
        DGH[g + d] = drp; DGH[g + D + d] = dzp; DGH[g + 2 * D + d] = dhn;
        DSP[i] = ds * z;
    }
}

// Question vector: running mean of the first layer's states over the prompt steps of the
// current sample. qsum (B x D) carries the sum across windows; qcnt (B) the count (read only
// here: q_count_update writes it afterwards). QC[row] = count at that step.
extern "C" __global__ void q_scan_fwd(const float* __restrict__ S, const int* __restrict__ flags,
                                      float* __restrict__ qsum, const float* __restrict__ qcnt,
                                      float* __restrict__ Q, float* __restrict__ QC,
                                      int T, int B, int D) {
    long long total = (long long)B * D;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        int b = (int)(i / D), d = (int)(i % D);
        float sum = qsum[i], cnt = qcnt[b];
        for (int t = 0; t < T; t++) {
            long long row = (long long)t * B + b;
            int f = flags[row];
            if (f & FLAG_RESET) { sum = 0.0f; cnt = 0.0f; }
            if (f & FLAG_PROMPT) { sum += S[row * D + d]; cnt += 1.0f; }
            Q[row * D + d] = cnt > 0.0f ? sum / cnt : 0.0f;
            if (d == 0) QC[row] = cnt;
        }
        qsum[i] = sum;
    }
}

extern "C" __global__ void q_count_update(float* __restrict__ qcnt, const float* __restrict__ QC, int T, int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) qcnt[b] = QC[(long long)(T - 1) * B + b];
}

// Backward of the question vector: dS[row] += (prompt step) * Σ_{t' >= t, same sample} dQ[t'] / QC[t'].
extern "C" __global__ void q_scan_bwd(const float* __restrict__ DQ, const float* __restrict__ QC,
                                      const int* __restrict__ flags, float* __restrict__ dS,
                                      int T, int B, int D) {
    long long total = (long long)B * D;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        int b = (int)(i / D), d = (int)(i % D);
        float acc = 0.0f;
        for (int t = T - 1; t >= 0; t--) {
            long long row = (long long)t * B + b;
            float c = QC[row];
            if (c > 0.0f) acc += DQ[row * D + d] / c;
            int f = flags[row];
            if (f & FLAG_PROMPT) dS[row * D + d] += acc;
            if (f & FLAG_RESET) acc = 0.0f;
        }
    }
}

// Output, loss and its gradient, one block of 256 threads (one per byte) per row:
//   g = softplus(GR), z = LOG + Σ_k g_k f16_to_f32(logp_k), loss = CE(softmax(z), target)
//   aux = CE(softmax(LOG), target) weighted by aux_w (the cortex's own head).
// `logp` is stored as packed IEEE-754 f16 (`unsigned short`) and decoded once into registers
// (`lpk[16]`), cutting global memory traffic in this kernel by 4x compared to two f32 passes.
// Overwrites LOG with dLoss/dLOG and GR with dLoss/dGR (both already divided by the number
// of valid rows through inv_count). acc[0..4] += main CE (nats), aux CE, correct, rows.
extern "C" __global__ void loss_fwd_bwd(float* __restrict__ LOG, float* __restrict__ GR,
                                        const unsigned short* __restrict__ logp,
                                        const int* __restrict__ tgt, const int* __restrict__ flags,
                                        const float* __restrict__ wt, int K, float inv_count,
                                        float aux_w, double* __restrict__ acc) {
    __shared__ float sh[32];
    __shared__ float gk[32];
    __shared__ float sgk[32];
    int n = blockIdx.x;
    int b = threadIdx.x;
    int f = flags[n];
    bool valid = f & FLAG_VALID;
    if (b < K) {
        float x = GR[(long long)n * K + b];
        gk[b] = softplusf_(x);
        sgk[b] = sigmoidf_(x);
    }
    __syncthreads();
    const unsigned short* lp = logp + (long long)n * K * 256;
    float lpk[16];
    float lg = LOG[(long long)n * 256 + b];
    float z = lg;
    if (K <= 16) {
        for (int k = 0; k < K; k++) {
            float v = f16_to_f32(lp[k * 256 + b]);
            lpk[k] = v;
            z += gk[k] * v;
        }
    } else {
        for (int k = 0; k < K; k++) {
            z += gk[k] * f16_to_f32(lp[k * 256 + b]);
        }
    }
    float mz = block_max(z, sh);
    float ez = expf(z - mz);
    float sz = block_sum(ez, sh);
    float ml = block_max(lg, sh);
    float el = expf(lg - ml);
    float sl = block_sum(el, sh);
    int y = tgt[n];
    float onehot = (b == y) ? 1.0f : 0.0f;
    // Per-row loss weight (inv_count = 1 / sum of the weights of the valid rows).
    float w = wt[n] * inv_count;
    float dz = valid ? (ez / sz - onehot) * w : 0.0f;
    float dl = dz + (valid ? aux_w * (el / sl - onehot) * w : 0.0f);
    LOG[(long long)n * 256 + b] = dl;
    if (K <= 16) {
        for (int k = 0; k < K; k++) {
            float s = block_sum(dz * lpk[k], sh);
            if (b == 0) GR[(long long)n * K + k] = s * sgk[k];
        }
    } else {
        for (int k = 0; k < K; k++) {
            float s = block_sum(dz * f16_to_f32(lp[k * 256 + b]), sh);
            if (b == 0) GR[(long long)n * K + k] = s * sgk[k];
        }
    }
    if (valid && b == y) {
        atomicAdd(&acc[0], (double)(logf(sz) + mz - z));
        atomicAdd(&acc[1], (double)(logf(sl) + ml - lg));
        atomicAdd(&acc[2], (double)(z >= mz ? 1.0f : 0.0f));
        atomicAdd(&acc[3], 1.0);
    }
}

// Embedding gradient: dEmb[inb[n]] += DX[n][0..E].
extern "C" __global__ void emb_bwd(const int* __restrict__ inb, const float* __restrict__ DX,
                                   float* __restrict__ dEmb, int N, int E, int F) {
    long long total = (long long)N * E;
    int EF = E + F;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        int n = (int)(i / E), e = (int)(i % E);
        atomicAdd(&dEmb[(long long)inb[n] * E + e], DX[(long long)n * EF + e]);
    }
}

// out[0] += Σ x^2
extern "C" __global__ void sumsq(const float* __restrict__ x, long long n, double* __restrict__ out) {
    __shared__ float sh[32];
    float s = 0.0f;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) s += x[i] * x[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) atomicAdd(out, (double)s);
}

// AdamW with global-norm clipping (the norm comes from `sumsq`); weight decay only on the
// first decay_len parameters (the matrices). Skips the step if the norm is NaN/Inf.
extern "C" __global__ void adamw(float* __restrict__ p, const float* __restrict__ g,
                                 float* __restrict__ m, float* __restrict__ v,
                                 const double* __restrict__ sq, long long n, long long decay_len,
                                 float lr, float b1, float b2, float eps, float wd,
                                 float bc1, float bc2, float clip) {
    float norm = (float)sqrt(sq[0]);
    if (!isfinite(norm)) return;
    float scale = norm > clip ? clip / (norm + 1e-6f) : 1.0f;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        float gr = g[i] * scale;
        if (!isfinite(gr)) continue;
        float mi = b1 * m[i] + (1.0f - b1) * gr;
        float vi = b2 * v[i] + (1.0f - b2) * gr * gr;
        m[i] = mi;
        v[i] = vi;
        float upd = (mi / bc1) / (sqrtf(vi / bc2) + eps);
        if (i < decay_len) upd += wd * p[i];
        p[i] -= lr * upd;
    }
}
