#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// Dory 2.0 CUDA compute kernels matching src/kernels/vulkan/dory2_*.comp contracts.
// Note: ABI-wired for NVIDIA CUDA builds; hardware-verified on Vulkan Aurora + CPU reference.

extern "C" __global__ void dory2_adaln(
    const float *x, const float *w_norm, const float *scale, const float *beta,
    float *out, const float *extra_x, const float *extra_w,
    uint32_t n, uint32_t E, uint32_t eps_bits, uint32_t flags) {
    uint32_t row = blockIdx.x, tid = threadIdx.x;
    if (row >= n) return;
    __shared__ float red[256];
    float eps = __uint_as_float(eps_bits);
    uint32_t rbase = row * E;
    float ss = 0.0f;
    for (uint32_t i = tid; i < E; i += 256) { float v = x[rbase + i]; ss += v * v; }
    red[tid] = ss; __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; __syncthreads(); }
    float inv = rsqrtf(red[0] / (float)E + eps);
    for (uint32_t i = tid; i < E; i += 256) {
        float v = x[rbase + i] * inv * w_norm[i];
        if (flags & 1u) v = v * scale[i] + beta[i];
        if (flags & 2u) v += extra_x[rbase + i] * extra_w[i];
        out[rbase + i] = v;
    }
}

extern "C" __global__ void dory2_elem(
    const float *a, const float *b, const float *c, const float *d, const float *e,
    float *out, uint32_t mode, uint32_t n_rows, uint32_t dim, uint32_t flags) {
    (void)flags;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * dim) return;
    uint32_t col = idx % dim;
    if (mode == 0u) { float v = fmaxf(0.0f, a[idx]); out[idx] = v * v; }
    else if (mode == 1u) { out[idx] = a[idx] * b[col]; }
    else if (mode == 2u) { out[idx] = a[idx] + b[idx] * c[col]; }
    else if (mode == 3u) { out[idx] = a[idx] + b[col]; }
    else if (mode == 4u) {
        float st = a[idx], cur = b[idx];
        float sig = 1.0f / (1.0f + expf(-c[idx]));
        float ns = st + sig * d[col] * (cur - st);
        out[idx] = st + (ns - st) * e[col];
    }
}

extern "C" __global__ void dory2_gdp_conv(
    const float *v0, const float *k0, const float *q0, const float *cw, float *st, float *out,
    uint32_t n, uint32_t m_vd, uint32_t m_kd, uint32_t kd) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cd = m_vd + m_kd + kd;
    if (ch >= cd) return;
    float w0 = cw[ch*4+0], w1 = cw[ch*4+1], w2 = cw[ch*4+2], w3 = cw[ch*4+3];
    float s0 = st[ch*3+0], s1 = st[ch*3+1], s2 = st[ch*3+2];
    for (uint32_t t = 0; t < n; t++) {
        float xt = ch < m_vd ? v0[t*m_vd+ch] : (ch < m_vd+m_kd ? k0[t*m_kd+(ch-m_vd)] : q0[t*kd+(ch-m_vd-m_kd)]);
        float acc = s0*w0 + s1*w1 + s2*w2 + xt*w3;
        out[t*cd+ch] = acc / (1.0f + expf(-acc));
        s0 = s1; s1 = s2; s2 = xt;
    }
    st[ch*3+0] = s0; st[ch*3+1] = s1; st[ch*3+2] = s2;
}

extern "C" __global__ void dory2_gdp_recur(
    const float *conv, const float *a_raw, const float *b_raw, const float *z,
    const float *ssm_a, const float *ssm_dt, float *state, float *out,
    uint32_t n, uint32_t sk, uint32_t sv, uint32_t hk, uint32_t hv, uint32_t m) {
    uint32_t h = blockIdx.x, tid = threadIdx.x;
    if (h >= hv || tid >= sk) return;
    uint32_t kd = hk * sk, vd = hv * sv, cd = m * vd + (m + 1) * kd;
    uint32_t kh = h / (hv / hk);
    float q_scale = rsqrtf((float)sk);
    __shared__ float red[64], v_sh[32], z_sh[32];
    float s_reg[32];
    uint32_t sbase = h * sv * sk;
    for (uint32_t j = 0; j < sv; j++) s_reg[j] = state[sbase + j * sk + tid];
    float sa = ssm_a[h], dt = ssm_dt[h];
    for (uint32_t t = 0; t < n; t++) {
        float av = a_raw[t*hv+h] + dt;
        float sp = av > 20.0f ? av : logf(1.0f + expf(av));
        float decay = expf(sp * sa);
        for (uint32_t j = 0; j < sv; j++) s_reg[j] *= decay;
        uint32_t cbase = t * cd;
        for (uint32_t sub = 0; sub < m; sub++) {
            float ki = conv[cbase + m*vd + sub*kd + kh*sk + tid];
            red[tid] = ki * ki; __syncthreads();
            for (uint32_t s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
            ki *= rsqrtf(red[0] + 1e-6f);
            float beta = 1.0f / (1.0f + expf(-b_raw[(t*m+sub)*hv+h]));
            if (tid < sv) v_sh[tid] = conv[cbase + sub*vd + h*sv + tid];
            __syncthreads();
            for (uint32_t j = 0; j < sv; j++) {
                red[tid] = s_reg[j] * ki; __syncthreads();
                for (uint32_t s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
                float delta = (v_sh[j] - red[0]) * beta;
                s_reg[j] += delta * ki;
            }
        }
        float qi = conv[cbase + m*(vd+kd) + kh*sk + tid];
        red[tid] = qi * qi; __syncthreads();
        for (uint32_t s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        qi *= rsqrtf(red[0] + 1e-6f) * q_scale;
        if (tid < sv) z_sh[tid] = z[t*vd + h*sv + tid];
        __syncthreads();
        for (uint32_t j = 0; j < sv; j++) {
            red[tid] = s_reg[j] * qi; __syncthreads();
            for (uint32_t s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
            if (tid == 0) { float zv = z_sh[j]; out[t*vd + h*sv + j] = red[0] * (zv / (1.0f + expf(-zv))); }
        }
    }
    for (uint32_t j = 0; j < sv; j++) state[sbase + j * sk + tid] = s_reg[j];
}

extern "C" __global__ void dory2_group_rmsnorm(
    const float *x, const float *w, float *out,
    uint32_t n, uint32_t groups, uint32_t gdim, uint32_t eps_bits) {
    uint32_t gid = blockIdx.x, tid = threadIdx.x;
    if (gid >= n * groups) return;
    __shared__ float red[256];
    float eps = __uint_as_float(eps_bits);
    uint32_t row = gid / groups, g = gid % groups, total = groups * gdim;
    uint32_t xbase = row * total + g * gdim, wbase = g * gdim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < gdim; i += 256) { float v = x[xbase + i]; ss += v * v; }
    red[tid] = ss; __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
    float inv = rsqrtf(red[0] / (float)gdim + eps);
    for (uint32_t i = tid; i < gdim; i += 256) out[xbase + i] = x[xbase + i] * inv * w[wbase + i];
}

extern "C" __global__ void dory2_kv_store(
    const float *k, const float *v, __half *kc, __half *vc, const uint32_t *rb,
    uint32_t n, uint32_t G, uint32_t D, uint32_t head_stride) {
    uint32_t half_d = D >> 1;
    uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    if (row >= n || pair >= G * half_d) return;
    uint32_t g = pair / half_d, j = pair % half_d;
    uint32_t si = row * G * D + g * D + 2 * j;
    uint32_t di = rb[row] + g * head_stride + 2 * j;
    kc[di] = __float2half(k[si]); kc[di+1] = __float2half(k[si+1]);
    vc[di] = __float2half(v[si]); vc[di+1] = __float2half(v[si+1]);
}

// --- Q8_0 KV store & NoPE attention (33 u32/head/tok) ---
extern "C" __global__ void dory2_kv_store_q8(
    const float *k, const float *v, uint32_t *kc, uint32_t *vc, const uint32_t *posb,
    uint32_t n, uint32_t G, uint32_t D, uint32_t cap) {
    (void)D;
    uint32_t g = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    if (g >= G || row >= n) return;
    __shared__ float red[128], kb[128], vb[128];
    uint32_t src = (row * G + g) * 128 + tid;
    float kv = k[src], vv = v[src];
    kb[tid] = kv; vb[tid] = vv;
    red[tid] = fabsf(kv); __syncthreads();
    for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] = fmaxf(red[tid], red[tid+s]); __syncthreads(); }
    float ks = red[0] > 0.0f ? red[0] / 127.0f : 0.0f, ki = ks > 0.0f ? 1.0f / ks : 0.0f;
    red[tid] = fabsf(vv); __syncthreads();
    for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] = fmaxf(red[tid], red[tid+s]); __syncthreads(); }
    float vs = red[0] > 0.0f ? red[0] / 127.0f : 0.0f, vi = vs > 0.0f ? 1.0f / vs : 0.0f;
    uint32_t dst = (g * cap + posb[row]) * 33;
    if (tid == 0) { kc[dst] = __float_as_uint(ks); vc[dst] = __float_as_uint(vs); }
    if (tid < 32) {
        uint32_t kp = 0, vp = 0;
        for (uint32_t c = 0; c < 4; c++) {
            int qk = max(-127, min(127, (int)rintf(kb[tid*4+c] * ki)));
            int qv = max(-127, min(127, (int)rintf(vb[tid*4+c] * vi)));
            kp |= ((uint32_t)qk & 0xFFu) << (c * 8);
            vp |= ((uint32_t)qv & 0xFFu) << (c * 8);
        }
        kc[dst + 1 + tid] = kp; vc[dst + 1 + tid] = vp;
    }
}

extern "C" __global__ void dory2_attn_q8(
    const float *q, const uint32_t *kc, const uint32_t *vc, float *out, const uint32_t *posb,
    uint32_t n, uint32_t H, uint32_t G, uint32_t D, uint32_t cap, uint32_t scale_bits) {
    (void)D;
    uint32_t gid = blockIdx.x, tid = threadIdx.x;
    if (gid >= n * H) return;
    uint32_t row = gid / H, h = gid % H, g = h / (H / G), pos = posb[row];
    float scale = __uint_as_float(scale_bits);
    __shared__ float red[128];
    float qv = q[gid * 128 + tid] * scale;
    float m = -3.4e38f, z = 0.0f, acc = 0.0f;
    for (uint32_t j = 0; j <= pos; j++) {
        uint32_t rec = (g * cap + j) * 33;
        float ks = __uint_as_float(kc[rec]), vs = __uint_as_float(vc[rec]);
        int ki = (int)(int8_t)((kc[rec + 1 + (tid >> 2)] >> ((tid & 3) * 8)) & 0xFFu);
        red[tid] = qv * ((float)ki * ks); __syncthreads();
        for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        float sc = red[0], nm = fmaxf(m, sc), a = z > 0.0f ? expf(m - nm) : 0.0f, wj = expf(sc - nm);
        m = nm; z = z * a + wj;
        int vi = (int)(int8_t)((vc[rec + 1 + (tid >> 2)] >> ((tid & 3) * 8)) & 0xFFu);
        acc = acc * a + wj * ((float)vi * vs);
    }
    out[gid * 128 + tid] = z > 0.0f ? acc / z : 0.0f;
}

// --- TurboQuant `turbo3` KV store & attention (contract-wired; matches Vulkan/CPU ABI) ---
__device__ static inline float d2c_sign(uint32_t seed, uint32_t d) {
    uint32_t x = (d + 1u) * seed; x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15;
    return ((x & 1u) == 0u) ? 1.0f : -1.0f;
}
__device__ static inline float d2c_c3(uint32_t i) {
    const float c[8] = {-2.1519927f,-1.3439093f,-0.7560052f,-0.2450942f,0.2450942f,0.7560052f,1.3439093f,2.1519927f};
    return c[i & 7u];
}
__device__ static inline uint32_t d2c_q3(float u) {
    uint32_t c = 0;
    if (u > -1.7479510f) c = 1; if (u > -1.0499572f) c = 2; if (u > -0.5005497f) c = 3;
    if (u > 0.0f) c = 4; if (u > 0.5005497f) c = 5; if (u > 1.0499572f) c = 6; if (u > 1.7479510f) c = 7;
    return c;
}
__device__ static inline void d2c_fwht128(float *tmp, uint32_t tid) {
    for (uint32_t step = 1; step < 128; step <<= 1) {
        __syncthreads();
        uint32_t blk = tid / (step * 2), idx = tid % (step * 2);
        if (idx < step) { uint32_t i0 = blk * step * 2 + idx, i1 = i0 + step; float a = tmp[i0], b = tmp[i1]; tmp[i0] = a + b; tmp[i1] = a - b; }
    }
    __syncthreads();
    tmp[tid] *= 0.08838834764831845f;
    __syncthreads();
}

extern "C" __global__ void dory2_kv_store_t3(
    const float *k, const float *v, uint32_t *kt3, uint32_t *vt3,
    __half *pk, __half *pv, __half *bx, const uint32_t *posb,
    uint32_t n, uint32_t G, uint32_t cap, uint32_t n_blk) {
    uint32_t g = blockIdx.x, tid = threadIdx.x;
    if (g >= G) return;
    __shared__ float tmp[128], red[128];
    __shared__ uint32_t code_sh[128];
    float sk = d2c_sign(0x9E3779B9u, tid), sq = d2c_sign(0x85EBCA6Bu, tid), sv = d2c_sign(0xC2B2AE35u, tid);
    for (uint32_t row = 0; row < n; row++) {
        uint32_t pos = posb[row], src = (row * G + g) * 128 + tid;
        float kv = k[src], vv = v[src];
        if (pos < 4) { uint32_t sd = (g * 196 + pos) * 128 + tid; pk[sd] = __float2half(kv); pv[sd] = __float2half(vv); }
        uint32_t wd = (g * 196 + 4 + (pos % 192)) * 128 + tid; pk[wd] = __float2half(kv); pv[wd] = __float2half(vv);
        if (n_blk > 0) {
            uint32_t blk = pos >> 5, bb = (g * n_blk + blk) * 256;
            if ((pos & 31) == 0) { bx[bb + tid] = __float2half(kv); bx[bb + 128 + tid] = __float2half(kv); }
            else { bx[bb + tid] = __float2half(fminf(__half2float(bx[bb + tid]), kv)); bx[bb + 128 + tid] = __float2half(fmaxf(__half2float(bx[bb + 128 + tid]), kv)); }
        }
        tmp[tid] = kv * sk; d2c_fwht128(tmp, tid);
        float yk = tmp[tid]; red[tid] = yk * yk; __syncthreads();
        for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        float sig_k = sqrtf(red[0] / 128.0f) + 1e-8f;
        uint32_t kc = d2c_q3(yk / sig_k); code_sh[tid] = kc;
        float rk = yk - sig_k * d2c_c3(kc); red[tid] = rk * rk; __syncthreads();
        for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        float rn = sqrtf(red[0]);
        tmp[tid] = rk * sq; d2c_fwht128(tmp, tid);
        float qf = tmp[tid] >= 0.0f ? 1.0f : 0.0f;
        uint32_t kd = (g * cap + pos) * 17;
        if (tid < 4) {
            uint32_t w0=0,w1=0,w2=0,b=tid*32;
            for (uint32_t i=0;i<32;i++) { uint32_t cc=code_sh[b+i]; w0|=(cc&1u)<<i; w1|=((cc>>1)&1u)<<i; w2|=((cc>>2)&1u)<<i; }
            kt3[kd+tid]=w0; kt3[kd+4+tid]=w1; kt3[kd+8+tid]=w2;
        }
        tmp[tid] = qf; __syncthreads();
        if (tid < 4) { uint32_t wq=0,b=tid*32; for (uint32_t i=0;i<32;i++) if (tmp[b+i]>0.5f) wq|=1u<<i; kt3[kd+12+tid]=wq; }
        if (tid == 0) { __half2 h2 = __floats2half2_rn(sig_k, rn); kt3[kd+16] = *(uint32_t *)&h2; }
        __syncthreads();
        tmp[tid] = vv * sv; d2c_fwht128(tmp, tid);
        float yv = tmp[tid]; red[tid] = yv * yv; __syncthreads();
        for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        float sig_v = sqrtf(red[0] / 128.0f) + 1e-8f;
        code_sh[tid] = d2c_q3(yv / sig_v); __syncthreads();
        uint32_t vd = (g * cap + pos) * 13;
        if (tid < 4) {
            uint32_t w0=0,w1=0,w2=0,b=tid*32;
            for (uint32_t i=0;i<32;i++) { uint32_t cc=code_sh[b+i]; w0|=(cc&1u)<<i; w1|=((cc>>1)&1u)<<i; w2|=((cc>>2)&1u)<<i; }
            vt3[vd+tid]=w0; vt3[vd+4+tid]=w1; vt3[vd+8+tid]=w2;
        }
        if (tid == 0) vt3[vd+12] = __float_as_uint(sig_v);
        __syncthreads();
    }
}

extern "C" __global__ void dory2_attn_t3(
    const float *q, const uint32_t *kt3, const uint32_t *vt3,
    const __half *pk, const __half *pv, const __half *bx,
    float *out, const uint32_t *posb,
    uint32_t n, uint32_t H, uint32_t G, uint32_t cap, uint32_t n_blk, uint32_t scale_bits, uint32_t flags) {
    uint32_t gid = blockIdx.x, tid = threadIdx.x;
    if (gid >= n * H) return;
    uint32_t row = gid / H, h = gid % H, g = h / (H / G), pos = posb[row];
    float scale = __uint_as_float(scale_bits);
    __shared__ float tmp[128], red[128];
    float qo = q[gid * 128 + tid];
    float sk = d2c_sign(0x9E3779B9u, tid), sq = d2c_sign(0x85EBCA6Bu, tid), sv = d2c_sign(0xC2B2AE35u, tid);
    tmp[tid] = qo * sk; d2c_fwht128(tmp, tid); float qr = tmp[tid];
    tmp[tid] = qr * sq; d2c_fwht128(tmp, tid); float qq = tmp[tid];
    uint32_t ww = tid >> 5, wb = tid & 31;
    float m = -3.4e38f, z = 0.0f, acc_pin = 0.0f, acc_rot = 0.0f;
    uint32_t sink_end = min(4u, pos + 1u);
    for (uint32_t j = 0; j < sink_end; j++) {
        uint32_t pb = (g * 196 + j) * 128 + tid;
        red[tid] = qo * __half2float(pk[pb]); __syncthreads();
        for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        float sc = red[0] * scale, nm = fmaxf(m, sc), a = z > 0.0f ? expf(m - nm) : 0.0f, wj = expf(sc - nm);
        m = nm; z = z * a + wj; acc_pin = acc_pin * a + wj * __half2float(pv[pb]); acc_rot *= a;
    }
    uint32_t win_start = pos + 1u > 64u ? pos + 1u - 64u : 0u; if (win_start < sink_end) win_start = sink_end;
    for (uint32_t j = win_start; j <= pos; j++) {
        uint32_t pb = (g * 196 + 4 + (j % 192)) * 128 + tid;
        red[tid] = qo * __half2float(pk[pb]); __syncthreads();
        for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        float sc = red[0] * scale, nm = fmaxf(m, sc), a = z > 0.0f ? expf(m - nm) : 0.0f, wj = expf(sc - nm);
        m = nm; z = z * a + wj; acc_pin = acc_pin * a + wj * __half2float(pv[pb]); acc_rot *= a;
    }
    bool use_box = ((flags & 1u) != 0u) && (pos >= 2048u);
    uint32_t j = sink_end;
    while (j < win_start) {
        uint32_t blk = j >> 5, bend = min((blk + 1u) << 5, win_start);
        if (use_box && j == (blk << 5) && bend == ((blk + 1u) << 5)) {
            uint32_t bb = (g * n_blk + blk) * 256;
            red[tid] = fmaxf(qo * __half2float(bx[bb + tid]), qo * __half2float(bx[bb + 128 + tid]));
            __syncthreads();
            for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
            if (red[0] * scale < m - 14.0f) { j = bend; continue; }
        }
        for (; j < bend; j++) {
            uint32_t kr = (g * cap + j) * 17;
            uint32_t cc = ((kt3[kr+ww]>>wb)&1u) | (((kt3[kr+4+ww]>>wb)&1u)<<1) | (((kt3[kr+8+ww]>>wb)&1u)<<2);
            float qs = ((kt3[kr+12+ww]>>wb)&1u) ? 1.0f : -1.0f;
            __half2 km = *(const __half2 *)&kt3[kr+16];
            red[tid] = qr * (__half2float(km.x) * d2c_c3(cc)) + qq * (0.11077836568159505f * __half2float(km.y) * qs);
            __syncthreads();
            for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
            float sc = red[0] * scale, nm = fmaxf(m, sc), a = z > 0.0f ? expf(m - nm) : 0.0f, wj = expf(sc - nm);
            m = nm; z = z * a + wj;
            uint32_t vr = (g * cap + j) * 13;
            uint32_t vc = ((vt3[vr+ww]>>wb)&1u) | (((vt3[vr+4+ww]>>wb)&1u)<<1) | (((vt3[vr+8+ww]>>wb)&1u)<<2);
            float sig_v = __uint_as_float(vt3[vr+12]);
            acc_pin *= a; acc_rot = acc_rot * a + wj * (sig_v * d2c_c3(vc));
        }
    }
    tmp[tid] = acc_rot; d2c_fwht128(tmp, tid);
    out[gid * 128 + tid] = z > 0.0f ? (acc_pin + tmp[tid] * sv) / z : 0.0f;
}

extern "C" __global__ void dory2_attn_agents(
    const float *q, const __half *sk, const __half *sv, const __half *tk, const __half *tv,
    float *out, const uint32_t *posb,
    uint32_t A, uint32_t H, uint32_t G, uint32_t P, uint32_t pcap, uint32_t tcap, uint32_t scale_bits) {
    uint32_t gid = blockIdx.x, tid = threadIdx.x;
    if (gid >= A * H || tid >= 128) return;
    uint32_t a = gid / H, h = gid % H, g = h / (H / G), pos = posb[a];
    float scale = __uint_as_float(scale_bits);
    __shared__ float red[128];
    float qv = q[gid * 128 + tid] * scale, m = -3.4e38f, z = 0.0f, acc = 0.0f;
    uint32_t p_end = min(P, pos + 1u);
    for (uint32_t j = 0; j < p_end; j++) {
        uint32_t kb = (g * pcap + j) * 128 + tid;
        red[tid] = qv * __half2float(sk[kb]); __syncthreads();
        for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        float sc = red[0], nm = fmaxf(m, sc), al = z > 0.0f ? expf(m - nm) : 0.0f, wj = expf(sc - nm);
        m = nm; z = z * al + wj; acc = acc * al + wj * __half2float(sv[kb]);
    }
    if (pos >= P) {
        for (uint32_t tj = 0; tj <= pos - P; tj++) {
            uint32_t kb = ((a * G + g) * tcap + tj) * 128 + tid;
            red[tid] = qv * __half2float(tk[kb]); __syncthreads();
            for (uint32_t s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
            float sc = red[0], nm = fmaxf(m, sc), al = z > 0.0f ? expf(m - nm) : 0.0f, wj = expf(sc - nm);
            m = nm; z = z * al + wj; acc = acc * al + wj * __half2float(tv[kb]);
        }
    }
    out[gid * 128 + tid] = z > 0.0f ? acc / z : 0.0f;
}
