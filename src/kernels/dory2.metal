#include <metal_stdlib>
using namespace metal;

// Dory 2.0 Metal compute kernels matching src/kernels/vulkan/dory2_*.comp contracts.
// Note: ABI-wired for macOS Metal builds; hardware-verified on Vulkan Aurora + CPU reference.

kernel void dory2_adaln(
    device const float *x [[buffer(0)]],
    device const float *w_norm [[buffer(1)]],
    device const float *scale [[buffer(2)]],
    device const float *beta [[buffer(3)]],
    device float *out [[buffer(4)]],
    device const float *extra_x [[buffer(5)]],
    device const float *extra_w [[buffer(6)]],
    constant uint4 &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    uint n = p.x, E = p.y, flags = p.w;
    float eps = as_type<float>(p.z);
    if (row >= n) return;
    threadgroup float red[256];
    uint rbase = row * E;
    float ss = 0.0f;
    for (uint i = tid; i < E; i += 256) { float v = x[rbase + i]; ss += v * v; }
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(red[0] / float(E) + eps);
    for (uint i = tid; i < E; i += 256) {
        float v = x[rbase + i] * inv * w_norm[i];
        if (flags & 1u) v = v * scale[i] + beta[i];
        if (flags & 2u) v += extra_x[rbase + i] * extra_w[i];
        out[rbase + i] = v;
    }
}

kernel void dory2_elem(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device const float *c [[buffer(2)]],
    device const float *d [[buffer(3)]],
    device const float *e [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant uint4 &p [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
    uint mode = p.x, n_rows = p.y, dim = p.z;
    if (idx >= n_rows * dim) return;
    uint col = idx % dim;
    if (mode == 0u) { float v = max(0.0f, a[idx]); out[idx] = v * v; }
    else if (mode == 1u) { out[idx] = a[idx] * b[col]; }
    else if (mode == 2u) { out[idx] = a[idx] + b[idx] * c[col]; }
    else if (mode == 3u) { out[idx] = a[idx] + b[col]; }
    else if (mode == 4u) {
        float st = a[idx], cur = b[idx];
        float sig = 1.0f / (1.0f + exp(-c[idx]));
        float ns = st + sig * d[col] * (cur - st);
        out[idx] = st + (ns - st) * e[col];
    }
}

kernel void dory2_gdp_conv(
    device const float *v0 [[buffer(0)]],
    device const float *k0 [[buffer(1)]],
    device const float *q0 [[buffer(2)]],
    device const float *cw [[buffer(3)]],
    device float *st [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant uint4 &p [[buffer(6)]],
    uint ch [[thread_position_in_grid]]) {
    uint n = p.x, m_vd = p.y, m_kd = p.z, kd = p.w;
    uint cd = m_vd + m_kd + kd;
    if (ch >= cd) return;
    float w0 = cw[ch*4+0], w1 = cw[ch*4+1], w2 = cw[ch*4+2], w3 = cw[ch*4+3];
    float s0 = st[ch*3+0], s1 = st[ch*3+1], s2 = st[ch*3+2];
    for (uint t = 0; t < n; t++) {
        float xt = ch < m_vd ? v0[t*m_vd+ch] : (ch < m_vd+m_kd ? k0[t*m_kd+(ch-m_vd)] : q0[t*kd+(ch-m_vd-m_kd)]);
        float acc = s0*w0 + s1*w1 + s2*w2 + xt*w3;
        out[t*cd+ch] = acc / (1.0f + exp(-acc));
        s0 = s1; s1 = s2; s2 = xt;
    }
    st[ch*3+0] = s0; st[ch*3+1] = s1; st[ch*3+2] = s2;
}

kernel void dory2_gdp_recur(
    device const float *conv [[buffer(0)]],
    device const float *a_raw [[buffer(1)]],
    device const float *b_raw [[buffer(2)]],
    device const float *z [[buffer(3)]],
    device const float *ssm_a [[buffer(4)]],
    device const float *ssm_dt [[buffer(5)]],
    device float *state [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant uint *p [[buffer(8)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    uint n = p[0], sk = p[1], sv = p[2], hk = p[3], hv = p[4], m = p[5];
    if (h >= hv || tid >= sk) return;
    uint kd = hk * sk, vd = hv * sv, cd = m * vd + (m + 1) * kd;
    uint kh = h / (hv / hk);
    float q_scale = rsqrt(float(sk));
    threadgroup float red[64], v_sh[32], z_sh[32];
    float s_reg[32];
    uint sbase = h * sv * sk;
    for (uint j = 0; j < sv; j++) s_reg[j] = state[sbase + j * sk + tid];
    float sa = ssm_a[h], dt = ssm_dt[h];
    for (uint t = 0; t < n; t++) {
        float av = a_raw[t*hv+h] + dt;
        float sp = av > 20.0f ? av : log(1.0f + exp(av));
        float decay = exp(sp * sa);
        for (uint j = 0; j < sv; j++) s_reg[j] *= decay;
        uint cbase = t * cd;
        for (uint sub = 0; sub < m; sub++) {
            float ki = conv[cbase + m*vd + sub*kd + kh*sk + tid];
            red[tid] = ki * ki;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            ki *= rsqrt(red[0] + 1e-6f);
            float beta = 1.0f / (1.0f + exp(-b_raw[(t*m+sub)*hv+h]));
            if (tid < sv) v_sh[tid] = conv[cbase + sub*vd + h*sv + tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0; j < sv; j++) {
                red[tid] = s_reg[j] * ki;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
                float delta = (v_sh[j] - red[0]) * beta;
                s_reg[j] += delta * ki;
            }
        }
        float qi = conv[cbase + m*(vd+kd) + kh*sk + tid];
        red[tid] = qi * qi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        qi *= rsqrt(red[0] + 1e-6f) * q_scale;
        if (tid < sv) z_sh[tid] = z[t*vd + h*sv + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < sv; j++) {
            red[tid] = s_reg[j] * qi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (tid == 0) { float zv = z_sh[j]; out[t*vd + h*sv + j] = red[0] * (zv / (1.0f + exp(-zv))); }
        }
    }
    for (uint j = 0; j < sv; j++) state[sbase + j * sk + tid] = s_reg[j];
}

kernel void dory2_group_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint4 &p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    uint n = p.x, groups = p.y, gdim = p.z;
    float eps = as_type<float>(p.w);
    if (gid >= n * groups) return;
    threadgroup float red[256];
    uint row = gid / groups, g = gid % groups, total = groups * gdim;
    uint xbase = row * total + g * gdim, wbase = g * gdim;
    float ss = 0.0f;
    for (uint i = tid; i < gdim; i += 256) { float v = x[xbase + i]; ss += v * v; }
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float inv = rsqrt(red[0] / float(gdim) + eps);
    for (uint i = tid; i < gdim; i += 256) out[xbase + i] = x[xbase + i] * inv * w[wbase + i];
}

kernel void dory2_kv_store(
    device const float *k [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device half *kc [[buffer(2)]],
    device half *vc [[buffer(3)]],
    device const uint *rb [[buffer(4)]],
    constant uint4 &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint n = p.x, G = p.y, D = p.z, head_stride = p.w;
    uint half_d = D >> 1;
    uint pair = gid.x, row = gid.y;
    if (row >= n || pair >= G * half_d) return;
    uint g = pair / half_d, j = pair % half_d;
    uint si = row * G * D + g * D + 2 * j;
    uint di = rb[row] + g * head_stride + 2 * j;
    kc[di] = half(k[si]); kc[di+1] = half(k[si+1]);
    vc[di] = half(v[si]); vc[di+1] = half(v[si+1]);
}

// --- Q8_0 KV store & NoPE attention (33 u32/head/tok) ---
kernel void dory2_kv_store_q8(
    device const float *k [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device uint *kc [[buffer(2)]],
    device uint *vc [[buffer(3)]],
    device const uint *posb [[buffer(4)]],
    constant uint4 &p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    uint n = p.x, G = p.y, cap = p.w;
    uint g = gid.x, row = gid.y;
    if (g >= G || row >= n) return;
    threadgroup float red[128], kb[128], vb[128];
    uint src = (row * G + g) * 128 + tid;
    float kv = k[src], vv = v[src];
    kb[tid] = kv; vb[tid] = vv;
    red[tid] = fabs(kv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] = max(red[tid], red[tid+s]); threadgroup_barrier(mem_flags::mem_threadgroup); }
    float ks = red[0] > 0.0f ? red[0] / 127.0f : 0.0f;
    float ki = ks > 0.0f ? 1.0f / ks : 0.0f;
    red[tid] = fabs(vv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] = max(red[tid], red[tid+s]); threadgroup_barrier(mem_flags::mem_threadgroup); }
    float vs = red[0] > 0.0f ? red[0] / 127.0f : 0.0f;
    float vi = vs > 0.0f ? 1.0f / vs : 0.0f;
    uint dst = (g * cap + posb[row]) * 33;
    if (tid == 0) { kc[dst] = as_type<uint>(ks); vc[dst] = as_type<uint>(vs); }
    if (tid < 32) {
        uint kp = 0, vp = 0;
        for (uint c = 0; c < 4; c++) {
            int qk = clamp(int(rint(kb[tid*4+c] * ki)), -127, 127);
            int qv = clamp(int(rint(vb[tid*4+c] * vi)), -127, 127);
            kp |= (uint(qk) & 0xFFu) << (c * 8);
            vp |= (uint(qv) & 0xFFu) << (c * 8);
        }
        kc[dst + 1 + tid] = kp;
        vc[dst + 1 + tid] = vp;
    }
}

kernel void dory2_attn_q8(
    device const float *q [[buffer(0)]],
    device const uint *kc [[buffer(1)]],
    device const uint *vc [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const uint *posb [[buffer(4)]],
    constant uint *p [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    uint n = p[0], H = p[1], G = p[2], cap = p[4];
    float scale = as_type<float>(p[5]);
    if (gid >= n * H) return;
    uint row = gid / H, h = gid % H, g = h / (H / G);
    uint pos = posb[row];
    threadgroup float red[128];
    float qv = q[gid * 128 + tid] * scale;
    float m = -3.4e38f, z = 0.0f, acc = 0.0f;
    for (uint j = 0; j <= pos; j++) {
        uint rec = (g * cap + j) * 33;
        float ks = as_type<float>(kc[rec]);
        float vs = as_type<float>(vc[rec]);
        uint kw = kc[rec + 1 + (tid >> 2)];
        int ki = int(char((kw >> ((tid & 3) * 8)) & 0xFFu));
        red[tid] = qv * (float(ki) * ks);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float sc = red[0];
        float nm = max(m, sc);
        float a = z > 0.0f ? exp(m - nm) : 0.0f;
        float wj = exp(sc - nm);
        m = nm; z = z * a + wj;
        uint vw = vc[rec + 1 + (tid >> 2)];
        int vi = int(char((vw >> ((tid & 3) * 8)) & 0xFFu));
        acc = acc * a + wj * (float(vi) * vs);
    }
    out[gid * 128 + tid] = z > 0.0f ? acc / z : 0.0f;
}

// --- TurboQuant `turbo3` KV store & attention (contract-wired; matches Vulkan/CPU ABI) ---
static inline float d2m_sign(uint seed, uint d) {
    uint x = (d + 1u) * seed;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15;
    return ((x & 1u) == 0u) ? 1.0f : -1.0f;
}
static inline float d2m_c3(uint i) {
    const float c[8] = {-2.1519927f,-1.3439093f,-0.7560052f,-0.2450942f,0.2450942f,0.7560052f,1.3439093f,2.1519927f};
    return c[i & 7u];
}
static inline uint d2m_q3(float u) {
    uint c = 0;
    if (u > -1.7479510f) c = 1; if (u > -1.0499572f) c = 2; if (u > -0.5005497f) c = 3;
    if (u > 0.0f) c = 4; if (u > 0.5005497f) c = 5; if (u > 1.0499572f) c = 6; if (u > 1.7479510f) c = 7;
    return c;
}
static inline void d2m_fwht128(threadgroup float *tmp, uint tid) {
    for (uint step = 1; step < 128; step <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint blk = tid / (step * 2), idx = tid % (step * 2);
        if (idx < step) { uint i0 = blk * step * 2 + idx, i1 = i0 + step; float a = tmp[i0], b = tmp[i1]; tmp[i0] = a + b; tmp[i1] = a - b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp[tid] *= 0.08838834764831845f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void dory2_kv_store_t3(
    device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
    device uint *kt3 [[buffer(2)]], device uint *vt3 [[buffer(3)]],
    device half *pk [[buffer(4)]], device half *pv [[buffer(5)]],
    device half *bx [[buffer(6)]], device const uint *posb [[buffer(7)]],
    constant uint4 &p [[buffer(8)]],
    uint g [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint n = p.x, G = p.y, cap = p.z, n_blk = p.w;
    if (g >= G) return;
    threadgroup float tmp[128], red[128];
    threadgroup uint code_sh[128];
    float sk = d2m_sign(0x9E3779B9u, tid), sq = d2m_sign(0x85EBCA6Bu, tid), sv = d2m_sign(0xC2B2AE35u, tid);
    for (uint row = 0; row < n; row++) {
        uint pos = posb[row], src = (row * G + g) * 128 + tid;
        float kv = k[src], vv = v[src];
        if (pos < 4) { uint sd = (g * 196 + pos) * 128 + tid; pk[sd] = half(kv); pv[sd] = half(vv); }
        uint wd = (g * 196 + 4 + (pos % 192)) * 128 + tid; pk[wd] = half(kv); pv[wd] = half(vv);
        if (n_blk > 0) {
            uint blk = pos >> 5, bb = (g * n_blk + blk) * 256;
            if ((pos & 31) == 0) { bx[bb + tid] = half(kv); bx[bb + 128 + tid] = half(kv); }
            else { bx[bb + tid] = half(min(float(bx[bb + tid]), kv)); bx[bb + 128 + tid] = half(max(float(bx[bb + 128 + tid]), kv)); }
        }
        tmp[tid] = kv * sk; d2m_fwht128(tmp, tid);
        float yk = tmp[tid]; red[tid] = yk * yk; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float sig_k = sqrt(red[0] / 128.0f) + 1e-8f;
        uint kc = d2m_q3(yk / sig_k); code_sh[tid] = kc;
        float rk = yk - sig_k * d2m_c3(kc); red[tid] = rk * rk; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float rn = sqrt(red[0]);
        tmp[tid] = rk * sq; d2m_fwht128(tmp, tid);
        float qf = tmp[tid] >= 0.0f ? 1.0f : 0.0f;
        uint kd = (g * cap + pos) * 17;
        if (tid < 4) {
            uint w0=0,w1=0,w2=0,b=tid*32;
            for (uint i=0;i<32;i++) { uint cc=code_sh[b+i]; w0|=(cc&1u)<<i; w1|=((cc>>1)&1u)<<i; w2|=((cc>>2)&1u)<<i; }
            kt3[kd+tid]=w0; kt3[kd+4+tid]=w1; kt3[kd+8+tid]=w2;
        }
        tmp[tid] = qf; threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4) { uint wq=0,b=tid*32; for (uint i=0;i<32;i++) if (tmp[b+i]>0.5f) wq|=1u<<i; kt3[kd+12+tid]=wq; }
        if (tid == 0) { half2 h2(sig_k, rn); kt3[kd+16] = as_type<uint>(h2); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tmp[tid] = vv * sv; d2m_fwht128(tmp, tid);
        float yv = tmp[tid]; red[tid] = yv * yv; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float sig_v = sqrt(red[0] / 128.0f) + 1e-8f;
        code_sh[tid] = d2m_q3(yv / sig_v); threadgroup_barrier(mem_flags::mem_threadgroup);
        uint vd = (g * cap + pos) * 13;
        if (tid < 4) {
            uint w0=0,w1=0,w2=0,b=tid*32;
            for (uint i=0;i<32;i++) { uint cc=code_sh[b+i]; w0|=(cc&1u)<<i; w1|=((cc>>1)&1u)<<i; w2|=((cc>>2)&1u)<<i; }
            vt3[vd+tid]=w0; vt3[vd+4+tid]=w1; vt3[vd+8+tid]=w2;
        }
        if (tid == 0) vt3[vd+12] = as_type<uint>(sig_v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dory2_attn_t3(
    device const float *q [[buffer(0)]], device const uint *kt3 [[buffer(1)]],
    device const uint *vt3 [[buffer(2)]], device const half *pk [[buffer(3)]],
    device const half *pv [[buffer(4)]], device const half *bx [[buffer(5)]],
    device float *out [[buffer(6)]], device const uint *posb [[buffer(7)]],
    constant uint *p [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint n = p[0], H = p[1], G = p[2], cap = p[3], n_blk = p[4];
    float scale = as_type<float>(p[5]); uint flags = p[6];
    if (gid >= n * H) return;
    uint row = gid / H, h = gid % H, g = h / (H / G), pos = posb[row];
    threadgroup float tmp[128], red[128];
    float qo = q[gid * 128 + tid];
    float sk = d2m_sign(0x9E3779B9u, tid), sq = d2m_sign(0x85EBCA6Bu, tid), sv = d2m_sign(0xC2B2AE35u, tid);
    tmp[tid] = qo * sk; d2m_fwht128(tmp, tid); float qr = tmp[tid];
    tmp[tid] = qr * sq; d2m_fwht128(tmp, tid); float qq = tmp[tid];
    uint ww = tid >> 5, wb = tid & 31;
    float m = -3.4e38f, z = 0.0f, acc_pin = 0.0f, acc_rot = 0.0f;
    uint sink_end = min(4u, pos + 1u);
    for (uint j = 0; j < sink_end; j++) {
        uint pb = (g * 196 + j) * 128 + tid;
        red[tid] = qo * float(pk[pb]); threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float sc = red[0] * scale, nm = max(m, sc), a = z > 0.0f ? exp(m - nm) : 0.0f, wj = exp(sc - nm);
        m = nm; z = z * a + wj; acc_pin = acc_pin * a + wj * float(pv[pb]); acc_rot *= a;
    }
    uint win_start = pos + 1u > 64u ? pos + 1u - 64u : 0u; if (win_start < sink_end) win_start = sink_end;
    for (uint j = win_start; j <= pos; j++) {
        uint pb = (g * 196 + 4 + (j % 192)) * 128 + tid;
        red[tid] = qo * float(pk[pb]); threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float sc = red[0] * scale, nm = max(m, sc), a = z > 0.0f ? exp(m - nm) : 0.0f, wj = exp(sc - nm);
        m = nm; z = z * a + wj; acc_pin = acc_pin * a + wj * float(pv[pb]); acc_rot *= a;
    }
    bool use_box = ((flags & 1u) != 0u) && (pos >= 2048u);
    uint j = sink_end;
    while (j < win_start) {
        uint blk = j >> 5, bend = min((blk + 1u) << 5, win_start);
        if (use_box && j == (blk << 5) && bend == ((blk + 1u) << 5)) {
            uint bb = (g * n_blk + blk) * 256;
            red[tid] = max(qo * float(bx[bb + tid]), qo * float(bx[bb + 128 + tid]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (red[0] * scale < m - 14.0f) { j = bend; continue; }
        }
        for (; j < bend; j++) {
            uint kr = (g * cap + j) * 17;
            uint cc = ((kt3[kr+ww]>>wb)&1u) | (((kt3[kr+4+ww]>>wb)&1u)<<1) | (((kt3[kr+8+ww]>>wb)&1u)<<2);
            float qs = ((kt3[kr+12+ww]>>wb)&1u) ? 1.0f : -1.0f;
            half2 km = as_type<half2>(kt3[kr+16]);
            red[tid] = qr * (float(km.x) * d2m_c3(cc)) + qq * (0.11077836568159505f * float(km.y) * qs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            float sc = red[0] * scale, nm = max(m, sc), a = z > 0.0f ? exp(m - nm) : 0.0f, wj = exp(sc - nm);
            m = nm; z = z * a + wj;
            uint vr = (g * cap + j) * 13;
            uint vc = ((vt3[vr+ww]>>wb)&1u) | (((vt3[vr+4+ww]>>wb)&1u)<<1) | (((vt3[vr+8+ww]>>wb)&1u)<<2);
            float sig_v = as_type<float>(vt3[vr+12]);
            acc_pin *= a; acc_rot = acc_rot * a + wj * (sig_v * d2m_c3(vc));
        }
    }
    tmp[tid] = acc_rot; d2m_fwht128(tmp, tid);
    out[gid * 128 + tid] = z > 0.0f ? (acc_pin + tmp[tid] * sv) / z : 0.0f;
}

kernel void dory2_attn_agents(
    device const float *q [[buffer(0)]], device const half *sk [[buffer(1)]],
    device const half *sv [[buffer(2)]], device const half *tk [[buffer(3)]],
    device const half *tv [[buffer(4)]], device float *out [[buffer(5)]],
    device const uint *posb [[buffer(6)]], constant uint *p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint A = p[0], H = p[1], G = p[2], P = p[3], pcap = p[4], tcap = p[5];
    float scale = as_type<float>(p[6]);
    if (gid >= A * H || tid >= 128) return;
    uint a = gid / H, h = gid % H, g = h / (H / G), pos = posb[a];
    threadgroup float red[128];
    float qv = q[gid * 128 + tid] * scale, m = -3.4e38f, z = 0.0f, acc = 0.0f;
    uint p_end = min(P, pos + 1u);
    for (uint j = 0; j < p_end; j++) {
        uint kb = (g * pcap + j) * 128 + tid;
        red[tid] = qv * float(sk[kb]); threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float sc = red[0], nm = max(m, sc), al = z > 0.0f ? exp(m - nm) : 0.0f, wj = exp(sc - nm);
        m = nm; z = z * al + wj; acc = acc * al + wj * float(sv[kb]);
    }
    if (pos >= P) {
        for (uint tj = 0; tj <= pos - P; tj++) {
            uint kb = ((a * G + g) * tcap + tj) * 128 + tid;
            red[tid] = qv * float(tk[kb]); threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            float sc = red[0], nm = max(m, sc), al = z > 0.0f ? exp(m - nm) : 0.0f, wj = exp(sc - nm);
            m = nm; z = z * al + wj; acc = acc * al + wj * float(tv[kb]);
        }
    }
    out[gid * 128 + tid] = z > 0.0f ? acc / z : 0.0f;
}
