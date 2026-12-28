// CPU scalar backend for the bc_* ABI in metal_bridge.h.
// Every kernel of src/kernels/cuda/*.cu is implemented as readable scalar C, so the Blood
// encoders can run without a GPU.  Commands execute synchronously during dispatch.
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#include "metal_bridge.h"

#pragma STDC FP_CONTRACT OFF

// ---------------------------------------------------------------------------------------------------
// Errors and timing

static _Thread_local char bc_err[2048];

static void bc_clear_error(void) { bc_err[0] = '\0'; }

static int32_t bc_fail(const char *msg) {
    snprintf(bc_err, sizeof bc_err, "%s", msg ? msg : "unknown error");
    return -1;
}

static int32_t bc_failf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(bc_err, sizeof bc_err, fmt, ap);
    va_end(ap);
    return -1;
}

static uint64_t bc_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

// ---------------------------------------------------------------------------------------------------
// Small scalar helpers: little-endian loads/stores, half conversion, and the math needed by kernels.

static inline uint16_t rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline void wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static inline uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)(v >> 24);
}

static inline float bits_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static inline float rd_f32(const uint8_t *p) { return bits_f32(rd_u32_le(p)); }

static inline void wr_f32(uint8_t *p, float f) { wr_u32_le(p, f32_bits(f)); }

static inline int8_t s8(uint8_t v) { return (int8_t)(v < 128u ? (int)v : (int)v - 256); }

// IEEE binary16 to binary32.  Handles normals, subnormals, infinities and NaNs exactly.
static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bits_f32(bits);
}

// binary32 to binary16 with round-to-nearest-even, matching __float2half_rn / numpy astype(f2).
static uint16_t f32_to_f16(float f) {
    const uint32_t x = f32_bits(f);
    const uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) {
            uint16_t payload = (uint16_t)(mant >> 13);
            if (payload == 0) payload = 0x0200u;
            return (uint16_t)(sign | 0x7C00u | payload);
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    const int32_t new_exp = (int32_t)exp - 112;
    if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        const uint32_t shift = (uint32_t)(14 - new_exp);
        const uint32_t m = mant | 0x800000u;
        uint32_t half_m = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) half_m++;
        if (half_m >= 0x400u) return (uint16_t)(sign | 0x0400u);
        return (uint16_t)(sign | (uint16_t)half_m);
    }
    uint32_t half_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    int32_t e = new_exp;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x400u) {
            half_m = 0;
            e++;
            if (e >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint16_t)e << 10) | (uint16_t)half_m);
}

// Square root without libm.  The bit-trick guess is within a few percent; Newton converges fast.
static float bc_sqrtf(float x) {
    const uint32_t xb = f32_bits(x);
    const uint32_t ax = xb & 0x7FFFFFFFu;
    if (ax == 0) return x;
    if ((xb >> 31) != 0) return bits_f32(0x7FC00000u);
    if (ax >= 0x7F800000u) return x;
    const double d = (double)x;
    uint64_t b;
    memcpy(&b, &d, sizeof b);
    b = (b >> 1) + 0x1FF8000000000000ULL;
    double y;
    memcpy(&y, &b, sizeof y);
    for (int i = 0; i < 5; i++) y = 0.5 * (y + d / y);
    return (float)y;
}

// exp(x) without libm.  Range reduction to [-ln2/2, ln2/2], 14-term Taylor in double, then scale.
static float bc_expf(float xf) {
    const uint32_t xb = f32_bits(xf);
    const uint32_t ax = xb & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return xf; // NaN
    if (ax == 0x7F800000u) return (xb >> 31) ? 0.0f : xf;
    if (xf > 700.0f) return bits_f32(0x7F800000u);
    if (xf < -700.0f) return 0.0f;
    const double x = (double)xf;
    const double t = x * 1.442695040888963407359924681001892137;
    const long long k = (long long)(t >= 0.0 ? t + 0.5 : t - 0.5);
    const double r = x - (double)k * 0.693147180559945309417232121458176568;
    double y = 1.0;
    double term = 1.0;
    for (int i = 1; i <= 14; i++) {
        term *= r / (double)i;
        y += term;
    }
    const uint64_t pb = (uint64_t)(k + 1023) << 52;
    double p2;
    memcpy(&p2, &pb, sizeof p2);
    const double res = y * p2;
    if (res > (double)FLT_MAX) return bits_f32(0x7F800000u);
    if (res < (double)-FLT_MAX) return bits_f32(0xFF800000u);
    return (float)res;
}

// rintf under the default round-to-nearest-even mode, for |x| below 2^23 (the rope range).
static float bc_rintf(float x) {
    if (!(x > -8388608.0f && x < 8388608.0f)) return x;
    const int64_t n = (int64_t)x;
    const float fn = (float)n;
    const float frac = x - fn;
    int64_t r = n;
    if (frac >= 0.5f) {
        if (frac > 0.5f || (n & 1) != 0) r = n + 1;
    } else if (frac <= -0.5f) {
        if (frac < -0.5f || (n & 1) != 0) r = n - 1;
    }
    if (r == 0 && (f32_bits(x) >> 31) != 0) return bits_f32(0x80000000u);
    return (float)r;
}

static inline float bc_fmul(float a, float b) {
    volatile float r = a * b;
    return r;
}

static inline float bc_fadd(float a, float b) {
    volatile float r = a + b;
    return r;
}

static inline float bc_fsub(float a, float b) {
    volatile float r = a - b;
    return r;
}

// Exact fused multiply-add where the target has it; otherwise double emulation (float*float is exact
// in double, and double-to-float double rounding only differs on values far below float precision).
static inline float bc_fmaf(float a, float b, float c) {
#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA) || defined(__FMA__)
    return __builtin_fmaf(a, b, c);
#else
    volatile double p = (double)a * (double)b;
    volatile double s = p + (double)c;
    return (float)s;
#endif
}

// NumPy 2.3 / ops.cu float32 cos and sin (Cody-Waite reduction followed by short polynomials).
static void bc_np_cos_sin(float x, float *out_c, float *out_s) {
    const float q = bc_rintf(bc_fmul(x, 0x1.45f306p-1f));
    float r = bc_fmaf(q, -0x1.921fb0p+00f, x);
    r = bc_fmaf(q, -0x1.5110b4p-22f, r);
    r = bc_fmaf(q, -0x1.846988p-48f, r);
    const float r2 = bc_fmul(r, r);
    float cp = bc_fmaf(0x1.98e616p-16f, r2, -0x1.6c06dcp-10f);
    cp = bc_fmaf(cp, r2, 0x1.55553cp-05f);
    cp = bc_fmaf(cp, r2, -0x1.000000p-01f);
    cp = bc_fmaf(cp, r2, 0x1.000000p+00f);
    float sp = bc_fmaf(0x1.7d3bbcp-19f, r2, -0x1.a06bbap-13f);
    sp = bc_fmaf(sp, r2, 0x1.11119ap-07f);
    sp = bc_fmaf(sp, r2, -0x1.555556p-03f);
    sp = bc_fmul(sp, r2);
    sp = bc_fmaf(sp, r, r);
    const int iq = (int)q;
    const int ic = iq + 1;
    float s = (iq & 1) == 0 ? sp : cp;
    float c = (ic & 1) == 0 ? sp : cp;
    if ((iq & 2) == 2) s = -s;
    if ((ic & 2) == 2) c = -c;
    *out_c = c;
    *out_s = s;
}

static void bc_rot_pair(float a, float b, float f, uint32_t pos, float *out0, float *out1) {
    float c, s;
    bc_np_cos_sin(bc_fmul((float)pos, f), &c, &s);
    *out0 = bc_fsub(bc_fmul(a, c), bc_fmul(b, s));
    *out1 = bc_fadd(bc_fmul(a, s), bc_fmul(b, c));
}

// ---------------------------------------------------------------------------------------------------
// GGML block decoders, ported from kernels/cuda/common.cuh.

static inline void codes_u8(uint32_t c, float *out) {
    for (uint32_t i = 0; i < 4; i++) out[i] = (float)((c >> (8 * i)) & 255u);
}

static void dec_q4_0_8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
    const uint8_t *b = row + (size_t)(k / 32) * 18, *q = b + 2 + 8 * (part & 1);
    const uint32_t shift = 4 * (part / 2);
    const float d = f16_to_f32(rd_u16_le(b));
    codes_u8((rd_u32_le(q) >> shift) & 0x0F0F0F0Fu, out);
    codes_u8((rd_u32_le(q + 4) >> shift) & 0x0F0F0F0Fu, out + 4);
    for (uint32_t i = 0; i < 8; i++) out[i] = (out[i] - 8.0f) * d;
}

static void dec_q4_1_8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
    const uint8_t *b = row + (size_t)(k / 32) * 20, *q = b + 4 + 8 * (part & 1);
    const uint32_t shift = 4 * (part / 2);
    const float d = f16_to_f32(rd_u16_le(b)), m = f16_to_f32(rd_u16_le(b + 2));
    codes_u8((rd_u32_le(q) >> shift) & 0x0F0F0F0Fu, out);
    codes_u8((rd_u32_le(q + 4) >> shift) & 0x0F0F0F0Fu, out + 4);
    for (uint32_t i = 0; i < 8; i++) out[i] = out[i] * d + m;
}

static void dec_q4_K_8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
    const uint8_t *b = row + (size_t)(k / 256) * 144, *sc = b + 4;
    const uint32_t j = (k % 256) / 32, shift = 4 * (j & 1);
    const uint32_t ls = j < 4 ? (uint32_t)(sc[j] & 63u)
                              : (uint32_t)(sc[j + 4] & 15u) | ((uint32_t)(sc[j - 4] >> 6) << 4);
    const uint32_t lm = j < 4 ? (uint32_t)(sc[j + 4] & 63u)
                              : ((uint32_t)(sc[j + 4] >> 4) | ((uint32_t)(sc[j] >> 6) << 4));
    const float d = f16_to_f32(rd_u16_le(b)) * (float)ls;
    const float m = f16_to_f32(rd_u16_le(b + 2)) * (float)lm;
    const uint8_t *q = b + 16 + 32 * (j / 2) + 8 * part;
    codes_u8((rd_u32_le(q) >> shift) & 0x0F0F0F0Fu, out);
    codes_u8((rd_u32_le(q + 4) >> shift) & 0x0F0F0F0Fu, out + 4);
    for (uint32_t i = 0; i < 8; i++) out[i] = out[i] * d - m;
}

static void dec_q6_K_8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
    const uint8_t *b = row + (size_t)(k / 256) * 210;
    const uint32_t h = (k % 256) / 128, s = (k % 128) / 32;
    const uint32_t lshift = 4 * (s / 2), hshift = 2 * s;
    const uint8_t *lo = b + 64 * h + 32 * (s & 1) + 8 * part, *hi = b + 128 + 32 * h + 8 * part;
    const float d = f16_to_f32(rd_u16_le(b + 208)) * (float)s8(b[192 + 8 * h + 2 * s + part / 2]);
    for (uint32_t i = 0; i < 2; i++) {
        const uint32_t l = rd_u32_le(lo + 4 * i) >> lshift;
        const uint32_t u = rd_u32_le(hi + 4 * i) >> hshift;
        codes_u8((l & 0x0F0F0F0Fu) | ((u & 0x03030303u) << 4), out + 4 * i);
    }
    for (uint32_t i = 0; i < 8; i++) out[i] = (out[i] - 32.0f) * d;
}

static void dec_q8_0_8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
    const uint8_t *b = row + (size_t)(k / 32) * 34;
    const float d = f16_to_f32(rd_u16_le(b));
    const uint32_t q0 = rd_u32_le(b + 2 + 8 * part), q1 = rd_u32_le(b + 6 + 8 * part);
    for (uint32_t i = 0; i < 4; i++) {
        out[i] = (float)s8((uint8_t)(q0 >> (8 * i))) * d;
        out[4 + i] = (float)s8((uint8_t)(q1 >> (8 * i))) * d;
    }
}

static void dec_f16_8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
    const uint8_t *p = row + 2 * (size_t)(k + 8 * part);
    for (uint32_t i = 0; i < 8; i++) out[i] = f16_to_f32(rd_u16_le(p + 2 * i));
}

static void dec_bf16_8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
    const uint8_t *p = row + 2 * (size_t)(k + 8 * part);
    for (uint32_t i = 0; i < 8; i++) {
        out[i] = bits_f32((uint32_t)rd_u16_le(p + 2 * i) << 16);
    }
}

typedef enum {
    QT_NONE = 0,
    QT_Q4_0,
    QT_Q4_1,
    QT_Q4_K,
    QT_Q6_K,
    QT_Q8_0,
    QT_F16,
    QT_BF16
} bc_qtype;

static void decode8(bc_qtype qt, const uint8_t *row, uint32_t k, uint32_t part, float *out) {
    switch (qt) {
        case QT_Q4_0: dec_q4_0_8(row, k, part, out); break;
        case QT_Q4_1: dec_q4_1_8(row, k, part, out); break;
        case QT_Q4_K: dec_q4_K_8(row, k, part, out); break;
        case QT_Q6_K: dec_q6_K_8(row, k, part, out); break;
        case QT_Q8_0: dec_q8_0_8(row, k, part, out); break;
        case QT_F16: dec_f16_8(row, k, part, out); break;
        case QT_BF16: dec_bf16_8(row, k, part, out); break;
        default:
            for (uint32_t i = 0; i < 8; i++) out[i] = 0.0f;
            break;
    }
}

// Decodes one full weight row to float.  `out` must be float-aligned.
static void decode_weight_row(bc_qtype qt, const uint8_t *row, uint32_t n_in, float *out) {
    if (qt == QT_F16) {
        for (size_t j = 0; j < (size_t)n_in; j++) out[j] = f16_to_f32(rd_u16_le(row + 2 * j));
        return;
    }
    if (qt == QT_BF16) {
        for (size_t j = 0; j < (size_t)n_in; j++) {
            out[j] = bits_f32((uint32_t)rd_u16_le(row + 2 * j) << 16);
        }
        return;
    }
    for (size_t k = 0; k < (size_t)n_in; k += 32) {
        for (uint32_t part = 0; part < 4; part++) {
            float v[8];
            decode8(qt, row, (uint32_t)k, part, v);
            const size_t base = k + (size_t)8 * part;
            for (size_t i = 0; i < 8 && base + i < (size_t)n_in; i++) out[base + i] = v[i];
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// Handles and refcounts

enum { BC_ENC_SLOTS = 31, BC_ENC_WORDS = 1024 };
enum { BC_DEV = 0xB1D0, BC_QUEUE, BC_BUF, BC_LIB, BC_PIPE, BC_CB, BC_ENC };

typedef enum {
    KK_INVALID = 0,
    KK_EMBED,
    KK_RMS_NORM,
    KK_ADD_RMS_NORM,
    KK_ROPE_Q,
    KK_KV_STORE,
    KK_SWIGLU,
    KK_ADD,
    KK_ARGMAX,
    KK_MUL_MM_DEC,
    KK_MUL_MM_PRE,
    KK_ATTN_PREFIX,
    KK_ATTN_TAIL,
    KK_ATTN_PREFILL,
    KK_ATTN_MERGE,
    KK_LFM3_CONV,
    KK_LFM3_GATE,
    KK_LFM3_ATTN,
    KK_D1_ATTN,
    KK_D1_LOGITS,
    KK_DORY2_ADALN,
    KK_DORY2_ELEM,
    KK_DORY2_GDP_CONV,
    KK_DORY2_GDP_RECUR,
    KK_DORY2_GROUP_RMSNORM,
    KK_DORY2_KV_STORE,
    KK_DORY2_KV_STORE_Q8,
    KK_DORY2_ATTN_Q8,
    KK_DORY2_KV_STORE_T3,
    KK_DORY2_ATTN_T3,
    KK_DORY2_ATTN_AGENTS
} bc_kkind;

typedef struct bc_dev bc_dev;
typedef struct bc_queue bc_queue;
typedef struct bc_buf bc_buf;
typedef struct bc_lib bc_lib;
typedef struct bc_pipe bc_pipe;
typedef struct bc_cb bc_cb;
typedef struct bc_enc bc_enc;

struct bc_dev {
    uint32_t kind;
    atomic_uint refs;
    _Atomic uint64_t allocated;
};

struct bc_queue {
    uint32_t kind;
    atomic_uint refs;
    bc_dev *dev;
};

struct bc_buf {
    uint32_t kind;
    atomic_uint refs;
    bc_dev *dev;
    uint8_t *ptr;
    uint64_t len;
    int mapped;
};

struct bc_lib {
    uint32_t kind;
    atomic_uint refs;
    bc_dev *dev;
};

typedef struct {
    uint32_t bytes; // 0 when not bound
    int is_words;
    bc_buf *buf;
    uint64_t off;
    uint32_t words[BC_ENC_WORDS];
} bc_slot;

struct bc_pipe {
    uint32_t kind;
    atomic_uint refs;
    bc_lib *lib;
    bc_kkind kk;
    bc_qtype qtype;
    uint32_t consts[5];
    uint32_t n_args;
    uint32_t words_mask;
    uint32_t req_tx, req_ty, req_tz;
    uint32_t max_threads;
    uint32_t shared_bytes;
    uint32_t arg_bytes[BC_ENC_SLOTS];
    uint32_t mm_rows;
    uint32_t attn_b, attn_r, attn_d;
    int split;
};

struct bc_cb {
    uint32_t kind;
    atomic_uint refs;
    bc_queue *queue;
    uint64_t t0, t1;
    int started;
};

struct bc_enc {
    uint32_t kind;
    bc_cb *cb;
    bc_pipe *pipe;
    uint32_t shared_bytes;
    bc_slot slots[BC_ENC_SLOTS];
};

static void *bc_get(uint64_t h, uint32_t kind) {
    void *p = (void *)(uintptr_t)h;
    return p && *(uint32_t *)p == kind ? p : NULL;
}

static uint64_t bc_handle(void *p) { return (uint64_t)(uintptr_t)p; }

static bc_dev *bc_dev_ref(bc_dev *d) {
    atomic_fetch_add_explicit(&d->refs, 1, memory_order_relaxed);
    return d;
}

static void bc_dev_unref(bc_dev *d) {
    if (!d) return;
    if (atomic_fetch_sub_explicit(&d->refs, 1, memory_order_acq_rel) == 1) free(d);
}

static bc_queue *bc_queue_ref(bc_queue *q) {
    atomic_fetch_add_explicit(&q->refs, 1, memory_order_relaxed);
    return q;
}

static void bc_queue_unref(bc_queue *q) {
    if (!q) return;
    if (atomic_fetch_sub_explicit(&q->refs, 1, memory_order_acq_rel) == 1) {
        bc_dev_unref(q->dev);
        free(q);
    }
}

static bc_buf *bc_buf_ref(bc_buf *b) {
    atomic_fetch_add_explicit(&b->refs, 1, memory_order_relaxed);
    return b;
}

static void bc_buf_unref(bc_buf *b) {
    if (!b) return;
    if (atomic_fetch_sub_explicit(&b->refs, 1, memory_order_acq_rel) == 1) {
        if (b->mapped) {
            munmap(b->ptr, (size_t)b->len);
        } else {
            free(b->ptr);
        }
        atomic_fetch_sub_explicit(&b->dev->allocated, b->len, memory_order_relaxed);
        bc_dev_unref(b->dev);
        free(b);
    }
}

static bc_lib *bc_lib_ref(bc_lib *l) {
    atomic_fetch_add_explicit(&l->refs, 1, memory_order_relaxed);
    return l;
}

static void bc_lib_unref(bc_lib *l) {
    if (!l) return;
    if (atomic_fetch_sub_explicit(&l->refs, 1, memory_order_acq_rel) == 1) {
        bc_dev_unref(l->dev);
        free(l);
    }
}

static bc_pipe *bc_pipe_ref(bc_pipe *p) {
    atomic_fetch_add_explicit(&p->refs, 1, memory_order_relaxed);
    return p;
}

static void bc_pipe_unref(bc_pipe *p) {
    if (!p) return;
    if (atomic_fetch_sub_explicit(&p->refs, 1, memory_order_acq_rel) == 1) {
        bc_lib_unref(p->lib);
        free(p);
    }
}

static bc_cb *bc_cb_ref(bc_cb *c) {
    atomic_fetch_add_explicit(&c->refs, 1, memory_order_relaxed);
    return c;
}

static void bc_cb_unref(bc_cb *c) {
    if (!c) return;
    if (atomic_fetch_sub_explicit(&c->refs, 1, memory_order_acq_rel) == 1) {
        bc_queue_unref(c->queue);
        free(c);
    }
}

static void bc_slot_clear(bc_slot *s) {
    bc_buf_unref(s->buf);
    s->buf = NULL;
    s->off = 0;
    s->bytes = 0;
    s->is_words = 0;
}

static void bc_enc_free(bc_enc *e) {
    if (!e) return;
    for (uint32_t i = 0; i < BC_ENC_SLOTS; i++) bc_slot_clear(&e->slots[i]);
    bc_pipe_unref(e->pipe);
    bc_cb_unref(e->cb);
    free(e);
}

// ---------------------------------------------------------------------------------------------------
// Device, buffers and filesystem

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    const size_t n = strlen(bc_err);
    const size_t take = n < len ? n : len;
    if (buf && take) memcpy(buf, bc_err, take);
    return (uint64_t)take;
}

int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    bc_clear_error();
    if (!out_dev || !out_queue) return bc_fail("missing output pointer");
    bc_dev *d = calloc(1, sizeof *d);
    if (!d) return bc_fail("out of memory");
    bc_queue *q = calloc(1, sizeof *q);
    if (!q) {
        free(d);
        return bc_fail("out of memory");
    }
    d->kind = BC_DEV;
    atomic_init(&d->refs, 1);
    atomic_init(&d->allocated, 0);
    q->kind = BC_QUEUE;
    atomic_init(&q->refs, 1);
    q->dev = bc_dev_ref(d);
    *out_dev = bc_handle(d);
    *out_queue = bc_handle(q);
    return 0;
}

uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return 0;
    switch (what) {
        case 0: return (uint64_t)1 << 40;
        case 1: return (uint64_t)1 << 40;
        case 2: return atomic_load_explicit(&d->allocated, memory_order_relaxed);
        case 3: return 0;
        case 5: return (uint64_t)getpagesize();
        default: return 0;
    }
}

static int32_t bc_alloc_buffer(bc_dev *d, uint64_t len, bc_buf **out) {
    if (sizeof(size_t) < sizeof(uint64_t) && len > (uint64_t)SIZE_MAX) return bc_fail("buffer too large");
    uint8_t *p = calloc(1, len ? (size_t)len : 1);
    if (!p) return bc_fail("out of memory");
    bc_buf *b = calloc(1, sizeof *b);
    if (!b) {
        free(p);
        return bc_fail("out of memory");
    }
    b->kind = BC_BUF;
    atomic_init(&b->refs, 1);
    b->dev = bc_dev_ref(d);
    b->ptr = p;
    b->len = len;
    b->mapped = 0;
    atomic_fetch_add_explicit(&d->allocated, len, memory_order_relaxed);
    *out = b;
    return 0;
}

int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    bc_clear_error();
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    if (!path || !out_buf || !out_file_len) return bc_fail("missing argument");
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len);
    p[path_len] = 0;
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bc_fail(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return bc_fail("cannot stat model file");
    }
    const size_t page = (size_t)getpagesize();
    const uint64_t fsize = (uint64_t)st.st_size;
    if (fsize > (uint64_t)SIZE_MAX - (uint64_t)(page - 1)) {
        close(fd);
        return bc_fail("file too large");
    }
    const size_t map_len = (size_t)((fsize + (uint64_t)(page - 1)) & ~(uint64_t)(page - 1));
    void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
    const int map_errno = errno;
    close(fd);
    if (m == MAP_FAILED) return bc_fail(strerror(map_errno));
    bc_buf *b = calloc(1, sizeof *b);
    if (!b) {
        munmap(m, map_len);
        return bc_fail("out of memory");
    }
    b->kind = BC_BUF;
    atomic_init(&b->refs, 1);
    b->dev = bc_dev_ref(d);
    b->ptr = (uint8_t *)m;
    b->len = (uint64_t)map_len;
    b->mapped = 1;
    atomic_fetch_add_explicit(&d->allocated, b->len, memory_order_relaxed);
    *out_buf = bc_handle(b);
    *out_file_len = fsize;
    return 0;
}

int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    bc_clear_error();
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    if (!out_buf) return bc_fail("missing output pointer");
    // A new Metal buffer holds zeros, and callers rely on it.
    bc_buf *b = NULL;
    if (bc_alloc_buffer(d, len, &b) != 0) return -1;
    *out_buf = bc_handle(b);
    return 0;
}

int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    bc_clear_error();
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer write without a buffer");
    if (off > b->len || (uint64_t)len > b->len - off) return bc_fail("buffer write out of range");
    if (b->mapped) return bc_fail("a mapped file is read-only");
    if (len == 0) return 0;
    if (!src) return bc_fail("missing source pointer");
    memcpy(b->ptr + off, src, len);
    return 0;
}

int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    bc_clear_error();
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer read without a buffer");
    if (off > b->len || (uint64_t)len > b->len - off) return bc_fail("buffer read out of range");
    if (len == 0) return 0;
    if (!dst) return bc_fail("missing destination pointer");
    memcpy(dst, b->ptr + off, len);
    return 0;
}

int32_t bc_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    bc_clear_error();
    bc_buf *d = bc_get(dst, BC_BUF), *s = bc_get(src, BC_BUF);
    if (!d || !s) return bc_fail("buffer copy without a buffer");
    if (doff > d->len || len > d->len - doff) return bc_fail("buffer copy out of range of the destination");
    if (soff > s->len || len > s->len - soff) return bc_fail("buffer copy out of range of the source");
    if (d->mapped) return bc_fail("a mapped file is read-only");
    if (len == 0 || (d == s && doff == soff)) return 0;
    memmove(d->ptr + doff, s->ptr + soff, (size_t)len);
    return 0;
}

int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    bc_clear_error();
    if (!path || !out_bytes) return bc_fail("missing argument");
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len);
    p[path_len] = 0;
    struct statvfs v;
    if (statvfs(p, &v) != 0) return bc_fail(strerror(errno));
    *out_bytes = (uint64_t)v.f_bavail * (uint64_t)v.f_frsize;
    return 0;
}

// ---------------------------------------------------------------------------------------------------
// Kernel contracts and pipelines

static void contract_begin(bc_pipe *p, bc_kkind kk, uint32_t n_args, uint32_t words_mask,
                           uint32_t req_tx, uint32_t max_threads) {
    p->kk = kk;
    p->n_args = n_args;
    p->words_mask = words_mask;
    p->req_tx = req_tx;
    p->req_ty = 1;
    p->req_tz = 1;
    p->max_threads = max_threads;
    for (uint32_t i = 0; i < n_args; i++) p->arg_bytes[i] = 8;
}

static int parse_qtype_exact(const char *s, bc_qtype *qt) {
    if (strcmp(s, "q4_0") == 0) { *qt = QT_Q4_0; return 1; }
    if (strcmp(s, "q4_1") == 0) { *qt = QT_Q4_1; return 1; }
    if (strcmp(s, "q4_K") == 0) { *qt = QT_Q4_K; return 1; }
    if (strcmp(s, "q6_K") == 0) { *qt = QT_Q6_K; return 1; }
    if (strcmp(s, "q8_0") == 0) { *qt = QT_Q8_0; return 1; }
    if (strcmp(s, "f16") == 0) { *qt = QT_F16; return 1; }
    if (strcmp(s, "bf16") == 0) { *qt = QT_BF16; return 1; }
    return 0;
}

static int parse_qtype_prefix(const char *s, size_t *used, bc_qtype *qt) {
    static const char *const names[] = {"q4_0", "q4_1", "q4_K", "q6_K", "q8_0", "f16", "bf16"};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        const size_t n = strlen(names[i]);
        if (strncmp(s, names[i], n) == 0 && (s[n] == '\0' || s[n] == '_')) {
            if (strcmp(names[i], "q4_0") == 0) *qt = QT_Q4_0;
            else if (strcmp(names[i], "q4_1") == 0) *qt = QT_Q4_1;
            else if (strcmp(names[i], "q4_K") == 0) *qt = QT_Q4_K;
            else if (strcmp(names[i], "q6_K") == 0) *qt = QT_Q6_K;
            else if (strcmp(names[i], "q8_0") == 0) *qt = QT_Q8_0;
            else if (strcmp(names[i], "f16") == 0) *qt = QT_F16;
            else *qt = QT_BF16;
            *used = n;
            return 1;
        }
    }
    return 0;
}

static int bc_kernel_contract(const char *s, const uint32_t consts[5], bc_pipe *p) {
    static const uint32_t rvals[] = {2, 3, 4, 8};
    static const uint32_t dvals[] = {64, 128};
    static const uint32_t p_bvals[] = {1, 8};
    static const uint32_t t_bvals[] = {1, 8, 16};
    char name[128];

    if (strcmp(s, "rms_norm") == 0) {
        contract_begin(p, KK_RMS_NORM, 4, 1u << 3, 256, 256);
        p->arg_bytes[3] = 12;
        return 1;
    }
    if (strcmp(s, "add_rms_norm") == 0) {
        contract_begin(p, KK_ADD_RMS_NORM, 5, 1u << 4, 256, 256);
        p->arg_bytes[4] = 12;
        return 1;
    }
    if (strcmp(s, "rope_q") == 0 || strcmp(s, "rope_q_split") == 0) {
        contract_begin(p, KK_ROPE_Q, 5, 1u << 4, 64, 64);
        p->arg_bytes[4] = 16;
        p->split = strcmp(s, "rope_q_split") == 0;
        return 1;
    }
    if (strcmp(s, "kv_store") == 0 || strcmp(s, "kv_store_split") == 0) {
        contract_begin(p, KK_KV_STORE, 8, 1u << 7, 64, 64);
        p->arg_bytes[7] = 16;
        p->split = strcmp(s, "kv_store_split") == 0;
        return 1;
    }
    if (strcmp(s, "swiglu") == 0) {
        contract_begin(p, KK_SWIGLU, 4, 1u << 3, 256, 256);
        p->arg_bytes[3] = 12;
        return 1;
    }
    if (strcmp(s, "add") == 0) {
        contract_begin(p, KK_ADD, 4, 1u << 3, 256, 256);
        p->arg_bytes[3] = 12;
        return 1;
    }
    if (strcmp(s, "lfm3_conv") == 0) {
        contract_begin(p, KK_LFM3_CONV, 5, 1u << 4, 0, 1024);
        p->arg_bytes[4] = 16;
        return 1;
    }
    if (strcmp(s, "lfm3_gate") == 0) {
        contract_begin(p, KK_LFM3_GATE, 4, 1u << 3, 0, 1024);
        p->arg_bytes[3] = 16;
        return 1;
    }
    if (strcmp(s, "lfm3_attn") == 0 || strcmp(s, "lfm3_attn_dec") == 0) {
        contract_begin(p, KK_LFM3_ATTN, 5, 1u << 4, 0, 1024);
        p->arg_bytes[4] = 32;
        return 1;
    }
    if (strcmp(s, "d1_attn") == 0) {
        contract_begin(p, KK_D1_ATTN, 6, 1u << 5, 0, 1024);
        p->arg_bytes[5] = 32;
        return 1;
    }
    if (strcmp(s, "d1_logits") == 0) {
        contract_begin(p, KK_D1_LOGITS, 5, 1u << 4, 0, 1024);
        p->arg_bytes[4] = 20;
        return 1;
    }
    if (strcmp(s, "dory2_adaln") == 0) {
        contract_begin(p, KK_DORY2_ADALN, 8, 1u << 7, 256, 256);
        p->arg_bytes[7] = 16;
        return 1;
    }
    if (strcmp(s, "dory2_elem") == 0) {
        contract_begin(p, KK_DORY2_ELEM, 7, 1u << 6, 256, 256);
        p->arg_bytes[6] = 16;
        return 1;
    }
    if (strcmp(s, "dory2_gdp_conv") == 0) {
        contract_begin(p, KK_DORY2_GDP_CONV, 7, 1u << 6, 256, 256);
        p->arg_bytes[6] = 16;
        return 1;
    }
    if (strcmp(s, "dory2_gdp_recur") == 0) {
        contract_begin(p, KK_DORY2_GDP_RECUR, 9, 1u << 8, 128, 128);
        p->arg_bytes[8] = 24;
        return 1;
    }
    if (strcmp(s, "dory2_group_rmsnorm") == 0) {
        contract_begin(p, KK_DORY2_GROUP_RMSNORM, 4, 1u << 3, 256, 256);
        p->arg_bytes[3] = 16;
        return 1;
    }
    if (strcmp(s, "dory2_kv_store") == 0) {
        contract_begin(p, KK_DORY2_KV_STORE, 6, 1u << 5, 64, 64);
        p->arg_bytes[5] = 16;
        return 1;
    }
    if (strcmp(s, "dory2_kv_store_q8") == 0) {
        contract_begin(p, KK_DORY2_KV_STORE_Q8, 6, 1u << 5, 128, 128);
        p->arg_bytes[5] = 16;
        return 1;
    }
    if (strcmp(s, "dory2_attn_q8") == 0) {
        contract_begin(p, KK_DORY2_ATTN_Q8, 6, 1u << 5, 256, 256);
        p->arg_bytes[5] = 24;
        return 1;
    }
    if (strcmp(s, "dory2_kv_store_t3") == 0) {
        contract_begin(p, KK_DORY2_KV_STORE_T3, 9, 1u << 8, 128, 128);
        p->arg_bytes[8] = 16;
        return 1;
    }
    if (strcmp(s, "dory2_attn_t3") == 0 || strcmp(s, "dory2_attn_t3_pre") == 0) {
        contract_begin(p, KK_DORY2_ATTN_T3, 9, 1u << 8, 256, 256);
        p->arg_bytes[8] = 28;
        return 1;
    }
    if (strcmp(s, "dory2_attn_agents") == 0) {
        contract_begin(p, KK_DORY2_ATTN_AGENTS, 8, 1u << 7, 256, 256);
        p->arg_bytes[7] = 28;
        return 1;
    }
    if (strcmp(s, "argmax") == 0) {
        contract_begin(p, KK_ARGMAX, 3, 1u << 2, 1024, 1024);
        p->arg_bytes[2] = 12;
        return 1;
    }
    if (strcmp(s, "attn_merge") == 0) {
        if (consts[3] < 4) return 0;
        contract_begin(p, KK_ATTN_MERGE, 4, 1u << 3, consts[3] / 4, 1024);
        p->arg_bytes[3] = 32;
        return 1;
    }
    if (strncmp(s, "mul_mm_pre_", 11) == 0) {
        bc_qtype qt;
        if (!parse_qtype_exact(s + 11, &qt)) return 0;
        contract_begin(p, KK_MUL_MM_PRE, 4, 1u << 3, 256, 256);
        p->arg_bytes[3] = 16;
        p->qtype = qt;
        p->shared_bytes = 16384;
        return 1;
    }
    if (strncmp(s, "mul_mm_dec_", 11) == 0) {
        bc_qtype qt;
        size_t used = 0;
        if (!parse_qtype_prefix(s + 11, &used, &qt)) return 0;
        const char *rs = s + 11 + used;
        if (*rs != '_' || rs[1] != 'r') return 0;
        rs += 2;
        uint32_t rows;
        if (strcmp(rs, "1") == 0) rows = 1;
        else if (strcmp(rs, "8") == 0) rows = 8;
        else if (strcmp(rs, "16") == 0) rows = 16;
        else return 0;
        const uint32_t tx = rows == 1 ? 128u : rows == 16 ? 256u
                                                           : ((qt == QT_Q4_0 || qt == QT_Q4_1) ? 512u : 256u);
        contract_begin(p, KK_MUL_MM_DEC, 4, 1u << 3, tx, tx);
        p->arg_bytes[3] = 16;
        p->qtype = qt;
        p->mm_rows = rows;
        return 1;
    }
    if (strncmp(s, "embed_", 6) == 0) {
        bc_qtype qt;
        if (!parse_qtype_exact(s + 6, &qt)) return 0;
        contract_begin(p, KK_EMBED, 4, 1u << 3, 256, 256);
        p->arg_bytes[3] = 12;
        p->qtype = qt;
        return 1;
    }
    for (size_t bi = 0; bi < sizeof p_bvals / sizeof p_bvals[0]; bi++) {
        for (size_t ri = 0; ri < sizeof rvals / sizeof rvals[0]; ri++) {
            for (size_t di = 0; di < sizeof dvals / sizeof dvals[0]; di++) {
                snprintf(name, sizeof name, "attn_prefix_b%u_r%u_d%u",
                         p_bvals[bi], rvals[ri], dvals[di]);
                if (strcmp(s, name) == 0) {
                    if (consts[3] == 0) return 0;
                    contract_begin(p, KK_ATTN_PREFIX, 6, 1u << 5, consts[3], consts[3]);
                    p->arg_bytes[5] = 32;
                    p->attn_b = p_bvals[bi];
                    p->attn_r = rvals[ri];
                    p->attn_d = dvals[di];
                    return 1;
                }
            }
        }
    }
    for (size_t bi = 0; bi < sizeof t_bvals / sizeof t_bvals[0]; bi++) {
        for (size_t ri = 0; ri < sizeof rvals / sizeof rvals[0]; ri++) {
            for (size_t di = 0; di < sizeof dvals / sizeof dvals[0]; di++) {
                snprintf(name, sizeof name, "attn_tail_b%u_r%u_d%u",
                         t_bvals[bi], rvals[ri], dvals[di]);
                if (strcmp(s, name) == 0) {
                    contract_begin(p, KK_ATTN_TAIL, 7, 1u << 5, 128, 128);
                    p->arg_bytes[5] = 32;
                    p->attn_b = t_bvals[bi];
                    p->attn_r = rvals[ri];
                    p->attn_d = dvals[di];
                    return 1;
                }
            }
        }
    }
    for (size_t ri = 0; ri < sizeof rvals / sizeof rvals[0]; ri++) {
        for (size_t di = 0; di < sizeof dvals / sizeof dvals[0]; di++) {
            snprintf(name, sizeof name, "attn_prefill_r%u_d%u", rvals[ri], dvals[di]);
            if (strcmp(s, name) == 0) {
                if (consts[3] == 0) return 0;
                contract_begin(p, KK_ATTN_PREFILL, 6, (1u << 4) | (1u << 5), consts[3], consts[3]);
                p->arg_bytes[4] = 32;
                p->arg_bytes[5] = 4;
                p->attn_b = 1;
                p->attn_r = rvals[ri];
                p->attn_d = dvals[di];
                return 1;
            }
        }
    }
    return 0;
}

int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) {
    bc_clear_error();
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    if (!out_lib) return bc_fail("missing output pointer");
    bc_lib *l = calloc(1, sizeof *l);
    if (!l) return bc_fail("out of memory");
    l->kind = BC_LIB;
    atomic_init(&l->refs, 1);
    l->dev = bc_dev_ref(d);
    *out_lib = bc_handle(l);
    return 0;
}

int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    bc_clear_error();
    bc_dev *d = bc_get(dev, BC_DEV);
    bc_lib *l = bc_get(lib, BC_LIB);
    if (!d || !l) return bc_fail("pipeline without a device or a library");
    if (!name || !out_pipe) return bc_fail("missing argument");
    char s[128];
    if (name_len >= sizeof s) return bc_fail("kernel name too long");
    memcpy(s, name, name_len);
    s[name_len] = 0;
    if (n_consts > 5) return bc_fail("a kernel takes at most 5 constants");
    uint32_t c_vals[5] = {0, 0, 0, 0, 0};
    if (n_consts) {
        if (!consts) return bc_fail("missing constants");
        memcpy(c_vals, consts, n_consts * sizeof(uint32_t));
    }
    bc_pipe *p = calloc(1, sizeof *p);
    if (!p) return bc_fail("out of memory");
    if (!bc_kernel_contract(s, c_vals, p)) {
        free(p);
        return bc_failf("no CPU kernel %s", s);
    }
    p->kind = BC_PIPE;
    atomic_init(&p->refs, 1);
    p->lib = bc_lib_ref(l);
    memcpy(p->consts, c_vals, sizeof c_vals);
    *out_pipe = bc_handle(p);
    return 0;
}

uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) {
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!p) return 0;
    return what == 0 ? p->max_threads : what == 1 ? 32u : p->shared_bytes;
}

int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    bc_clear_error();
    (void)dev;
    (void)queue;
    (void)bufs;
    (void)n;
    if (out_set) *out_set = 0;
    return 0;
}

// ---------------------------------------------------------------------------------------------------
// Command buffers and encoders

int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    bc_clear_error();
    bc_queue *q = bc_get(queue, BC_QUEUE);
    if (!q) return bc_fail("not a queue");
    if (!out_cb || !out_enc) return bc_fail("missing output pointer");
    bc_cb *c = calloc(1, sizeof *c);
    bc_enc *e = calloc(1, sizeof *e);
    if (!c || !e) {
        free(c);
        free(e);
        return bc_fail("out of memory");
    }
    c->kind = BC_CB;
    atomic_init(&c->refs, 1);
    c->queue = bc_queue_ref(q);
    c->t0 = bc_now_ns();
    c->t1 = c->t0;
    c->started = 0;
    e->kind = BC_ENC;
    e->cb = bc_cb_ref(c);
    *out_cb = bc_handle(c);
    *out_enc = bc_handle(e);
    return 0;
}

int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    bc_clear_error();
    bc_enc *e = bc_get(enc, BC_ENC);
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!e || !p) return bc_fail("bad pipeline binding");
    for (uint32_t i = 0; i < BC_ENC_SLOTS; i++) bc_slot_clear(&e->slots[i]);
    bc_pipe_unref(e->pipe);
    e->pipe = bc_pipe_ref(p);
    e->shared_bytes = 0;
    return 0;
}

int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    bc_clear_error();
    bc_enc *e = bc_get(enc, BC_ENC);
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!e || !b || off >= b->len || index >= BC_ENC_SLOTS) return bc_failf("bad buffer binding enc=%d buf=%d off=%llu len=%llu index=%u", !!e, !!b, (unsigned long long)off, b ? (unsigned long long)b->len : 0ull, index);
    bc_slot *s = &e->slots[index];
    bc_slot_clear(s);
    s->bytes = (uint32_t)sizeof(uint64_t);
    s->is_words = 0;
    s->buf = bc_buf_ref(b);
    s->off = off;
    return 0;
}

int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    bc_clear_error();
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || n == 0 || n > BC_ENC_WORDS || index >= BC_ENC_SLOTS || !src)
        return bc_fail("bad params binding");
    bc_slot *s = &e->slots[index];
    bc_slot_clear(s);
    s->bytes = (uint32_t)(n * sizeof(uint32_t));
    s->is_words = 1;
    memcpy(s->words, src, n * sizeof(uint32_t));
    return 0;
}

int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    bc_clear_error();
    if (bytes % 16 != 0) return bc_fail("threadgroup memory must be a multiple of 16");
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || index != 0 || bytes > UINT32_MAX) return bc_fail("bad threadgroup memory binding");
    e->shared_bytes = (uint32_t)bytes;
    return 0;
}

int32_t bc_enc_barrier(uint64_t enc) {
    bc_clear_error();
    return bc_get(enc, BC_ENC) ? 0 : bc_fail("not an encoder");
}

// ---------------------------------------------------------------------------------------------------
// Kernel implementations

static const uint8_t *slot_buf(const bc_enc *e, uint32_t i) {
    const bc_slot *s = &e->slots[i];
    return s->buf->ptr + s->off;
}

static uint8_t *slot_buf_mut(const bc_enc *e, uint32_t i) {
    const bc_slot *s = &e->slots[i];
    return s->buf->ptr + s->off;
}

static const uint32_t *slot_words(const bc_enc *e, uint32_t i) {
    return e->slots[i].words;
}

static int32_t k_embed(const bc_enc *e, const bc_pipe *p) {
    const uint32_t *vp = slot_words(e, 3);
    const uint32_t n = vp[0], rows = vp[1], row_bytes = vp[2];
    if (n == 0 || rows == 0) return 0;
    const uint8_t *tokens = slot_buf(e, 0);
    const uint8_t *w = slot_buf(e, 1);
    uint8_t *out = slot_buf_mut(e, 2);
    const int out_aligned = (((uintptr_t)out) & 3u) == 0;
    float *tmp = NULL;
    if (!out_aligned) {
        tmp = malloc((size_t)n * sizeof(float));
        if (!tmp) return bc_fail("out of memory");
    }
    for (uint64_t r = 0; r < (uint64_t)rows; r++) {
        const uint32_t tok = rd_u32_le(tokens + 4 * r);
        const uint8_t *wrow = w + (uint64_t)tok * (uint64_t)row_bytes;
        uint8_t *orow = out + (uint64_t)r * (uint64_t)n * 4;
        if (out_aligned) {
            decode_weight_row(p->qtype, wrow, n, (float *)(void *)orow);
        } else {
            decode_weight_row(p->qtype, wrow, n, tmp);
            for (uint64_t j = 0; j < (uint64_t)n; j++) wr_f32(orow + 4 * j, tmp[j]);
        }
    }
    free(tmp);
    return 0;
}

static int32_t k_rms_norm(const bc_enc *e, int add) {
    const uint32_t *np;
    const uint8_t *res = NULL;
    uint8_t *x, *out;
    const uint8_t *w;
    if (add) {
        x = slot_buf_mut(e, 0);
        res = slot_buf(e, 1);
        w = slot_buf(e, 2);
        out = slot_buf_mut(e, 3);
        np = slot_words(e, 4);
    } else {
        x = slot_buf_mut(e, 0);
        w = slot_buf(e, 1);
        out = slot_buf_mut(e, 2);
        np = slot_words(e, 3);
    }
    const uint32_t rows = np[0], n_embd = np[1];
    const float eps = bits_f32(np[2]);
    if (rows == 0 || n_embd == 0) return 0;
    for (uint64_t r = 0; r < (uint64_t)rows; r++) {
        const uint64_t base = r * (uint64_t)n_embd;
        float sum = 0.0f;
        if (add) {
            for (uint64_t i = 0; i < (uint64_t)n_embd; i++) {
                const float xv = rd_f32(x + 4 * (base + i));
                const float rv = rd_f32(res + 4 * (base + i));
                const float v = xv + rv;
                wr_f32(x + 4 * (base + i), v);
                sum += v * v;
            }
        } else {
            for (uint64_t i = 0; i < (uint64_t)n_embd; i++) {
                const float v = rd_f32(x + 4 * (base + i));
                sum += v * v;
            }
        }
        const float inv = 1.0f / bc_sqrtf(sum / (float)n_embd + eps);
        for (uint64_t i = 0; i < (uint64_t)n_embd; i++) {
            const float v = rd_f32(x + 4 * (base + i));
            const float g = rd_f32(w + 4 * i);
            wr_f32(out + 4 * (base + i), v * inv * g);
        }
    }
    return 0;
}

static int32_t k_rope_q(const bc_enc *e, const bc_pipe *p) {
    const uint32_t *rp = slot_words(e, 4);
    const uint32_t rows = rp[0], heads = rp[1], head_dim = rp[2];
    (void)rp[3];
    if (rows == 0 || heads == 0 || head_dim < 2) return 0;
    const uint32_t half_d = head_dim / 2;
    const uint8_t *qin = slot_buf(e, 0);
    uint8_t *qout = slot_buf_mut(e, 1);
    const uint8_t *inv = slot_buf(e, 2);
    const uint8_t *pos = slot_buf(e, 3);
    const uint32_t step = p->split ? half_d : 1u;
    for (uint64_t r = 0; r < (uint64_t)rows; r++) {
        const uint32_t rp_pos = rd_u32_le(pos + 4 * r);
        for (uint64_t h = 0; h < (uint64_t)heads; h++) {
            const uint64_t base = (r * (uint64_t)heads + h) * (uint64_t)head_dim;
            for (uint32_t i = 0; i < half_d; i++) {
                const uint64_t d = p->split ? (uint64_t)i : (uint64_t)2 * i;
                const uint64_t at = base + d;
                const float f = rd_f32(inv + 4 * (uint64_t)i);
                const float a = rd_f32(qin + 4 * at);
                const float b = rd_f32(qin + 4 * (at + step));
                float o0, o1;
                bc_rot_pair(a, b, f, rp_pos, &o0, &o1);
                wr_f32(qout + 4 * at, o0);
                wr_f32(qout + 4 * (at + step), o1);
            }
        }
    }
    return 0;
}

static int32_t k_kv_store(const bc_enc *e, const bc_pipe *p) {
    const uint32_t *rp = slot_words(e, 7);
    const uint32_t rows = rp[0], heads = rp[1], head_dim = rp[2], head_stride = rp[3];
    if (rows == 0 || heads == 0 || head_dim < 2) return 0;
    const uint32_t half_d = head_dim / 2;
    const uint8_t *k = slot_buf(e, 0), *v = slot_buf(e, 1);
    uint8_t *kc = slot_buf_mut(e, 2), *vc = slot_buf_mut(e, 3);
    const uint8_t *inv = slot_buf(e, 4);
    const uint8_t *pos = slot_buf(e, 5);
    const uint8_t *row_base = slot_buf(e, 6);
    const uint32_t step = p->split ? half_d : 1u;
    for (uint64_t r = 0; r < (uint64_t)rows; r++) {
        const uint32_t rp_pos = rd_u32_le(pos + 4 * r);
        const uint32_t rb = rd_u32_le(row_base + 4 * r);
        for (uint64_t g = 0; g < (uint64_t)heads; g++) {
            for (uint32_t i = 0; i < half_d; i++) {
                const uint64_t d = p->split ? (uint64_t)i : (uint64_t)2 * i;
                const uint64_t src = (r * (uint64_t)heads + g) * (uint64_t)head_dim + d;
                const float f = rd_f32(inv + 4 * (uint64_t)i);
                const float a = rd_f32(k + 4 * src);
                const float b = rd_f32(k + 4 * (src + step));
                float o0, o1;
                bc_rot_pair(a, b, f, rp_pos, &o0, &o1);
                const uint64_t dst = (uint64_t)rb + g * (uint64_t)head_stride + d;
                wr_u16_le(kc + 2 * dst, f32_to_f16(o0));
                wr_u16_le(kc + 2 * (dst + step), f32_to_f16(o1));
                wr_u16_le(vc + 2 * dst, f32_to_f16(rd_f32(v + 4 * src)));
                wr_u16_le(vc + 2 * (dst + step), f32_to_f16(rd_f32(v + 4 * (src + step))));
            }
        }
    }
    return 0;
}

static int32_t k_swiglu(const bc_enc *e) {
    const uint32_t *vp = slot_words(e, 3);
    const uint32_t n = vp[0];
    const uint8_t *gate = slot_buf(e, 0), *up = slot_buf(e, 1);
    uint8_t *out = slot_buf_mut(e, 2);
    for (uint64_t i = 0; i < (uint64_t)n; i++) {
        const float g = rd_f32(gate + 4 * i);
        const float u = rd_f32(up + 4 * i);
        const float v = (g / (1.0f + bc_expf(-g))) * u;
        wr_f32(out + 4 * i, v);
    }
    return 0;
}

static int32_t k_add(const bc_enc *e) {
    const uint32_t *vp = slot_words(e, 3);
    const uint32_t n = vp[0];
    const uint8_t *a = slot_buf(e, 0), *b = slot_buf(e, 1);
    uint8_t *out = slot_buf_mut(e, 2);
    for (uint64_t i = 0; i < (uint64_t)n; i++) {
        wr_f32(out + 4 * i, rd_f32(a + 4 * i) + rd_f32(b + 4 * i));
    }
    return 0;
}

static int32_t k_argmax(const bc_enc *e) {
    const uint32_t *vp = slot_words(e, 2);
    const uint32_t n = vp[0], rows = vp[1];
    const uint8_t *logits = slot_buf(e, 0);
    uint8_t *tokens = slot_buf_mut(e, 1);
    for (uint64_t r = 0; r < (uint64_t)rows; r++) {
        float best_v = -FLT_MAX;
        uint32_t best_i = 0xFFFFFFFFu;
        for (uint64_t i = 0; i < (uint64_t)n; i++) {
            const float v = rd_f32(logits + 4 * (r * (uint64_t)n + i));
            if (v > best_v || (v == best_v && (uint32_t)i < best_i)) {
                best_v = v;
                best_i = (uint32_t)i;
            }
        }
        wr_u32_le(tokens + 4 * r, best_i);
    }
    return 0;
}

static int32_t matmul_impl(const bc_enc *e, const bc_pipe *p, uint32_t n_in, uint32_t n_out,
                           uint32_t rows, uint32_t row_bytes) {
    if (n_out == 0 || rows == 0) return 0;
    uint8_t *y = slot_buf_mut(e, 2);
    if (n_in == 0) {
        for (uint64_t a = 0; a < (uint64_t)rows; a++) {
            for (uint64_t o = 0; o < (uint64_t)n_out; o++) {
                wr_f32(y + (a * (uint64_t)n_out + o) * 4, 0.0f);
            }
        }
        return 0;
    }
    if ((uint64_t)n_in > (uint64_t)SIZE_MAX / sizeof(float)) return bc_fail("matrix too large");
    const uint8_t *w = slot_buf(e, 0), *x = slot_buf(e, 1);
    float *wf = malloc((size_t)n_in * sizeof(float));
    if (!wf) return bc_fail("out of memory");
    for (uint64_t o = 0; o < (uint64_t)n_out; o++) {
        decode_weight_row(p->qtype, w + o * (uint64_t)row_bytes, n_in, wf);
        for (uint64_t a = 0; a < (uint64_t)rows; a++) {
            const uint8_t *xr = x + a * (uint64_t)n_in * 4;
            float sum = 0.0f;
            for (uint64_t k = 0; k < (uint64_t)n_in; k++) {
                sum += wf[k] * rd_f32(xr + 4 * k);
            }
            wr_f32(y + (a * (uint64_t)n_out + o) * 4, sum);
        }
    }
    free(wf);
    return 0;
}

static int32_t k_mul_mm_dec(const bc_enc *e, const bc_pipe *p) {
    const uint32_t *mp = slot_words(e, 3);
    return matmul_impl(e, p, mp[0], mp[1], p->mm_rows, mp[3]);
}

static int32_t k_mul_mm_pre(const bc_enc *e, const bc_pipe *p) {
    const uint32_t *mp = slot_words(e, 3);
    return matmul_impl(e, p, mp[0], mp[1], mp[2], mp[3]);
}

// Computes one attention row.  o, m and z are the unnormalized numerator, maximum scaled score and
// denominator used by prefix/tail partial storage (and normalized by prefill).
static void attention_row(const uint8_t *qrow, const uint8_t *kbase, const uint8_t *vbase,
                          uint32_t d, uint32_t seen, float scale, float *o,
                          float *out_m, float *out_z, float *scores) {
    const float neg_inf = bits_f32(0xFF800000u);
    if (seen == 0) {
        for (uint32_t c = 0; c < d; c++) o[c] = 0.0f;
        *out_m = neg_inf;
        *out_z = 0.0f;
        return;
    }
    float mx = neg_inf;
    for (uint32_t t = 0; t < seen; t++) {
        const uint8_t *kr = kbase + 2 * (size_t)t * d;
        float dot = 0.0f;
        for (uint32_t c = 0; c < d; c++) {
            const float qv = rd_f32(qrow + 4 * (size_t)c);
            const float kv = f16_to_f32(rd_u16_le(kr + 2 * (size_t)c));
            dot += qv * kv;
        }
        const float s = dot * scale;
        scores[t] = s;
        if (s > mx) mx = s;
    }
    float z = 0.0f;
    for (uint32_t c = 0; c < d; c++) o[c] = 0.0f;
    for (uint32_t t = 0; t < seen; t++) {
        const float w = bc_expf(scores[t] - mx);
        z += w;
        const uint8_t *vr = vbase + 2 * (size_t)t * d;
        for (uint32_t c = 0; c < d; c++) {
            const float vv = f16_to_f32(rd_u16_le(vr + 2 * (size_t)c));
            o[c] += w * vv;
        }
    }
    *out_m = mx;
    *out_z = z;
}

static int32_t k_attn_prefix(const bc_enc *e, const bc_pipe *p, uint32_t gx, uint32_t gy, uint32_t gz) {
    const uint32_t *ap = slot_words(e, 5);
    const uint32_t prefix_len = ap[0], prefix_cap = ap[1], n_prefix_parts = ap[4];
    (void)n_prefix_parts;
    const float scale = bits_f32(ap[6]);
    const uint32_t b = p->attn_b, r = p->attn_r, d = p->attn_d;
    const uint32_t heads = p->consts[1], rows_total = p->consts[0];
    const uint32_t chunk = p->consts[4];
    if (b == 0 || r == 0 || d == 0 || d > 128) return bc_fail("bad attention shape");
    const uint64_t max_tokens = (uint64_t)chunk < (uint64_t)prefix_len ? (uint64_t)chunk : (uint64_t)prefix_len;
    if (max_tokens > (uint64_t)SIZE_MAX / sizeof(float)) return bc_fail("attention too long");
    float *scores = max_tokens ? malloc((size_t)max_tokens * sizeof(float)) : NULL;
    if (max_tokens && !scores) return bc_fail("out of memory");
    const uint8_t *q = slot_buf(e, 0), *k = slot_buf(e, 1), *v = slot_buf(e, 2);
    uint8_t *part_o = slot_buf_mut(e, 3), *part_ms = slot_buf_mut(e, 4);
    const uint32_t m_rows = b * r;
    for (uint32_t z = 0; z < gz; z++) {
        const uint64_t start = (uint64_t)z * (uint64_t)chunk;
        const uint32_t n = start < (uint64_t)prefix_len
                               ? (uint32_t)(((uint64_t)prefix_len - start) < (uint64_t)chunk
                                                ? ((uint64_t)prefix_len - start)
                                                : (uint64_t)chunk)
                               : 0;
        for (uint32_t g = 0; g < gy; g++) {
            for (uint32_t x = 0; x < gx; x++) {
                const uint64_t row_base = (uint64_t)x * b * (uint64_t)heads + (uint64_t)g * r;
                const uint64_t kv_elem = ((uint64_t)g * (uint64_t)prefix_cap + start) * (uint64_t)d;
                const uint8_t *kb = k + 2 * kv_elem, *vb = v + 2 * kv_elem;
                for (uint32_t lr = 0; lr < m_rows; lr++) {
                    const uint32_t la = lr % b, lh = lr / b;
                    const uint64_t local_row = (uint64_t)la * (uint64_t)heads + lh;
                    const uint64_t qrow_idx = row_base + local_row;
                    const uint8_t *qrow = q + 4 * (qrow_idx * (uint64_t)d);
                    float o[128];
                    float mval, zval;
                    attention_row(qrow, kb, vb, d, n, scale, o, &mval, &zval, scores);
                    const uint64_t part_row = (uint64_t)z * (uint64_t)rows_total * heads + qrow_idx;
                    for (uint32_t c = 0; c < d; c++) {
                        wr_f32(part_o + 4 * (part_row * (uint64_t)d + c), o[c]);
                    }
                    wr_f32(part_ms + 8 * part_row, zval > 0.0f ? mval : bits_f32(0xFF800000u));
                    wr_f32(part_ms + 8 * part_row + 4, zval);
                }
            }
        }
    }
    free(scores);
    return 0;
}

static int32_t k_attn_tail(const bc_enc *e, const bc_pipe *p, uint32_t gx, uint32_t gy) {
    const uint32_t *ap = slot_words(e, 5);
    const uint32_t agent_stride = ap[3], n_prefix_parts = ap[4], tail_cap = ap[2];
    const float scale = bits_f32(ap[6]);
    const uint32_t r = p->attn_r, d = p->attn_d;
    const uint32_t heads = p->consts[1], rows_total = p->consts[0];
    if (r == 0 || d == 0 || d > 128) return bc_fail("bad attention shape");
    const uint8_t *q = slot_buf(e, 0), *k = slot_buf(e, 1), *v = slot_buf(e, 2);
    uint8_t *part_o = slot_buf_mut(e, 3), *part_ms = slot_buf_mut(e, 4);
    const uint8_t *tail_len = slot_buf(e, 6);
    uint32_t max_n = 0;
    for (uint32_t a = 0; a < gy; a++) {
        const uint32_t n = rd_u32_le(tail_len + 4 * (uint64_t)a);
        if (n > max_n) max_n = n;
    }
    if ((uint64_t)max_n > (uint64_t)SIZE_MAX / sizeof(float)) return bc_fail("attention too long");
    float *scores = max_n ? malloc((size_t)max_n * sizeof(float)) : NULL;
    if (max_n && !scores) return bc_fail("out of memory");
    for (uint32_t g = 0; g < gx; g++) {
        for (uint32_t a = 0; a < gy; a++) {
            const uint32_t n = rd_u32_le(tail_len + 4 * (uint64_t)a);
            const uint64_t row = (uint64_t)a * (uint64_t)heads + (uint64_t)g * r;
            const uint64_t out = (uint64_t)n_prefix_parts * (uint64_t)rows_total * heads + row;
            const uint64_t kv_elem = (uint64_t)a * (uint64_t)agent_stride +
                                     (uint64_t)g * (uint64_t)tail_cap * (uint64_t)d;
            const uint8_t *kb = k + 2 * kv_elem, *vb = v + 2 * kv_elem;
            for (uint32_t lr = 0; lr < r; lr++) {
                const uint64_t qrow_idx = row + lr;
                const uint8_t *qrow = q + 4 * (qrow_idx * (uint64_t)d);
                float o[128];
                float mval, zval;
                attention_row(qrow, kb, vb, d, n, scale, o, &mval, &zval, scores);
                const uint64_t part_row = out + lr;
                for (uint32_t c = 0; c < d; c++) {
                    wr_f32(part_o + 4 * (part_row * (uint64_t)d + c), o[c]);
                }
                wr_f32(part_ms + 8 * part_row, zval > 0.0f ? mval : bits_f32(0xFF800000u));
                wr_f32(part_ms + 8 * part_row + 4, zval);
            }
        }
    }
    free(scores);
    return 0;
}

static int32_t k_attn_prefill(const bc_enc *e, const bc_pipe *p, uint32_t gx, uint32_t gy) {
    const uint32_t *ap = slot_words(e, 4);
    const uint32_t prefix_cap = ap[1], pos0 = ap[7];
    const float scale = bits_f32(ap[6]);
    const uint32_t n = slot_words(e, 5)[0];
    const uint32_t r = p->attn_r, d = p->attn_d;
    const uint32_t heads = p->consts[1];
    if (r == 0 || d == 0 || d > 128) return bc_fail("bad attention shape");
    if (n == 0) return 0;
    const uint64_t max_seen64 = (uint64_t)pos0 + (uint64_t)n;
    if (max_seen64 > (uint64_t)SIZE_MAX / sizeof(float)) return bc_fail("attention too long");
    const uint64_t max_seen = max_seen64;
    float *scores = max_seen ? malloc((size_t)max_seen * sizeof(float)) : NULL;
    if (max_seen && !scores) return bc_fail("out of memory");
    const uint8_t *q = slot_buf(e, 0), *k = slot_buf(e, 1), *v = slot_buf(e, 2);
    uint8_t *out = slot_buf_mut(e, 3);
    for (uint32_t g = 0; g < gx; g++) {
        for (uint32_t by = 0; by < gy; by++) {
            const uint64_t q0 = (uint64_t)by * 8;
            if (q0 >= (uint64_t)n) continue;
            const uint32_t count = (uint32_t)(((uint64_t)n - q0) < 8 ? ((uint64_t)n - q0) : 8);
            const uint64_t kv_elem = (uint64_t)g * (uint64_t)prefix_cap * (uint64_t)d;
            const uint8_t *kb = k + 2 * kv_elem, *vb = v + 2 * kv_elem;
            for (uint32_t i = 0; i < count; i++) {
                const uint64_t qidx = q0 + i;
                const uint64_t seen = (uint64_t)pos0 + qidx + 1;
                if (seen > max_seen) continue;
                for (uint32_t lh = 0; lh < r; lh++) {
                    const uint64_t row_elem = ((uint64_t)qidx * (uint64_t)heads +
                                               (uint64_t)g * r + lh) * (uint64_t)d;
                    const uint8_t *qrow = q + 4 * row_elem;
                    float o[128];
                    float mval, zval;
                    attention_row(qrow, kb, vb, d, (uint32_t)seen, scale, o, &mval, &zval, scores);
                    (void)mval;
                    const float inv = zval > 0.0f ? 1.0f / zval : 0.0f;
                    for (uint32_t c = 0; c < d; c++) {
                        wr_f32(out + 4 * (row_elem + c), zval > 0.0f ? o[c] * inv : 0.0f);
                    }
                }
            }
        }
    }
    free(scores);
    return 0;
}

static int32_t k_attn_merge(const bc_enc *e, const bc_pipe *p, uint32_t gx) {
    const uint32_t *ap = slot_words(e, 3);
    const uint32_t n_parts = ap[5];
    const uint64_t rows_total = (uint64_t)p->consts[0] * (uint64_t)p->consts[1];
    const uint32_t head_dim = p->consts[3];
    const uint32_t width = head_dim / 4;
    if (width == 0 || rows_total == 0) return 0;
    const uint64_t row_floats = (uint64_t)width * 4;
    const uint8_t *part_o = slot_buf(e, 0), *part_ms = slot_buf(e, 1);
    uint8_t *out = slot_buf_mut(e, 2);
    const float neg_flt_max = -FLT_MAX;
    for (uint64_t row = 0; row < (uint64_t)gx; row++) {
        float top = neg_flt_max;
        for (uint64_t i = 0; i < (uint64_t)n_parts; i++) {
            const uint8_t *pm = part_ms + 8 * (i * rows_total + row);
            const float m = rd_f32(pm), z = rd_f32(pm + 4);
            if (z > 0.0f && m > top) top = m;
        }
        for (uint32_t col = 0; col < width; col++) {
            float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
            float zsum = 0.0f;
            for (uint64_t i = 0; i < (uint64_t)n_parts; i++) {
                const uint8_t *pm = part_ms + 8 * (i * rows_total + row);
                const float m = rd_f32(pm), z = rd_f32(pm + 4);
                if (!(z > 0.0f)) continue;
                const float f = bc_expf(m - top);
                const uint8_t *po = part_o +
                    4 * ((i * rows_total + row) * row_floats + (uint64_t)col * 4);
                o0 += f * rd_f32(po);
                o1 += f * rd_f32(po + 4);
                o2 += f * rd_f32(po + 8);
                o3 += f * rd_f32(po + 12);
                zsum += f * z;
            }
            const float inv = zsum > 0.0f ? 1.0f / zsum : 0.0f;
            uint8_t *op = out + 4 * (row * row_floats + (uint64_t)col * 4);
            wr_f32(op, o0 * inv);
            wr_f32(op + 4, o1 * inv);
            wr_f32(op + 8, o2 * inv);
            wr_f32(op + 12, o3 * inv);
        }
    }
    return 0;
}


static int32_t k_lfm3_conv(const bc_enc *e, const bc_pipe *p) {
    (void)p;
    const uint32_t *vp = slot_words(e, 4);
    const uint32_t rows = vp[0], E = vp[1], K = vp[2], cols = vp[3];
    if (rows == 0 || E == 0 || K < 2 || cols != K - 1) return bc_fail("bad lfm3_conv shape");
    const uint8_t *bcx = slot_buf(e, 0), *w = slot_buf(e, 1);
    uint8_t *state = slot_buf_mut(e, 2), *out = slot_buf_mut(e, 3);
    for (uint32_t t = 0; t < rows; t++) {
        const size_t row = (size_t)t * 3u * E;
        for (uint32_t c = 0; c < E; c++) {
            const float b = rd_f32(bcx + 4 * (row + c));
            const float gate = rd_f32(bcx + 4 * (row + E + c));
            const float x = rd_f32(bcx + 4 * (row + 2 * E + c));
            const float h = b * x;
            float acc = h * rd_f32(w + 4 * ((size_t)c * K + (K - 1)));
            for (uint32_t j = 0; j < cols; j++) {
                acc += rd_f32(state + 4 * ((size_t)j * E + c)) * rd_f32(w + 4 * ((size_t)c * K + j));
            }
            wr_f32(out + 4 * ((size_t)t * E + c), gate * acc);
            for (uint32_t j = 0; j + 1 < cols; j++) {
                const float v = rd_f32(state + 4 * ((size_t)(j + 1) * E + c));
                wr_f32(state + 4 * ((size_t)j * E + c), v);
            }
            wr_f32(state + 4 * ((size_t)(cols - 1) * E + c), h);
        }
    }
    return 0;
}

static int32_t k_lfm3_gate(const bc_enc *e, const bc_pipe *p) {
    const uint32_t *vp = slot_words(e, 3);
    (void)p;
    const uint32_t rows = vp[0], H = vp[1], D = vp[2];
    if (rows == 0 || H == 0 || D == 0 || D > 128) return bc_fail("bad lfm3_gate shape");
    const uint8_t *att = slot_buf(e, 0), *gate = slot_buf(e, 1);
    uint8_t *out = slot_buf_mut(e, 2);
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t h = 0; h < H; h++) {
            const float g = rd_f32(gate + 4 * ((size_t)r * H + h));
            const float sg = 1.0f / (1.0f + bc_expf(-g));
            for (uint32_t d = 0; d < D; d++) {
                const size_t at = ((size_t)r * H + h) * D + d;
                wr_f32(out + 4 * at, rd_f32(att + 4 * at) * sg);
            }
        }
    }
    return 0;
}

static int32_t k_lfm3_attn(const bc_enc *e, const bc_pipe *p) {
    (void)p;
    const uint32_t *vp = slot_words(e, 4);
    const uint32_t rows = vp[0] & 0xFFFFu, H = vp[1], G = vp[2], D = vp[3];
    const uint32_t cap = vp[4], pos0 = vp[5], window = vp[6];
    const float scale = bits_f32(vp[7]);
    if (rows == 0 || H == 0 || G == 0 || D == 0 || D > 128 || H % G != 0 || cap == 0) {
        return bc_fail("bad lfm3_attn shape");
    }
    if (window > cap) return bc_fail("lfm3_attn window exceeds cache capacity");
    const uint8_t *q = slot_buf(e, 0), *k = slot_buf(e, 1), *v = slot_buf(e, 2);
    uint8_t *out = slot_buf_mut(e, 3);
    const uint32_t r = H / G;
    for (uint32_t i = 0; i < rows; i++) {
        const uint64_t pos = (uint64_t)pos0 + i;
        const uint64_t start = window == 0 ? 0 : (pos + 1 > window ? pos + 1 - window : 0);
        for (uint32_t g = 0; g < G; g++) {
            const uint64_t kv_base = (uint64_t)g * cap * D;
            for (uint32_t lh = 0; lh < r; lh++) {
                const uint32_t h = g * r + lh;
                const size_t qoff = ((size_t)i * H + h) * D;
                float o[128];
                for (uint32_t c = 0; c < D; c++) o[c] = 0.0f;
                float m = bits_f32(0xFF800000u), z = 0.0f;
                for (uint64_t j = start; j <= pos; j++) {
                    const uint64_t slot = window == 0 ? j : (j % cap);
                    const uint8_t *kp = k + 2 * (kv_base + slot * D);
                    float sc = 0.0f;
                    for (uint32_t c = 0; c < D; c++) {
                        sc += rd_f32(q + 4 * (qoff + c)) * f16_to_f32(rd_u16_le(kp + 2 * c));
                    }
                    sc *= scale;
                    float w;
                    if (sc > m) {
                        const float f = (z > 0.0f) ? bc_expf(m - sc) : 0.0f;
                        for (uint32_t c = 0; c < D; c++) o[c] *= f;
                        z *= f;
                        m = sc;
                        w = 1.0f;
                    } else {
                        w = bc_expf(sc - m);
                    }
                    z += w;
                    const uint8_t *vp2 = v + 2 * (kv_base + slot * D);
                    for (uint32_t c = 0; c < D; c++) {
                        o[c] += w * f16_to_f32(rd_u16_le(vp2 + 2 * c));
                    }
                }
                const float inv = z > 0.0f ? 1.0f / z : 0.0f;
                for (uint32_t c = 0; c < D; c++) wr_f32(out + 4 * (qoff + c), o[c] * inv);
            }
        }
    }
    return 0;
}

static int32_t k_d1_attn(const bc_enc *e, const bc_pipe *p) {
    (void)p;
    const uint32_t *vp = slot_words(e, 5);
    const uint32_t rows = vp[0], H = vp[1], G = vp[2], D = vp[3];
    const uint32_t mode = vp[4], window = vp[5];
    const float scale = bits_f32(vp[6]);
    if (rows == 0 || H == 0 || G == 0 || D == 0 || D > 128 || H % G != 0 || mode > 1) {
        return bc_fail("bad d1_attn shape");
    }
    const uint8_t *q = slot_buf(e, 0), *k = slot_buf(e, 1), *v = slot_buf(e, 2);
    const uint8_t *scope = slot_buf(e, 3);
    uint8_t *out = slot_buf_mut(e, 4);
    const uint32_t rr = H / G;
    for (uint32_t i = 0; i < rows; i++) {
        const uint32_t qs = rd_u32_le(scope + 4 * (size_t)i);
        uint32_t start = 0, end = rows;
        if (mode == 1) {
            start = (i + 1u > window) ? (i + 1u - window) : 0u;
            end = i + 1u;
        }
        for (uint32_t h = 0; h < H; h++) {
            const uint32_t g = h / rr;
            const size_t qoff = ((size_t)i * H + h) * D;
            float o[128];
            for (uint32_t c = 0; c < D; c++) o[c] = 0.0f;
            float m = bits_f32(0xFF800000u), z = 0.0f;
            for (uint32_t j = start; j < end; j++) {
                if (mode == 0) {
                    const uint32_t ks = rd_u32_le(scope + 4 * (size_t)j);
                    if (!(qs == 0 || ks == 0 || qs == ks)) continue;
                }
                const size_t koff = ((size_t)j * G + g) * D;
                float dot = 0.0f;
                for (uint32_t c = 0; c < D; c++) {
                    dot += rd_f32(q + 4 * (qoff + c)) * rd_f32(k + 4 * (koff + c));
                }
                const float sc = dot * scale;
                if (sc > m) {
                    const float f = (z > 0.0f) ? bc_expf(m - sc) : 0.0f;
                    for (uint32_t c = 0; c < D; c++) o[c] *= f;
                    z *= f;
                    m = sc;
                }
                const float w = bc_expf(sc - m);
                z += w;
                for (uint32_t c = 0; c < D; c++) {
                    o[c] += w * rd_f32(v + 4 * (koff + c));
                }
            }
            const float inv = z > 0.0f ? 1.0f / z : 0.0f;
            for (uint32_t c = 0; c < D; c++) wr_f32(out + 4 * (qoff + c), o[c] * inv);
        }
    }
    return 0;
}

static int32_t k_d1_logits(const bc_enc *e, const bc_pipe *p) {
    (void)p;
    const uint32_t *vp = slot_words(e, 4);
    const uint32_t n_in = vp[0], row_bytes = vp[1], n_pairs = vp[2], gt = vp[3], pair_base = vp[4];
    bc_qtype qt;
    switch (gt) {
        case 1: qt = QT_F16; break;
        case 2: qt = QT_Q4_0; break;
        case 3: qt = QT_Q4_1; break;
        case 8: qt = QT_Q8_0; break;
        case 12: qt = QT_Q4_K; break;
        case 14: qt = QT_Q6_K; break;
        case 30: qt = QT_BF16; break;
        default: return bc_fail("d1_logits: unsupported weight type");
    }
    if (n_in == 0 || row_bytes == 0) return bc_fail("bad d1_logits shape");
    const uint8_t *x = slot_buf(e, 0), *w = slot_buf(e, 1), *pairs = slot_buf(e, 2);
    uint8_t *out = slot_buf_mut(e, 3);
    for (uint32_t p = 0; p < n_pairs; p++) {
        const uint32_t gi = pair_base + p;
        const uint32_t slot = rd_u32_le(pairs + 8 * (size_t)gi);
        const uint32_t tok = rd_u32_le(pairs + 8 * (size_t)gi + 4);
        const uint8_t *row = w + (size_t)tok * row_bytes;
        const uint8_t *xr = x + 4 * (size_t)slot * n_in;
        float sum = 0.0f;
        for (uint32_t k = 0; k < n_in; k += 32) {
            for (uint32_t part = 0; part < 4; part++) {
                float v[8];
                decode8(qt, row, k, part, v);
                const uint32_t base = k + 8 * part;
                for (uint32_t i = 0; i < 8 && base + i < n_in; i++) {
                    sum += v[i] * rd_f32(xr + 4 * (size_t)(base + i));
                }
            }
        }
        wr_f32(out + 4 * (size_t)gi, sum);
    }
    return 0;
}

static uint8_t *slot_ptr(const bc_enc *e, uint32_t i, uint64_t need) {
    const bc_slot *s = &e->slots[i];
    if (!s->buf || s->off > s->buf->len || need > s->buf->len - s->off) return NULL;
    return s->buf->ptr + s->off;
}

static float bc_logf(float xf) {
    if (xf <= 0.0f) return bits_f32(0xFF800000u);
    double x = (double)xf;
    int e = 0;
    while (x >= 2.0) { x *= 0.5; e++; }
    while (x < 1.0) { x *= 2.0; e--; }
    if (x > 1.4142135623730950488) { x *= 0.5; e++; }
    double t = (x - 1.0) / (x + 1.0);
    double t2 = t * t;
    double sum = t;
    double term = t;
    for (int i = 3; i <= 21; i += 2) {
        term *= t2;
        sum += term / (double)i;
    }
    return (float)(2.0 * sum + (double)e * 0.693147180559945309417232121458176568);
}

static int32_t k_dory2_adaln(const bc_enc *e) {
    const uint32_t n = e->slots[7].words[0];
    const uint32_t E = e->slots[7].words[1];
    const float eps = bits_f32(e->slots[7].words[2]);
    const uint32_t flags = e->slots[7].words[3];
    if (n == 0 || E == 0) return bc_fail("bad dory2_adaln shape");
    const uint8_t *x = slot_ptr(e, 0, (uint64_t)n * E * 4);
    const uint8_t *w = slot_ptr(e, 1, (uint64_t)E * 4);
    const uint8_t *sc = (flags & 1u) ? slot_ptr(e, 2, (uint64_t)E * 4) : NULL;
    const uint8_t *be = (flags & 1u) ? slot_ptr(e, 3, (uint64_t)E * 4) : NULL;
    uint8_t *out = slot_ptr(e, 4, (uint64_t)n * E * 4);
    const uint8_t *ex = (flags & 2u) ? slot_ptr(e, 5, (uint64_t)n * E * 4) : NULL;
    const uint8_t *ew = (flags & 2u) ? slot_ptr(e, 6, (uint64_t)E * 4) : NULL;
    if (!x || !w || !out || ((flags & 1u) && (!sc || !be)) || ((flags & 2u) && (!ex || !ew)))
        return bc_fail("dory2_adaln buffer out of bounds");
    for (uint32_t r = 0; r < n; r++) {
        double ss = 0.0;
        for (uint32_t i = 0; i < E; i++) {
            double v = (double)rd_f32(x + 4 * ((size_t)r * E + i));
            ss += v * v;
        }
        float inv = 1.0f / bc_sqrtf((float)(ss / (double)E) + eps);
        for (uint32_t i = 0; i < E; i++) {
            size_t idx = (size_t)r * E + i;
            float v = rd_f32(x + 4 * idx) * inv * rd_f32(w + 4 * (size_t)i);
            if (flags & 1u) v = v * rd_f32(sc + 4 * (size_t)i) + rd_f32(be + 4 * (size_t)i);
            if (flags & 2u) v += rd_f32(ex + 4 * idx) * rd_f32(ew + 4 * (size_t)i);
            wr_f32(out + 4 * idx, v);
        }
    }
    return 0;
}

static int32_t k_dory2_elem(const bc_enc *e) {
    const uint32_t mode = e->slots[6].words[0];
    const uint32_t n_rows = e->slots[6].words[1];
    const uint32_t dim = e->slots[6].words[2];
    const uint64_t total = (uint64_t)n_rows * dim;
    if (total == 0) return bc_fail("bad dory2_elem shape");
    const uint8_t *a = slot_ptr(e, 0, total * 4);
    uint8_t *out = slot_ptr(e, 5, total * 4);
    if (!a || !out) return bc_fail("dory2_elem buffer out of bounds");
    if (mode == 0u) {
        for (uint64_t i = 0; i < total; i++) {
            float v = rd_f32(a + 4 * i);
            v = v > 0.0f ? v : 0.0f;
            wr_f32(out + 4 * i, v * v);
        }
    } else if (mode == 1u) {
        const uint8_t *b = slot_ptr(e, 1, (uint64_t)dim * 4);
        if (!b) return bc_fail("dory2_elem b out of bounds");
        for (uint64_t i = 0; i < total; i++)
            wr_f32(out + 4 * i, rd_f32(a + 4 * i) * rd_f32(b + 4 * (i % dim)));
    } else if (mode == 2u) {
        const uint8_t *b = slot_ptr(e, 1, total * 4);
        const uint8_t *c = slot_ptr(e, 2, (uint64_t)dim * 4);
        if (!b || !c) return bc_fail("dory2_elem b/c out of bounds");
        for (uint64_t i = 0; i < total; i++)
            wr_f32(out + 4 * i, rd_f32(a + 4 * i) + rd_f32(b + 4 * i) * rd_f32(c + 4 * (i % dim)));
    } else if (mode == 3u) {
        const uint8_t *b = slot_ptr(e, 1, (uint64_t)dim * 4);
        if (!b) return bc_fail("dory2_elem b out of bounds");
        for (uint64_t i = 0; i < total; i++)
            wr_f32(out + 4 * i, rd_f32(a + 4 * i) + rd_f32(b + 4 * (i % dim)));
    } else if (mode == 4u) {
        const uint8_t *b = slot_ptr(e, 1, total * 4);
        const uint8_t *c = slot_ptr(e, 2, total * 4);
        const uint8_t *d = slot_ptr(e, 3, (uint64_t)dim * 4);
        const uint8_t *eg = slot_ptr(e, 4, (uint64_t)dim * 4);
        if (!b || !c || !d || !eg) return bc_fail("dory2_elem seam buffers out of bounds");
        for (uint64_t i = 0; i < total; i++) {
            uint64_t col = i % dim;
            float st = rd_f32(a + 4 * i);
            float cur = rd_f32(b + 4 * i);
            float su = rd_f32(c + 4 * i);
            float sig = 1.0f / (1.0f + bc_expf(-su));
            float beta = sig * rd_f32(d + 4 * col);
            float ns = st + beta * (cur - st);
            wr_f32(out + 4 * i, st + (ns - st) * rd_f32(eg + 4 * col));
        }
    } else {
        return bc_fail("unknown dory2_elem mode");
    }
    return 0;
}

static int32_t k_dory2_gdp_conv(const bc_enc *e, uint32_t gy) {
    const uint32_t n = e->slots[6].words[0];
    const uint32_t m_vd = e->slots[6].words[1] & 0xFFFFu;
    const uint32_t snap_layers = e->slots[6].words[1] >> 16u;
    const uint32_t m_kd = e->slots[6].words[2];
    const uint32_t kd = e->slots[6].words[3];
    const uint32_t cd = m_vd + m_kd + kd;
    if (n == 0 || cd == 0) return bc_fail("bad dory2_gdp_conv shape");
    uint64_t rows_tot = (gy > 1u) ? (uint64_t)gy : (uint64_t)n;
    const uint8_t *v0 = slot_ptr(e, 0, rows_tot * m_vd * 4);
    const uint8_t *k0 = slot_ptr(e, 1, rows_tot * m_kd * 4);
    const uint8_t *q0 = slot_ptr(e, 2, rows_tot * kd * 4);
    const uint8_t *cw = slot_ptr(e, 3, (uint64_t)cd * 16);
    uint64_t st_mult = (gy > 1u) ? (uint64_t)(gy - 1u) * snap_layers + 1u : (snap_layers > 0u ? (uint64_t)n * snap_layers + 1u : 1u);
    uint8_t *st = slot_ptr(e, 4, st_mult * (uint64_t)cd * 12);
    uint8_t *out = slot_ptr(e, 5, rows_tot * cd * 4);
    if (!v0 || !k0 || !q0 || !cw || !st || !out) return bc_fail("dory2_gdp_conv buffer out of bounds");
    for (uint32_t a = 0; a < gy; a++) {
        uint32_t agent_mode = (gy > 1u);
        const uint8_t *va = v0 + (agent_mode ? 4 * (size_t)a * m_vd : 0);
        const uint8_t *ka = k0 + (agent_mode ? 4 * (size_t)a * m_kd : 0);
        const uint8_t *qa = q0 + (agent_mode ? 4 * (size_t)a * kd : 0);
        uint8_t *oa = out + (agent_mode ? 4 * (size_t)a * cd : 0);
        uint8_t *sa = st + (agent_mode ? 4 * (size_t)a * snap_layers * cd * 3u : 0);
        for (uint32_t ch = 0; ch < cd; ch++) {
            float w0 = rd_f32(cw + 4 * ((size_t)ch * 4 + 0));
            float w1 = rd_f32(cw + 4 * ((size_t)ch * 4 + 1));
            float w2 = rd_f32(cw + 4 * ((size_t)ch * 4 + 2));
            float w3 = rd_f32(cw + 4 * ((size_t)ch * 4 + 3));
            float s0 = rd_f32(sa + 4 * ((size_t)ch * 3 + 0));
            float s1 = rd_f32(sa + 4 * ((size_t)ch * 3 + 1));
            float s2 = rd_f32(sa + 4 * ((size_t)ch * 3 + 2));
            for (uint32_t t = 0; t < n; t++) {
                float xt;
                if (ch < m_vd) xt = rd_f32(va + 4 * ((size_t)t * m_vd + ch));
                else if (ch < m_vd + m_kd) xt = rd_f32(ka + 4 * ((size_t)t * m_kd + (ch - m_vd)));
                else xt = rd_f32(qa + 4 * ((size_t)t * kd + (ch - m_vd - m_kd)));
                float acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
                wr_f32(oa + 4 * ((size_t)t * cd + ch), acc / (1.0f + bc_expf(-acc)));
                s0 = s1; s1 = s2; s2 = xt;
                if (!agent_mode && snap_layers > 0u) {
                    size_t dst = ((size_t)(1u + t) * snap_layers * cd + ch) * 3u;
                    wr_f32(sa + 4 * (dst + 0), s0);
                    wr_f32(sa + 4 * (dst + 1), s1);
                    wr_f32(sa + 4 * (dst + 2), s2);
                }
            }
            wr_f32(sa + 4 * ((size_t)ch * 3 + 0), s0);
            wr_f32(sa + 4 * ((size_t)ch * 3 + 1), s1);
            wr_f32(sa + 4 * ((size_t)ch * 3 + 2), s2);
        }
    }
    return 0;
}

static int32_t k_dory2_gdp_recur(const bc_enc *e, uint32_t gy) {
    const uint32_t n = e->slots[8].words[0];
    const uint32_t sk = e->slots[8].words[1];
    const uint32_t sv = e->slots[8].words[2];
    const uint32_t hk = e->slots[8].words[3];
    const uint32_t hv = e->slots[8].words[4];
    const uint32_t m = e->slots[8].words[5] & 0xFFFFu;
    const uint32_t snap_layers = e->slots[8].words[5] >> 16u;
    if (n == 0 || sk == 0 || sv == 0 || sk > 64 || sv > 32 || hk == 0 || hv == 0 || hv % hk != 0 || m == 0)
        return bc_fail("bad dory2_gdp_recur shape");
    const uint32_t kd = hk * sk;
    const uint32_t vd = hv * sv;
    const uint32_t cd = m * vd + (m + 1u) * kd;
    const uint64_t rows_tot = (gy > 1u) ? (uint64_t)gy : (uint64_t)n;
    const uint8_t *conv = slot_ptr(e, 0, rows_tot * cd * 4);
    const uint8_t *a_raw = slot_ptr(e, 1, rows_tot * hv * 4);
    const uint8_t *b_raw = slot_ptr(e, 2, rows_tot * m * hv * 4);
    const uint8_t *z = slot_ptr(e, 3, rows_tot * vd * 4);
    const uint8_t *ssm_a = slot_ptr(e, 4, (uint64_t)hv * 4);
    const uint8_t *ssm_dt = slot_ptr(e, 5, (uint64_t)hv * 4);
    const uint64_t layer_elems = (uint64_t)hv * sv * sk;
    const uint64_t st_mult = (gy > 1u) ? (uint64_t)(gy - 1u) * snap_layers + 1u : (snap_layers > 0u ? (uint64_t)n * snap_layers + 1u : 1u);
    uint8_t *state = slot_ptr(e, 6, st_mult * layer_elems * 4);
    uint8_t *out = slot_ptr(e, 7, rows_tot * vd * 4);
    if (!conv || !a_raw || !b_raw || !z || !ssm_a || !ssm_dt || !state || !out)
        return bc_fail("dory2_gdp_recur buffer out of bounds");
    const float q_scale = 1.0f / bc_sqrtf((float)sk);
    const uint32_t rep = hv / hk;
    float s_loc[32 * 64];
    float k_norm[64];
    float q_norm[64];
    for (uint32_t a = 0; a < gy; a++) {
        uint32_t agent_mode = (gy > 1u);
        const uint8_t *ca = conv + (agent_mode ? 4 * (size_t)a * cd : 0);
        const uint8_t *ara = a_raw + (agent_mode ? 4 * (size_t)a * hv : 0);
        const uint8_t *bra = b_raw + (agent_mode ? 4 * (size_t)a * m * hv : 0);
        const uint8_t *za = z + (agent_mode ? 4 * (size_t)a * vd : 0);
        uint8_t *oa = out + (agent_mode ? 4 * (size_t)a * vd : 0);
        uint8_t *sta = state + (agent_mode ? 4 * (size_t)a * snap_layers * layer_elems : 0);
        for (uint32_t h = 0; h < hv; h++) {
            const uint32_t kh = h / rep;
            uint8_t *sb = sta + 4 * (size_t)h * sv * sk;
            for (uint32_t j = 0; j < sv; j++)
                for (uint32_t i = 0; i < sk; i++)
                    s_loc[j * sk + i] = rd_f32(sb + 4 * ((size_t)j * sk + i));
            const float sa = rd_f32(ssm_a + 4 * (size_t)h);
            const float dt = rd_f32(ssm_dt + 4 * (size_t)h);
            for (uint32_t t = 0; t < n; t++) {
                float av = rd_f32(ara + 4 * ((size_t)t * hv + h)) + dt;
                float sp = av > 20.0f ? av : bc_logf(1.0f + bc_expf(av));
                float decay = bc_expf(sp * sa);
                for (uint32_t p = 0; p < sv * sk; p++) s_loc[p] *= decay;
                const size_t cbase = (size_t)t * cd;
                for (uint32_t sub = 0; sub < m; sub++) {
                    float kss = 0.0f;
                    for (uint32_t i = 0; i < sk; i++) {
                        float kv = rd_f32(ca + 4 * (cbase + m * vd + sub * kd + kh * sk + i));
                        k_norm[i] = kv;
                        kss += kv * kv;
                    }
                    float kinv = 1.0f / bc_sqrtf(kss + 1e-6f);
                    for (uint32_t i = 0; i < sk; i++) k_norm[i] *= kinv;
                    float bv = rd_f32(bra + 4 * (((size_t)t * m + sub) * hv + h));
                    float beta = 1.0f / (1.0f + bc_expf(-bv));
                    for (uint32_t j = 0; j < sv; j++) {
                        float dot = 0.0f;
                        for (uint32_t i = 0; i < sk; i++) dot += s_loc[j * sk + i] * k_norm[i];
                        float vj = rd_f32(ca + 4 * (cbase + sub * vd + h * sv + j));
                        float delta = (vj - dot) * beta;
                        for (uint32_t i = 0; i < sk; i++) s_loc[j * sk + i] += delta * k_norm[i];
                    }
                }
                float qss = 0.0f;
                for (uint32_t i = 0; i < sk; i++) {
                    float qv = rd_f32(ca + 4 * (cbase + m * (vd + kd) + kh * sk + i));
                    q_norm[i] = qv;
                    qss += qv * qv;
                }
                float qinv = (1.0f / bc_sqrtf(qss + 1e-6f)) * q_scale;
                for (uint32_t i = 0; i < sk; i++) q_norm[i] *= qinv;
                for (uint32_t j = 0; j < sv; j++) {
                    float oj = 0.0f;
                    for (uint32_t i = 0; i < sk; i++) oj += s_loc[j * sk + i] * q_norm[i];
                    float zv = rd_f32(za + 4 * ((size_t)t * vd + h * sv + j));
                    wr_f32(oa + 4 * ((size_t)t * vd + h * sv + j), oj * (zv / (1.0f + bc_expf(-zv))));
                }
                if (!agent_mode && snap_layers > 0u) {
                    uint8_t *snb = sb + 4 * (size_t)(1u + t) * snap_layers * layer_elems;
                    for (uint32_t j = 0; j < sv; j++)
                        for (uint32_t i = 0; i < sk; i++)
                            wr_f32(snb + 4 * ((size_t)j * sk + i), s_loc[j * sk + i]);
                }
            }
            for (uint32_t j = 0; j < sv; j++)
                for (uint32_t i = 0; i < sk; i++)
                    wr_f32(sb + 4 * ((size_t)j * sk + i), s_loc[j * sk + i]);
        }
    }
    return 0;
}

static int32_t k_dory2_group_rmsnorm(const bc_enc *e) {
    const uint32_t n = e->slots[3].words[0];
    const uint32_t groups = e->slots[3].words[1];
    const uint32_t gdim = e->slots[3].words[2];
    const float eps = bits_f32(e->slots[3].words[3]);
    if (n == 0 || groups == 0 || gdim == 0) return bc_fail("bad dory2_group_rmsnorm shape");
    const uint64_t total = (uint64_t)groups * gdim;
    const uint8_t *x = slot_ptr(e, 0, (uint64_t)n * total * 4);
    const uint8_t *w = slot_ptr(e, 1, total * 4);
    uint8_t *out = slot_ptr(e, 2, (uint64_t)n * total * 4);
    if (!x || !w || !out) return bc_fail("dory2_group_rmsnorm buffer out of bounds");
    for (uint32_t r = 0; r < n; r++) {
        for (uint32_t g = 0; g < groups; g++) {
            size_t base = (size_t)r * total + (size_t)g * gdim;
            double ss = 0.0;
            for (uint32_t i = 0; i < gdim; i++) {
                double v = (double)rd_f32(x + 4 * (base + i));
                ss += v * v;
            }
            float inv = 1.0f / bc_sqrtf((float)(ss / (double)gdim) + eps);
            for (uint32_t i = 0; i < gdim; i++) {
                wr_f32(out + 4 * (base + i), rd_f32(x + 4 * (base + i)) * inv * rd_f32(w + 4 * ((size_t)g * gdim + i)));
            }
        }
    }
    return 0;
}

static int32_t k_dory2_kv_store(const bc_enc *e) {
    const uint32_t n = e->slots[5].words[0];
    const uint32_t G = e->slots[5].words[1];
    const uint32_t D = e->slots[5].words[2];
    const uint32_t head_stride = e->slots[5].words[3];
    if (n == 0 || G == 0 || D == 0 || (D & 1u)) return bc_fail("bad dory2_kv_store shape");
    const uint8_t *k = slot_ptr(e, 0, (uint64_t)n * G * D * 4);
    const uint8_t *v = slot_ptr(e, 1, (uint64_t)n * G * D * 4);
    uint8_t *kc = slot_ptr(e, 2, (uint64_t)G * head_stride * 2);
    uint8_t *vc = slot_ptr(e, 3, (uint64_t)G * head_stride * 2);
    const uint8_t *rb = slot_ptr(e, 4, (uint64_t)n * 4);
    if (!k || !v || !kc || !vc || !rb) return bc_fail("dory2_kv_store buffer out of bounds");
    for (uint32_t r = 0; r < n; r++) {
        uint32_t row_off = rd_u32_le(rb + 4 * (size_t)r);
        for (uint32_t g = 0; g < G; g++) {
            uint64_t dst = (uint64_t)row_off + (uint64_t)g * head_stride;
            if (dst + D > (uint64_t)G * head_stride) return bc_fail("dory2_kv_store cache out of bounds");
            for (uint32_t d = 0; d < D; d++) {
                size_t si = ((size_t)r * G + g) * D + d;
                wr_u16_le(kc + 2 * (dst + d), f32_to_f16(rd_f32(k + 4 * si)));
                wr_u16_le(vc + 2 * (dst + d), f32_to_f16(rd_f32(v + 4 * si)));
            }
        }
    }
    return 0;
}

static const float D2_C3[8] = {
    -2.1519927f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519927f
};
static const float D2_T3[7] = {
    -1.7479510f, -1.0499572f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499572f,  1.7479510f
};
static float d2_sign_of(uint32_t seed, uint32_t d) {
    uint32_t x = (d + 1u) * seed;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    return ((x & 1u) == 0u) ? 1.0f : -1.0f;
}
static uint32_t d2_quant3(float u) {
    uint32_t c = 0u;
    for (uint32_t i = 0u; i < 7u; i++) if (u > D2_T3[i]) c = i + 1u;
    return c;
}
static void d2_fwht128(float v[128]) {
    for (uint32_t step = 1u; step < 128u; step <<= 1u) {
        for (uint32_t i = 0u; i < 128u; i += step * 2u) {
            for (uint32_t j = 0u; j < step; j++) {
                float a = v[i + j], b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const float sc = 0.08838834764831845f;
    for (uint32_t i = 0u; i < 128u; i++) v[i] *= sc;
}

static int32_t k_dory2_kv_store_q8(const bc_enc *e) {
    const uint32_t n = e->slots[5].words[0], G = e->slots[5].words[1], D = e->slots[5].words[2], cap = e->slots[5].words[3];
    if (n == 0 || G == 0 || D != 128u) return bc_fail("bad dory2_kv_store_q8 shape");
    const uint8_t *k = slot_ptr(e, 0, (uint64_t)n * G * 128u * 4);
    const uint8_t *v = slot_ptr(e, 1, (uint64_t)n * G * 128u * 4);
    uint8_t *kc = slot_ptr(e, 2, (uint64_t)G * cap * 33u * 4);
    uint8_t *vc = slot_ptr(e, 3, (uint64_t)G * cap * 33u * 4);
    const uint8_t *posb = slot_ptr(e, 4, (uint64_t)n * 4);
    if (!k || !v || !kc || !vc || !posb) return bc_fail("dory2_kv_store_q8 buffer out of bounds");
    for (uint32_t r = 0; r < n; r++) {
        uint32_t pos = rd_u32_le(posb + 4 * r);
        for (uint32_t g = 0; g < G; g++) {
            float ka = 0.0f, va = 0.0f;
            size_t base = ((size_t)r * G + g) * 128u;
            for (uint32_t d = 0; d < 128u; d++) {
                float ak = rd_f32(k + 4 * (base + d)); if (ak < 0) ak = -ak; if (ak > ka) ka = ak;
                float av = rd_f32(v + 4 * (base + d)); if (av < 0) av = -av; if (av > va) va = av;
            }
            float ks = ka > 0.0f ? ka / 127.0f : 0.0f;
            float vs = va > 0.0f ? va / 127.0f : 0.0f;
            float ki = ks > 0.0f ? 1.0f / ks : 0.0f;
            float vi = vs > 0.0f ? 1.0f / vs : 0.0f;
            size_t dst = ((size_t)g * cap + pos) * 33u;
            wr_f32(kc + 4 * dst, ks);
            wr_f32(vc + 4 * dst, vs);
            for (uint32_t w = 0; w < 32u; w++) {
                uint32_t kp = 0, vp = 0;
                for (uint32_t c = 0; c < 4u; c++) {
                    float qk = bc_rintf(rd_f32(k + 4 * (base + w * 4 + c)) * ki);
                    float qv = bc_rintf(rd_f32(v + 4 * (base + w * 4 + c)) * vi);
                    if (qk < -127.0f) qk = -127.0f; if (qk > 127.0f) qk = 127.0f;
                    if (qv < -127.0f) qv = -127.0f; if (qv > 127.0f) qv = 127.0f;
                    kp |= ((uint32_t)(int)qk & 0xFFu) << (c * 8u);
                    vp |= ((uint32_t)(int)qv & 0xFFu) << (c * 8u);
                }
                wr_u32_le(kc + 4 * (dst + 1u + w), kp);
                wr_u32_le(vc + 4 * (dst + 1u + w), vp);
            }
        }
    }
    return 0;
}

static int32_t k_dory2_attn_q8(const bc_enc *e) {
    const uint32_t n = e->slots[5].words[0], H = e->slots[5].words[1], G = e->slots[5].words[2];
    const uint32_t D = e->slots[5].words[3], cap = e->slots[5].words[4];
    const float scale = bits_f32(e->slots[5].words[5]);
    if (n == 0 || H == 0 || G == 0 || D != 128u || H % G != 0) return bc_fail("bad dory2_attn_q8 shape");
    const uint8_t *q = slot_ptr(e, 0, (uint64_t)n * H * 128u * 4);
    const uint8_t *kc = slot_ptr(e, 1, (uint64_t)G * cap * 33u * 4);
    const uint8_t *vc = slot_ptr(e, 2, (uint64_t)G * cap * 33u * 4);
    uint8_t *out = slot_ptr(e, 3, (uint64_t)n * H * 128u * 4);
    const uint8_t *posb = slot_ptr(e, 4, (uint64_t)n * 4);
    if (!q || !kc || !vc || !out || !posb) return bc_fail("dory2_attn_q8 buffer out of bounds");
    for (uint32_t r = 0; r < n; r++) {
        uint32_t pos = rd_u32_le(posb + 4 * r);
        for (uint32_t h = 0; h < H; h++) {
            uint32_t g = h / (H / G);
            float qv[128], acc[128];
            for (uint32_t d = 0; d < 128u; d++) {
                qv[d] = rd_f32(q + 4 * (((size_t)r * H + h) * 128u + d)) * scale;
                acc[d] = 0.0f;
            }
            float m = -3.4e38f, z = 0.0f;
            for (uint32_t j = 0; j <= pos; j++) {
                size_t rec = ((size_t)g * cap + j) * 33u;
                float ks = rd_f32(kc + 4 * rec);
                float vs = rd_f32(vc + 4 * rec);
                float sc = 0.0f;
                for (uint32_t d = 0; d < 128u; d++) {
                    uint32_t w = rd_u32_le(kc + 4 * (rec + 1u + (d >> 2)));
                    int8_t iv = (int8_t)((w >> ((d & 3u) * 8u)) & 0xFFu);
                    sc += qv[d] * ((float)iv * ks);
                }
                float nm = m > sc ? m : sc;
                float alpha = z > 0.0f ? bc_expf(m - nm) : 0.0f;
                float wj = bc_expf(sc - nm);
                m = nm; z = z * alpha + wj;
                for (uint32_t d = 0; d < 128u; d++) {
                    uint32_t w = rd_u32_le(vc + 4 * (rec + 1u + (d >> 2)));
                    int8_t iv = (int8_t)((w >> ((d & 3u) * 8u)) & 0xFFu);
                    acc[d] = acc[d] * alpha + wj * ((float)iv * vs);
                }
            }
            for (uint32_t d = 0; d < 128u; d++)
                wr_f32(out + 4 * (((size_t)r * H + h) * 128u + d), z > 0.0f ? acc[d] / z : 0.0f);
        }
    }
    return 0;
}

static int32_t k_dory2_kv_store_t3(const bc_enc *e) {
    const uint32_t n = e->slots[8].words[0], G = e->slots[8].words[1], cap = e->slots[8].words[2], n_blocks = e->slots[8].words[3];
    const uint32_t SEED_K = 0x9E3779B9u, SEED_QJL = 0x85EBCA6Bu, SEED_V = 0xC2B2AE35u;
    const uint32_t PIN_CAP = 196u, SINK_N = 4u, WIN_RING = 192u;
    const uint8_t *k = slot_ptr(e, 0, (uint64_t)n * G * 128u * 4);
    const uint8_t *v = slot_ptr(e, 1, (uint64_t)n * G * 128u * 4);
    uint8_t *kt3 = slot_ptr(e, 2, (uint64_t)G * cap * 17u * 4);
    uint8_t *vt3 = slot_ptr(e, 3, (uint64_t)G * cap * 13u * 4);
    uint8_t *pk = slot_ptr(e, 4, (uint64_t)G * PIN_CAP * 128u * 2);
    uint8_t *pv = slot_ptr(e, 5, (uint64_t)G * PIN_CAP * 128u * 2);
    uint8_t *bx = slot_ptr(e, 6, n_blocks > 0u ? (uint64_t)G * n_blocks * 256u * 2 : 4u);
    const uint8_t *posb = slot_ptr(e, 7, (uint64_t)n * 4);
    if (!k || !v || !kt3 || !vt3 || !pk || !pv || !bx || !posb) return bc_fail("dory2_kv_store_t3 buffer out of bounds");
    for (uint32_t g = 0; g < G; g++) {
        for (uint32_t r = 0; r < n; r++) {
            uint32_t pos = rd_u32_le(posb + 4 * r);
            size_t base = ((size_t)r * G + g) * 128u;
            float kf[128], vf[128], yk[128], yv[128], rk[128];
            for (uint32_t d = 0; d < 128u; d++) {
                kf[d] = rd_f32(k + 4 * (base + d));
                vf[d] = rd_f32(v + 4 * (base + d));
                uint16_t kh = f32_to_f16(kf[d]), vh = f32_to_f16(vf[d]);
                if (pos < SINK_N) {
                    size_t sd = ((size_t)g * PIN_CAP + pos) * 128u + d;
                    wr_u16_le(pk + 2 * sd, kh);
                    wr_u16_le(pv + 2 * sd, vh);
                }
                size_t wd = ((size_t)g * PIN_CAP + SINK_N + (pos % WIN_RING)) * 128u + d;
                wr_u16_le(pk + 2 * wd, kh);
                wr_u16_le(pv + 2 * wd, vh);
            }
            if (n_blocks > 0u) {
                uint32_t blk = pos >> 5;
                size_t bbase = ((size_t)g * n_blocks + blk) * 256u;
                for (uint32_t d = 0; d < 128u; d++) {
                    if ((pos & 31u) == 0u) {
                        uint16_t kh = f32_to_f16(kf[d]);
                        wr_u16_le(bx + 2 * (bbase + d), kh);
                        wr_u16_le(bx + 2 * (bbase + 128u + d), kh);
                    } else {
                        float cmin = f16_to_f32(rd_u16_le(bx + 2 * (bbase + d)));
                        float cmax = f16_to_f32(rd_u16_le(bx + 2 * (bbase + 128u + d)));
                        wr_u16_le(bx + 2 * (bbase + d), f32_to_f16(kf[d] < cmin ? kf[d] : cmin));
                        wr_u16_le(bx + 2 * (bbase + 128u + d), f32_to_f16(kf[d] > cmax ? kf[d] : cmax));
                    }
                }
            }
            for (uint32_t d = 0; d < 128u; d++) yk[d] = kf[d] * d2_sign_of(SEED_K, d);
            d2_fwht128(yk);
            float ss = 0.0f; for (uint32_t d = 0; d < 128u; d++) ss += yk[d] * yk[d];
            float sig_k = bc_sqrtf(ss / 128.0f) + 1e-8f;
            uint32_t kcode[128]; float rss = 0.0f;
            for (uint32_t d = 0; d < 128u; d++) {
                kcode[d] = d2_quant3(yk[d] / sig_k);
                float rval = yk[d] - sig_k * D2_C3[kcode[d]];
                rss += rval * rval;
                rk[d] = rval * d2_sign_of(SEED_QJL, d);
            }
            float rn = bc_sqrtf(rss);
            d2_fwht128(rk);
            size_t kdst = ((size_t)g * cap + pos) * 17u;
            for (uint32_t w = 0; w < 4u; w++) {
                uint32_t w0 = 0, w1 = 0, w2 = 0, wq = 0;
                for (uint32_t b = 0; b < 32u; b++) {
                    uint32_t cc = kcode[w * 32u + b];
                    w0 |= (cc & 1u) << b;
                    w1 |= ((cc >> 1) & 1u) << b;
                    w2 |= ((cc >> 2) & 1u) << b;
                    if (rk[w * 32u + b] >= 0.0f) wq |= 1u << b;
                }
                wr_u32_le(kt3 + 4 * (kdst + w), w0);
                wr_u32_le(kt3 + 4 * (kdst + 4u + w), w1);
                wr_u32_le(kt3 + 4 * (kdst + 8u + w), w2);
                wr_u32_le(kt3 + 4 * (kdst + 12u + w), wq);
            }
            wr_u16_le(kt3 + 4 * (kdst + 16u), f32_to_f16(sig_k));
            wr_u16_le(kt3 + 4 * (kdst + 16u) + 2, f32_to_f16(rn));

            for (uint32_t d = 0; d < 128u; d++) yv[d] = vf[d] * d2_sign_of(SEED_V, d);
            d2_fwht128(yv);
            float vss = 0.0f; for (uint32_t d = 0; d < 128u; d++) vss += yv[d] * yv[d];
            float sig_v = bc_sqrtf(vss / 128.0f) + 1e-8f;
            uint32_t vcode[128];
            for (uint32_t d = 0; d < 128u; d++) vcode[d] = d2_quant3(yv[d] / sig_v);
            size_t vdst = ((size_t)g * cap + pos) * 13u;
            for (uint32_t w = 0; w < 4u; w++) {
                uint32_t w0 = 0, w1 = 0, w2 = 0;
                for (uint32_t b = 0; b < 32u; b++) {
                    uint32_t cc = vcode[w * 32u + b];
                    w0 |= (cc & 1u) << b;
                    w1 |= ((cc >> 1) & 1u) << b;
                    w2 |= ((cc >> 2) & 1u) << b;
                }
                wr_u32_le(vt3 + 4 * (vdst + w), w0);
                wr_u32_le(vt3 + 4 * (vdst + 4u + w), w1);
                wr_u32_le(vt3 + 4 * (vdst + 8u + w), w2);
            }
            wr_f32(vt3 + 4 * (vdst + 12u), sig_v);
        }
    }
    return 0;
}

static int32_t k_dory2_attn_t3(const bc_enc *e) {
    const uint32_t n = e->slots[8].words[0], H = e->slots[8].words[1], G = e->slots[8].words[2];
    const uint32_t cap = e->slots[8].words[3], n_blocks = e->slots[8].words[4];
    const float scale = bits_f32(e->slots[8].words[5]);
    const uint32_t flags = e->slots[8].words[6];
    const uint32_t SEED_K = 0x9E3779B9u, SEED_QJL = 0x85EBCA6Bu, SEED_V = 0xC2B2AE35u;
    const uint32_t PIN_CAP = 196u, SINK_N = 4u, WIN_N = 64u, WIN_RING = 192u;
    const float QJL_SCALE = 0.11077836568159505f;
    const uint8_t *q = slot_ptr(e, 0, (uint64_t)n * H * 128u * 4);
    const uint8_t *kt3 = slot_ptr(e, 1, (uint64_t)G * cap * 17u * 4);
    const uint8_t *vt3 = slot_ptr(e, 2, (uint64_t)G * cap * 13u * 4);
    const uint8_t *pk = slot_ptr(e, 3, (uint64_t)G * PIN_CAP * 128u * 2);
    const uint8_t *pv = slot_ptr(e, 4, (uint64_t)G * PIN_CAP * 128u * 2);
    const uint8_t *bx = slot_ptr(e, 5, n_blocks > 0u ? (uint64_t)G * n_blocks * 256u * 2 : 4u);
    uint8_t *out = slot_ptr(e, 6, (uint64_t)n * H * 128u * 4);
    const uint8_t *posb = slot_ptr(e, 7, (uint64_t)n * 4);
    if (!q || !kt3 || !vt3 || !pk || !pv || !bx || !out || !posb) return bc_fail("dory2_attn_t3 buffer out of bounds");
    for (uint32_t r = 0; r < n; r++) {
        uint32_t pos = rd_u32_le(posb + 4 * r);
        for (uint32_t h = 0; h < H; h++) {
            uint32_t g = h / (H / G);
            float qo[128], qr[128], qq[128], acc_pin[128], acc_rot[128];
            for (uint32_t d = 0; d < 128u; d++) {
                qo[d] = rd_f32(q + 4 * (((size_t)r * H + h) * 128u + d));
                qr[d] = qo[d] * d2_sign_of(SEED_K, d);
                acc_pin[d] = 0.0f; acc_rot[d] = 0.0f;
            }
            d2_fwht128(qr);
            for (uint32_t d = 0; d < 128u; d++) qq[d] = qr[d] * d2_sign_of(SEED_QJL, d);
            d2_fwht128(qq);
            float m = -3.4e38f, z = 0.0f;
            uint32_t sink_end = (pos + 1u < SINK_N) ? (pos + 1u) : SINK_N;
            for (uint32_t j = 0; j < sink_end; j++) {
                size_t pb = ((size_t)g * PIN_CAP + j) * 128u;
                float sc = 0.0f;
                for (uint32_t d = 0; d < 128u; d++) sc += qo[d] * f16_to_f32(rd_u16_le(pk + 2 * (pb + d)));
                sc *= scale;
                float nm = m > sc ? m : sc;
                float a = z > 0.0f ? bc_expf(m - nm) : 0.0f;
                float wj = bc_expf(sc - nm);
                m = nm; z = z * a + wj;
                for (uint32_t d = 0; d < 128u; d++) {
                    acc_pin[d] = acc_pin[d] * a + wj * f16_to_f32(rd_u16_le(pv + 2 * (pb + d)));
                    acc_rot[d] *= a;
                }
            }
            uint32_t win_start = (pos + 1u > WIN_N) ? (pos + 1u - WIN_N) : 0u;
            if (win_start < sink_end) win_start = sink_end;
            for (uint32_t j = win_start; j <= pos; j++) {
                size_t pb = ((size_t)g * PIN_CAP + SINK_N + (j % WIN_RING)) * 128u;
                float sc = 0.0f;
                for (uint32_t d = 0; d < 128u; d++) sc += qo[d] * f16_to_f32(rd_u16_le(pk + 2 * (pb + d)));
                sc *= scale;
                float nm = m > sc ? m : sc;
                float a = z > 0.0f ? bc_expf(m - nm) : 0.0f;
                float wj = bc_expf(sc - nm);
                m = nm; z = z * a + wj;
                for (uint32_t d = 0; d < 128u; d++) {
                    acc_pin[d] = acc_pin[d] * a + wj * f16_to_f32(rd_u16_le(pv + 2 * (pb + d)));
                    acc_rot[d] *= a;
                }
            }
            int use_box = ((flags & 1u) != 0u) && (pos >= 2048u);
            uint32_t j = sink_end;
            while (j < win_start) {
                uint32_t blk = j >> 5;
                uint32_t blk_end = ((blk + 1u) << 5 < win_start) ? ((blk + 1u) << 5) : win_start;
                if (use_box && j == (blk << 5) && blk_end == ((blk + 1u) << 5)) {
                    size_t bb = ((size_t)g * n_blocks + blk) * 256u;
                    float ub = 0.0f;
                    for (uint32_t d = 0; d < 128u; d++) {
                        float mn = f16_to_f32(rd_u16_le(bx + 2 * (bb + d)));
                        float mx = f16_to_f32(rd_u16_le(bx + 2 * (bb + 128u + d)));
                        float p0 = qo[d] * mn, p1 = qo[d] * mx;
                        ub += (p0 > p1 ? p0 : p1);
                    }
                    if (ub * scale < m - 14.0f) { j = blk_end; continue; }
                }
                for (; j < blk_end; j++) {
                    size_t krec = ((size_t)g * cap + j) * 17u;
                    float sig_k = f16_to_f32(rd_u16_le(kt3 + 4 * (krec + 16u)));
                    float rn = f16_to_f32(rd_u16_le(kt3 + 4 * (krec + 16u) + 2));
                    float sc = 0.0f;
                    for (uint32_t w = 0; w < 4u; w++) {
                        uint32_t w0 = rd_u32_le(kt3 + 4 * (krec + w));
                        uint32_t w1 = rd_u32_le(kt3 + 4 * (krec + 4u + w));
                        uint32_t w2 = rd_u32_le(kt3 + 4 * (krec + 8u + w));
                        uint32_t wq = rd_u32_le(kt3 + 4 * (krec + 12u + w));
                        for (uint32_t b = 0; b < 32u; b++) {
                            uint32_t d = w * 32u + b;
                            uint32_t cc = ((w0 >> b) & 1u) | (((w1 >> b) & 1u) << 1) | (((w2 >> b) & 1u) << 2);
                            float qs = ((wq >> b) & 1u) ? 1.0f : -1.0f;
                            sc += qr[d] * (sig_k * D2_C3[cc]) + qq[d] * (QJL_SCALE * rn * qs);
                        }
                    }
                    sc *= scale;
                    float nm = m > sc ? m : sc;
                    float a = z > 0.0f ? bc_expf(m - nm) : 0.0f;
                    float wj = bc_expf(sc - nm);
                    m = nm; z = z * a + wj;
                    size_t vrec = ((size_t)g * cap + j) * 13u;
                    float sig_v = rd_f32(vt3 + 4 * (vrec + 12u));
                    for (uint32_t d = 0; d < 128u; d++) acc_pin[d] *= a;
                    for (uint32_t w = 0; w < 4u; w++) {
                        uint32_t w0 = rd_u32_le(vt3 + 4 * (vrec + w));
                        uint32_t w1 = rd_u32_le(vt3 + 4 * (vrec + 4u + w));
                        uint32_t w2 = rd_u32_le(vt3 + 4 * (vrec + 8u + w));
                        for (uint32_t b = 0; b < 32u; b++) {
                            uint32_t d = w * 32u + b;
                            uint32_t cc = ((w0 >> b) & 1u) | (((w1 >> b) & 1u) << 1) | (((w2 >> b) & 1u) << 2);
                            acc_rot[d] = acc_rot[d] * a + wj * (sig_v * D2_C3[cc]);
                        }
                    }
                }
            }
            d2_fwht128(acc_rot);
            for (uint32_t d = 0; d < 128u; d++) {
                float iv = acc_rot[d] * d2_sign_of(SEED_V, d);
                wr_f32(out + 4 * (((size_t)r * H + h) * 128u + d), z > 0.0f ? (acc_pin[d] + iv) / z : 0.0f);
            }
        }
    }
    return 0;
}

static int32_t k_dory2_attn_agents(const bc_enc *e) {
    const uint32_t A = e->slots[7].words[0], H = e->slots[7].words[1], G = e->slots[7].words[2];
    const uint32_t P = e->slots[7].words[3], pcap = e->slots[7].words[4], tcap = e->slots[7].words[5];
    const float scale = bits_f32(e->slots[7].words[6]);
    if (A == 0 || H == 0 || G == 0 || H % G != 0) return bc_fail("bad dory2_attn_agents shape");
    const uint8_t *q = slot_ptr(e, 0, (uint64_t)A * H * 128u * 4);
    const uint8_t *sk = slot_ptr(e, 1, (uint64_t)G * pcap * 128u * 2);
    const uint8_t *sv = slot_ptr(e, 2, (uint64_t)G * pcap * 128u * 2);
    const uint8_t *tk = slot_ptr(e, 3, (uint64_t)A * G * tcap * 128u * 2);
    const uint8_t *tv = slot_ptr(e, 4, (uint64_t)A * G * tcap * 128u * 2);
    uint8_t *out = slot_ptr(e, 5, (uint64_t)A * H * 128u * 4);
    const uint8_t *posb = slot_ptr(e, 6, (uint64_t)A * 4);
    if (!q || !sk || !sv || !tk || !tv || !out || !posb) return bc_fail("dory2_attn_agents buffer out of bounds");
    for (uint32_t a = 0; a < A; a++) {
        uint32_t pos = rd_u32_le(posb + 4 * a);
        for (uint32_t h = 0; h < H; h++) {
            uint32_t g = h / (H / G);
            float qv[128], acc[128];
            for (uint32_t d = 0; d < 128u; d++) { qv[d] = rd_f32(q + 4 * (((size_t)a * H + h) * 128u + d)) * scale; acc[d] = 0.0f; }
            float m = -3.4e38f, z = 0.0f;
            uint32_t p_end = (pos + 1u < P) ? (pos + 1u) : P;
            for (uint32_t j = 0; j < p_end; j++) {
                size_t kb = ((size_t)g * pcap + j) * 128u;
                float sc = 0.0f;
                for (uint32_t d = 0; d < 128u; d++) sc += qv[d] * f16_to_f32(rd_u16_le(sk + 2 * (kb + d)));
                float nm = m > sc ? m : sc, al = z > 0.0f ? bc_expf(m - nm) : 0.0f, wj = bc_expf(sc - nm);
                m = nm; z = z * al + wj;
                for (uint32_t d = 0; d < 128u; d++) acc[d] = acc[d] * al + wj * f16_to_f32(rd_u16_le(sv + 2 * (kb + d)));
            }
            if (pos >= P) {
                for (uint32_t tj = 0; tj <= pos - P; tj++) {
                    size_t kb = (((size_t)a * G + g) * tcap + tj) * 128u;
                    float sc = 0.0f;
                    for (uint32_t d = 0; d < 128u; d++) sc += qv[d] * f16_to_f32(rd_u16_le(tk + 2 * (kb + d)));
                    float nm = m > sc ? m : sc, al = z > 0.0f ? bc_expf(m - nm) : 0.0f, wj = bc_expf(sc - nm);
                    m = nm; z = z * al + wj;
                    for (uint32_t d = 0; d < 128u; d++) acc[d] = acc[d] * al + wj * f16_to_f32(rd_u16_le(tv + 2 * (kb + d)));
                }
            }
            for (uint32_t d = 0; d < 128u; d++) wr_f32(out + 4 * (((size_t)a * H + h) * 128u + d), z > 0.0f ? acc[d] / z : 0.0f);
        }
    }
    return 0;
}

static int32_t execute_kernel(const bc_enc *e, const bc_pipe *p, uint32_t gx, uint32_t gy, uint32_t gz) {
    switch (p->kk) {
        case KK_EMBED: return k_embed(e, p);
        case KK_RMS_NORM: return k_rms_norm(e, 0);
        case KK_ADD_RMS_NORM: return k_rms_norm(e, 1);
        case KK_ROPE_Q: return k_rope_q(e, p);
        case KK_KV_STORE: return k_kv_store(e, p);
        case KK_SWIGLU: return k_swiglu(e);
        case KK_ADD: return k_add(e);
        case KK_ARGMAX: return k_argmax(e);
        case KK_MUL_MM_DEC: return k_mul_mm_dec(e, p);
        case KK_MUL_MM_PRE: return k_mul_mm_pre(e, p);
        case KK_ATTN_PREFIX: return k_attn_prefix(e, p, gx, gy, gz);
        case KK_ATTN_TAIL: return k_attn_tail(e, p, gx, gy);
        case KK_ATTN_PREFILL: return k_attn_prefill(e, p, gx, gy);
        case KK_ATTN_MERGE: return k_attn_merge(e, p, gx);
        case KK_LFM3_CONV: return k_lfm3_conv(e, p);
        case KK_LFM3_GATE: return k_lfm3_gate(e, p);
        case KK_LFM3_ATTN: return k_lfm3_attn(e, p);
        case KK_D1_ATTN: return k_d1_attn(e, p);
        case KK_D1_LOGITS: return k_d1_logits(e, p);
        case KK_DORY2_ADALN: return k_dory2_adaln(e);
        case KK_DORY2_ELEM: return k_dory2_elem(e);
        case KK_DORY2_GDP_CONV: return k_dory2_gdp_conv(e, gy);
        case KK_DORY2_GDP_RECUR: return k_dory2_gdp_recur(e, gy);
        case KK_DORY2_GROUP_RMSNORM: return k_dory2_group_rmsnorm(e);
        case KK_DORY2_KV_STORE: return k_dory2_kv_store(e);
        case KK_DORY2_KV_STORE_Q8: return k_dory2_kv_store_q8(e);
        case KK_DORY2_ATTN_Q8: return k_dory2_attn_q8(e);
        case KK_DORY2_KV_STORE_T3: return k_dory2_kv_store_t3(e);
        case KK_DORY2_ATTN_T3: return k_dory2_attn_t3(e);
        case KK_DORY2_ATTN_AGENTS: return k_dory2_attn_agents(e);
        default: return bc_fail("dispatch without a pipeline");
    }
}

int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t tx, uint32_t ty, uint32_t tz) {
    bc_clear_error();
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || !e->pipe) return bc_fail("dispatch without a pipeline");
    bc_pipe *p = e->pipe;
    const uint32_t n = p->n_args;
    for (uint32_t i = 0; i < BC_ENC_SLOTS; i++) {
        bc_slot *s = &e->slots[i];
        const uint32_t want = i < n ? p->arg_bytes[i] : 0;
        if (s->bytes != want) {
            return bc_failf("kernel argument %u has %u bytes bound, want %u", i, s->bytes, want);
        }
        if (i < n) {
            const int want_words = (int)((p->words_mask >> i) & 1u);
            if (s->is_words != want_words) {
                return bc_failf("kernel argument %u kind mismatch (want %s)", i,
                                want_words ? "params" : "buffer");
            }
            if (!want_words && !s->buf) return bc_failf("missing buffer binding at arg %u of kernel %d", i, (int)p->kk);
        }
    }
    const uint64_t threads = (uint64_t)tx * (uint64_t)ty * (uint64_t)tz;
    if (threads == 0 || !gx || !gy || !gz) return bc_fail("empty dispatch");
    if (threads > p->max_threads) return bc_fail("too many threads for this kernel");
    if (p->req_tx && (tx != p->req_tx || ty != p->req_ty || tz != p->req_tz)) {
        return bc_failf("bad block size (%u,%u,%u), kernel requires (%u,%u,%u)",
                        tx, ty, tz, p->req_tx, p->req_ty, p->req_tz);
    }
    bc_cb *c = e->cb;
    uint64_t start = bc_now_ns();
    if (!c->started) {
        c->started = 1;
        c->t0 = start;
        c->t1 = start;
    }
    const int32_t rc = execute_kernel(e, p, gx, gy, gz);
    if (rc != 0) return rc;
    const uint64_t end = bc_now_ns();
    if (end > c->t1) c->t1 = end;
    if (c->t1 <= c->t0) c->t1 = c->t0 + 1;
    return 0;
}

int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    bc_clear_error();
    bc_cb *c = bc_get(cb, BC_CB);
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!c || !e) return bc_fail("commit without a command buffer");
    if (!c->started) {
        c->started = 1;
        c->t0 = bc_now_ns();
        c->t1 = c->t0;
    }
    if (c->t1 <= c->t0) {
        const uint64_t now = bc_now_ns();
        c->t1 = now > c->t0 ? now : c->t0 + 1;
    }
    bc_enc_free(e);
    return 0;
}

int32_t bc_cb_begin_persist(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    (void)queue; (void)out_cb; (void)out_enc;
    return bc_fail("persistent command buffers are Vulkan-only");
}
int32_t bc_cb_end_record(uint64_t cb, uint64_t enc) {
    (void)cb; (void)enc;
    return bc_fail("persistent command buffers are Vulkan-only");
}
int32_t bc_cb_replay(uint64_t cb) {
    (void)cb;
    return bc_fail("persistent command buffers are Vulkan-only");
}
int32_t bc_cb_wait_keep(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    (void)cb; (void)t0; (void)t1;
    return bc_fail("persistent command buffers are Vulkan-only");
}
int32_t bc_cb_drop(uint64_t cb) {
    (void)cb;
    return bc_fail("persistent command buffers are Vulkan-only");
}
int32_t bc_cb_wait(uint64_t cb, uint64_t *out_gpu_start_ns, uint64_t *out_gpu_end_ns) {
    bc_clear_error();
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c) return bc_fail("wait without a command buffer");
    if (c->t1 <= c->t0) c->t1 = c->t0 + 1;
    const uint64_t t0 = c->t0, t1 = c->t1;
    bc_cb_unref(c);
    if (out_gpu_start_ns) *out_gpu_start_ns = t0;
    if (out_gpu_end_ns) *out_gpu_end_ns = t1;
    return 0;
}

void bc_release(uint64_t h) {
    if (!h) return;
    void *p = (void *)(uintptr_t)h;
    switch (*(uint32_t *)p) {
        case BC_DEV: bc_dev_unref(p); return;
        case BC_QUEUE: bc_queue_unref(p); return;
        case BC_BUF: bc_buf_unref(p); return;
        case BC_LIB: bc_lib_unref(p); return;
        case BC_PIPE: bc_pipe_unref(p); return;
        case BC_CB: bc_cb_unref(p); return;
        case BC_ENC: bc_enc_free(p); return;
        default: return;
    }
}
