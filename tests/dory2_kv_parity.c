// CPU vs Vulkan parity test for Dory 2.0 Q8_0 and TurboQuant `turbo3` (+ QJL + box_prune) KV kernels.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "metal_bridge.h"

static uint32_t rng = 0xCAFEBABEu;
static float frand(float s) {
    rng = rng * 1664525u + 1013904223u;
    int32_t v = (int32_t)(rng >> 8) - (1 << 23);
    return ((float)v / (float)(1 << 23)) * s;
}
static uint32_t f32u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static void check_rc(int32_t rc, const char *w) {
    if (rc != 0) {
        uint8_t msg[1024] = {0};
        bc_last_error(msg, sizeof msg - 1);
        fprintf(stderr, "FAIL %s: %s\n", w, (char *)msg);
        exit(1);
    }
}
static uint64_t mkbuf(uint64_t dev, const void *src, size_t bytes) {
    uint64_t b = 0; check_rc(bc_buffer_new(dev, bytes, &b), "buf");
    if (src) check_rc(bc_buffer_write(b, 0, (const uint8_t *)src, bytes), "wr");
    else { void *z = calloc(bytes, 1); check_rc(bc_buffer_write(b, 0, z, bytes), "clr"); free(z); }
    return b;
}
static uint64_t mkpipe(uint64_t dev, uint64_t lib, const char *n) {
    uint32_t c[5] = {0}; uint64_t p = 0;
    check_rc(bc_pipeline_new(dev, lib, (const uint8_t *)n, strlen(n), c, 5, &p), n);
    return p;
}
static void dump(FILE *f, uint64_t buf, size_t bytes) {
    void *t = malloc(bytes); check_rc(bc_buffer_read(buf, 0, t, bytes), "rd");
    fwrite(t, 1, bytes, f); free(t);
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    FILE *f = fopen(argv[1], "wb");
    uint64_t dev=0, q=0, lib=0;
    check_rc(bc_device_open(&dev, &q), "open");
    check_rc(bc_library_new(dev, &lib), "lib");

    const uint32_t T = 160, H = 6, G = 2, D = 128, cap = 256, n_blk = (cap + 31) / 32;
    float *k = malloc(T*G*D*4), *v = malloc(T*G*D*4), *qrow = malloc(H*D*4);
    for (size_t i = 0; i < T*G*D; i++) { k[i] = frand(2.0f); v[i] = frand(2.0f); }
    for (size_t i = 0; i < H*D; i++) qrow[i] = frand(1.5f);
    uint32_t *pos_all = malloc(T*4); for (uint32_t i = 0; i < T; i++) pos_all[i] = i;
    uint32_t pos_q = T - 1;
    float scale = 1.0f / sqrtf(128.0f);

    uint64_t bk = mkbuf(dev, k, T*G*D*4), bv = mkbuf(dev, v, T*G*D*4);
    uint64_t bq = mkbuf(dev, qrow, H*D*4), bpa = mkbuf(dev, pos_all, T*4), bpq = mkbuf(dev, &pos_q, 4);
    uint64_t bo = mkbuf(dev, NULL, H*D*4);

    // 1. Q8_0 store + attn
    {
        uint64_t kq8 = mkbuf(dev, NULL, G*cap*33*4), vq8 = mkbuf(dev, NULL, G*cap*33*4);
        uint64_t ps = mkpipe(dev, lib, "dory2_kv_store_q8"), pa = mkpipe(dev, lib, "dory2_attn_q8");
        uint64_t cb=0, enc=0; check_rc(bc_cb_begin(q, &cb, &enc), "cb");
        check_rc(bc_enc_pipeline(enc, ps), "ps");
        check_rc(bc_enc_buffer(enc, 0, bk, 0), "0"); check_rc(bc_enc_buffer(enc, 1, bv, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, kq8, 0), "2"); check_rc(bc_enc_buffer(enc, 3, vq8, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, bpa, 0), "4");
        uint32_t par_s[4] = {T, G, D, cap}; check_rc(bc_enc_u32s(enc, 5, par_s, 4), "ps");
        check_rc(bc_enc_dispatch(enc, G, T, 1, 128, 1, 1), "ds");
        uint64_t t0=0, t1=0; check_rc(bc_cb_commit(cb, enc), "c"); check_rc(bc_cb_wait(cb, &t0, &t1), "w");

        check_rc(bc_cb_begin(q, &cb, &enc), "cb2");
        check_rc(bc_enc_pipeline(enc, pa), "pa");
        check_rc(bc_enc_buffer(enc, 0, bq, 0), "0"); check_rc(bc_enc_buffer(enc, 1, kq8, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, vq8, 0), "2"); check_rc(bc_enc_buffer(enc, 3, bo, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, bpq, 0), "4");
        uint32_t par_a[6] = {1, H, G, D, cap, f32u(scale)}; check_rc(bc_enc_u32s(enc, 5, par_a, 6), "pa");
        check_rc(bc_enc_dispatch(enc, H, 1, 1, 256, 1, 1), "da");
        check_rc(bc_cb_commit(cb, enc), "c2"); check_rc(bc_cb_wait(cb, &t0, &t1), "w2");
        dump(f, bo, H*D*4);
        bc_release(kq8); bc_release(vq8); bc_release(ps); bc_release(pa);
    }

    // 2. turbo3 store + attn (with sinks + window + cold FWHT-128 + QJL + box_k, PIN_CAP=196)
    {
        uint64_t kt3 = mkbuf(dev, NULL, G*cap*17*4), vt3 = mkbuf(dev, NULL, G*cap*13*4);
        uint64_t pk = mkbuf(dev, NULL, G*196*128*2), pv = mkbuf(dev, NULL, G*196*128*2);
        uint64_t bx = mkbuf(dev, NULL, G*n_blk*256*2);
        uint64_t ps = mkpipe(dev, lib, "dory2_kv_store_t3"), pa = mkpipe(dev, lib, "dory2_attn_t3");
        uint64_t cb=0, enc=0; check_rc(bc_cb_begin(q, &cb, &enc), "cb");
        check_rc(bc_enc_pipeline(enc, ps), "ps");
        check_rc(bc_enc_buffer(enc, 0, bk, 0), "0"); check_rc(bc_enc_buffer(enc, 1, bv, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, kt3, 0), "2"); check_rc(bc_enc_buffer(enc, 3, vt3, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, pk, 0), "4"); check_rc(bc_enc_buffer(enc, 5, pv, 0), "5");
        check_rc(bc_enc_buffer(enc, 6, bx, 0), "6"); check_rc(bc_enc_buffer(enc, 7, bpa, 0), "7");
        uint32_t par_s[4] = {T, G, cap, n_blk}; check_rc(bc_enc_u32s(enc, 8, par_s, 4), "ps");
        check_rc(bc_enc_dispatch(enc, G, 1, 1, 128, 1, 1), "ds");
        uint64_t t0=0, t1=0; check_rc(bc_cb_commit(cb, enc), "c"); check_rc(bc_cb_wait(cb, &t0, &t1), "w");

        check_rc(bc_cb_begin(q, &cb, &enc), "cb2");
        check_rc(bc_enc_pipeline(enc, pa), "pa");
        check_rc(bc_enc_buffer(enc, 0, bq, 0), "0"); check_rc(bc_enc_buffer(enc, 1, kt3, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, vt3, 0), "2"); check_rc(bc_enc_buffer(enc, 3, pk, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, pv, 0), "4"); check_rc(bc_enc_buffer(enc, 5, bx, 0), "5");
        check_rc(bc_enc_buffer(enc, 6, bo, 0), "6"); check_rc(bc_enc_buffer(enc, 7, bpq, 0), "7");
        uint32_t par_a[7] = {1, H, G, cap, n_blk, f32u(scale), 0u}; check_rc(bc_enc_u32s(enc, 8, par_a, 7), "pa");
        check_rc(bc_enc_dispatch(enc, H, 1, 1, 256, 1, 1), "da");
        check_rc(bc_cb_commit(cb, enc), "c2"); check_rc(bc_cb_wait(cb, &t0, &t1), "w2");
        dump(f, bo, H*D*4);

        // 3. Chunked prefill (n=128, pos0=128..255) vs sequential single-token (n=1) parity
        const uint32_t C = 128;
        float *kc = malloc(C*G*D*4), *vc = malloc(C*G*D*4), *qc = malloc(C*H*D*4);
        for (size_t i = 0; i < C*G*D; i++) { kc[i] = frand(2.0f); vc[i] = frand(2.0f); }
        for (size_t i = 0; i < C*H*D; i++) qc[i] = frand(1.5f);
        uint32_t *pos_c = malloc(C*4); for (uint32_t i = 0; i < C; i++) pos_c[i] = 128u + i;
        uint64_t bkc = mkbuf(dev, kc, C*G*D*4), bvc = mkbuf(dev, vc, C*G*D*4);
        uint64_t bqc = mkbuf(dev, qc, C*H*D*4), bpc = mkbuf(dev, pos_c, C*4);
        uint64_t boc = mkbuf(dev, NULL, C*H*D*4);

        // 3a. Sequential single-token reference (stops at pos=128, row 0)
        uint64_t kt3_s = mkbuf(dev, NULL, G*cap*17*4), vt3_s = mkbuf(dev, NULL, G*cap*13*4);
        uint64_t pk_s = mkbuf(dev, NULL, G*196*128*2), pv_s = mkbuf(dev, NULL, G*196*128*2);
        uint64_t bx_s = mkbuf(dev, NULL, G*n_blk*256*2);
        uint64_t pos128 = mkbuf(dev, &pos_c[0], 4);
        check_rc(bc_cb_begin(q, &cb, &enc), "cb3s");
        check_rc(bc_enc_pipeline(enc, ps), "ps");
        check_rc(bc_enc_buffer(enc, 0, bk, 0), "0"); check_rc(bc_enc_buffer(enc, 1, bv, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, kt3_s, 0), "2"); check_rc(bc_enc_buffer(enc, 3, vt3_s, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, pk_s, 0), "4"); check_rc(bc_enc_buffer(enc, 5, pv_s, 0), "5");
        check_rc(bc_enc_buffer(enc, 6, bx_s, 0), "6"); check_rc(bc_enc_buffer(enc, 7, bpa, 0), "7");
        uint32_t par_p0[4] = {128, G, cap, n_blk}; check_rc(bc_enc_u32s(enc, 8, par_p0, 4), "p0");
        check_rc(bc_enc_dispatch(enc, G, 1, 1, 128, 1, 1), "dp0");
        check_rc(bc_cb_commit(cb, enc), "c3s"); check_rc(bc_cb_wait(cb, &t0, &t1), "w3s");
        check_rc(bc_cb_begin(q, &cb, &enc), "cb3s2");
        check_rc(bc_enc_pipeline(enc, ps), "ps");
        check_rc(bc_enc_buffer(enc, 0, bkc, 0), "0"); check_rc(bc_enc_buffer(enc, 1, bvc, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, kt3_s, 0), "2"); check_rc(bc_enc_buffer(enc, 3, vt3_s, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, pk_s, 0), "4"); check_rc(bc_enc_buffer(enc, 5, pv_s, 0), "5");
        check_rc(bc_enc_buffer(enc, 6, bx_s, 0), "6"); check_rc(bc_enc_buffer(enc, 7, pos128, 0), "7");
        uint32_t par_1[4] = {1, G, cap, n_blk}; check_rc(bc_enc_u32s(enc, 8, par_1, 4), "p1");
        check_rc(bc_enc_dispatch(enc, G, 1, 1, 128, 1, 1), "dp1");
        check_rc(bc_cb_commit(cb, enc), "c3s2"); check_rc(bc_cb_wait(cb, &t0, &t1), "w3s2");
        check_rc(bc_cb_begin(q, &cb, &enc), "cb3s3");
        check_rc(bc_enc_pipeline(enc, pa), "pa");
        check_rc(bc_enc_buffer(enc, 0, bqc, 0), "0"); check_rc(bc_enc_buffer(enc, 1, kt3_s, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, vt3_s, 0), "2"); check_rc(bc_enc_buffer(enc, 3, pk_s, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, pv_s, 0), "4"); check_rc(bc_enc_buffer(enc, 5, bx_s, 0), "5");
        check_rc(bc_enc_buffer(enc, 6, bo, 0), "6"); check_rc(bc_enc_buffer(enc, 7, pos128, 0), "7");
        check_rc(bc_enc_u32s(enc, 8, par_a, 7), "pa");
        check_rc(bc_enc_dispatch(enc, H, 1, 1, 256, 1, 1), "da3s");
        check_rc(bc_cb_commit(cb, enc), "c3s3"); check_rc(bc_cb_wait(cb, &t0, &t1), "w3s3");
        dump(f, bo, H*D*4);

        // 3b. Chunked prefill (writes ALL 128 tokens 128..255 BEFORE running attn row 0)
        uint64_t kt3_c = mkbuf(dev, NULL, G*cap*17*4), vt3_c = mkbuf(dev, NULL, G*cap*13*4);
        uint64_t pk_c = mkbuf(dev, NULL, G*196*128*2), pv_c = mkbuf(dev, NULL, G*196*128*2);
        uint64_t bx_c = mkbuf(dev, NULL, G*n_blk*256*2);
        check_rc(bc_cb_begin(q, &cb, &enc), "cb3c");
        check_rc(bc_enc_pipeline(enc, ps), "ps");
        check_rc(bc_enc_buffer(enc, 0, bk, 0), "0"); check_rc(bc_enc_buffer(enc, 1, bv, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, kt3_c, 0), "2"); check_rc(bc_enc_buffer(enc, 3, vt3_c, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, pk_c, 0), "4"); check_rc(bc_enc_buffer(enc, 5, pv_c, 0), "5");
        check_rc(bc_enc_buffer(enc, 6, bx_c, 0), "6"); check_rc(bc_enc_buffer(enc, 7, bpa, 0), "7");
        check_rc(bc_enc_u32s(enc, 8, par_p0, 4), "p0c");
        check_rc(bc_enc_dispatch(enc, G, 1, 1, 128, 1, 1), "dp0c");
        check_rc(bc_cb_commit(cb, enc), "c3c"); check_rc(bc_cb_wait(cb, &t0, &t1), "w3c");
        check_rc(bc_cb_begin(q, &cb, &enc), "cb3c2");
        check_rc(bc_enc_pipeline(enc, ps), "ps");
        check_rc(bc_enc_buffer(enc, 0, bkc, 0), "0"); check_rc(bc_enc_buffer(enc, 1, bvc, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, kt3_c, 0), "2"); check_rc(bc_enc_buffer(enc, 3, vt3_c, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, pk_c, 0), "4"); check_rc(bc_enc_buffer(enc, 5, pv_c, 0), "5");
        check_rc(bc_enc_buffer(enc, 6, bx_c, 0), "6"); check_rc(bc_enc_buffer(enc, 7, bpc, 0), "7");
        uint32_t par_c[4] = {C, G, cap, n_blk}; check_rc(bc_enc_u32s(enc, 8, par_c, 4), "pc");
        check_rc(bc_enc_dispatch(enc, G, 1, 1, 128, 1, 1), "dpc");
        check_rc(bc_cb_commit(cb, enc), "c3c2"); check_rc(bc_cb_wait(cb, &t0, &t1), "w3c2");
        check_rc(bc_cb_begin(q, &cb, &enc), "cb3c3");
        check_rc(bc_enc_pipeline(enc, pa), "pa");
        check_rc(bc_enc_buffer(enc, 0, bqc, 0), "0"); check_rc(bc_enc_buffer(enc, 1, kt3_c, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, vt3_c, 0), "2"); check_rc(bc_enc_buffer(enc, 3, pk_c, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, pv_c, 0), "4"); check_rc(bc_enc_buffer(enc, 5, bx_c, 0), "5");
        check_rc(bc_enc_buffer(enc, 6, boc, 0), "6"); check_rc(bc_enc_buffer(enc, 7, bpc, 0), "7");
        uint32_t par_ac[7] = {C, H, G, cap, n_blk, f32u(scale), 0u}; check_rc(bc_enc_u32s(enc, 8, par_ac, 7), "pac");
        check_rc(bc_enc_dispatch(enc, C*H, 1, 1, 256, 1, 1), "da3c");
        check_rc(bc_cb_commit(cb, enc), "c3c3"); check_rc(bc_cb_wait(cb, &t0, &t1), "w3c3");
        dump(f, boc, H*D*4);

        // 3c. Tiled GQA prefill shader `dory2_attn_t3_pre` (C=128, pos0=128..255)
        uint64_t pap = mkpipe(dev, lib, "dory2_attn_t3_pre");
        uint64_t bop = mkbuf(dev, NULL, C*H*D*4);
        check_rc(bc_cb_begin(q, &cb, &enc), "cb3p");
        check_rc(bc_enc_pipeline(enc, pap), "pap");
        check_rc(bc_enc_buffer(enc, 0, bqc, 0), "0"); check_rc(bc_enc_buffer(enc, 1, kt3_c, 0), "1");
        check_rc(bc_enc_buffer(enc, 2, vt3_c, 0), "2"); check_rc(bc_enc_buffer(enc, 3, pk_c, 0), "3");
        check_rc(bc_enc_buffer(enc, 4, pv_c, 0), "4"); check_rc(bc_enc_buffer(enc, 5, bx_c, 0), "5");
        check_rc(bc_enc_buffer(enc, 6, bop, 0), "6"); check_rc(bc_enc_buffer(enc, 7, bpc, 0), "7");
        check_rc(bc_enc_u32s(enc, 8, par_ac, 7), "pap_p");
        check_rc(bc_enc_dispatch(enc, (C+7)/8, G, 1, 256, 1, 1), "da3p");
        check_rc(bc_cb_commit(cb, enc), "c3p"); check_rc(bc_cb_wait(cb, &t0, &t1), "w3p");
        dump(f, bop, H*D*4);
        bc_release(pap); bc_release(bop);

        free(kc); free(vc); free(qc); free(pos_c);
        bc_release(bkc); bc_release(bvc); bc_release(bqc); bc_release(bpc); bc_release(boc); bc_release(pos128);
        bc_release(kt3_s); bc_release(vt3_s); bc_release(pk_s); bc_release(pv_s); bc_release(bx_s);
        bc_release(kt3_c); bc_release(vt3_c); bc_release(pk_c); bc_release(pv_c); bc_release(bx_c);
        bc_release(kt3); bc_release(vt3); bc_release(pk); bc_release(pv); bc_release(bx); bc_release(ps); bc_release(pa);
    }

    free(k); free(v); free(qrow); free(pos_all);
    bc_release(bk); bc_release(bv); bc_release(bq); bc_release(bpa); bc_release(bpq); bc_release(bo);
    bc_release(lib); bc_release(q); bc_release(dev);
    fclose(f);
    return 0;
}
