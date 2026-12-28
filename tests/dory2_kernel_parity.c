// CPU vs Vulkan kernel parity test for all 6 Dory 2.0 kernels (max abs err <= 1e-4).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "metal_bridge.h"

static uint32_t rng_state = 0x12345678u;
static float frand(float scale) {
    rng_state = rng_state * 1664525u + 1013904223u;
    int32_t v = (int32_t)(rng_state >> 8) - (1 << 23);
    return ((float)v / (float)(1 << 23)) * scale;
}
static void fill_rand(float *buf, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) buf[i] = frand(scale);
}
static uint32_t f32u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static void check_rc(int32_t rc, const char *what) {
    if (rc != 0) {
        uint8_t msg[1024] = {0};
        bc_last_error(msg, sizeof msg - 1);
        fprintf(stderr, "FAIL %s: %s\n", what, (char *)msg);
        exit(1);
    }
}
static uint64_t mkbuf(uint64_t dev, const void *src, size_t bytes) {
    uint64_t b = 0;
    check_rc(bc_buffer_new(dev, bytes, &b), "bc_buffer_new");
    if (src) check_rc(bc_buffer_write(b, 0, (const uint8_t *)src, bytes), "bc_buffer_write");
    return b;
}
static uint64_t mkpipe(uint64_t dev, uint64_t lib, const char *name) {
    uint32_t c[5] = {0, 0, 0, 0, 0};
    uint64_t p = 0;
    check_rc(bc_pipeline_new(dev, lib, (const uint8_t *)name, strlen(name), c, 5, &p), name);
    return p;
}
static void dump_floats(FILE *f, uint64_t buf, size_t n) {
    float *tmp = malloc(n * 4);
    check_rc(bc_buffer_read(buf, 0, (uint8_t *)tmp, n * 4), "bc_buffer_read");
    fwrite(tmp, 4, n, f);
    free(tmp);
}
static void dump_u16s(FILE *f, uint64_t buf, size_t n) {
    uint16_t *tmp = malloc(n * 2);
    check_rc(bc_buffer_read(buf, 0, (uint8_t *)tmp, n * 2), "bc_buffer_read");
    fwrite(tmp, 2, n, f);
    free(tmp);
}

static void run_all(const char *out_path) {
    FILE *f = fopen(out_path, "wb");
    if (!f) { perror(out_path); exit(1); }
    uint64_t dev = 0, q = 0, lib = 0;
    check_rc(bc_device_open(&dev, &q), "bc_device_open");
    check_rc(bc_library_new(dev, &lib), "bc_library_new");

    // 1. dory2_adaln (n=4, E=512, flags=3)
    {
        rng_state = 101u;
        uint32_t n = 4, E = 512;
        float *x = malloc(n*E*4), *w = malloc(E*4), *sc = malloc(E*4), *be = malloc(E*4), *ex = malloc(n*E*4), *ew = malloc(E*4);
        fill_rand(x, n*E, 1.5f); fill_rand(w, E, 1.0f); fill_rand(sc, E, 1.2f);
        fill_rand(be, E, 0.5f); fill_rand(ex, n*E, 1.0f); fill_rand(ew, E, 0.5f);
        uint64_t bx=mkbuf(dev,x,n*E*4), bw=mkbuf(dev,w,E*4), bs=mkbuf(dev,sc,E*4), bb=mkbuf(dev,be,E*4);
        uint64_t bo=mkbuf(dev,NULL,n*E*4), bex=mkbuf(dev,ex,n*E*4), bew=mkbuf(dev,ew,E*4);
        uint64_t p = mkpipe(dev, lib, "dory2_adaln");
        uint64_t cb=0, enc=0; check_rc(bc_cb_begin(q, &cb, &enc), "cb");
        check_rc(bc_enc_pipeline(enc, p), "pipe");
        check_rc(bc_enc_buffer(enc, 0, bx, 0), "b0"); check_rc(bc_enc_buffer(enc, 1, bw, 0), "b1");
        check_rc(bc_enc_buffer(enc, 2, bs, 0), "b2"); check_rc(bc_enc_buffer(enc, 3, bb, 0), "b3");
        check_rc(bc_enc_buffer(enc, 4, bo, 0), "b4"); check_rc(bc_enc_buffer(enc, 5, bex, 0), "b5");
        check_rc(bc_enc_buffer(enc, 6, bew, 0), "b6");
        uint32_t par[4] = {n, E, f32u(1e-5f), 3u};
        check_rc(bc_enc_u32s(enc, 7, par, 4), "par");
        check_rc(bc_enc_dispatch(enc, n, 1, 1, 256, 1, 1), "disp");
        uint64_t t0=0, t1=0; check_rc(bc_cb_commit(cb, enc), "commit"); check_rc(bc_cb_wait(cb, &t0, &t1), "wait");
        dump_floats(f, bo, n*E);
        free(x); free(w); free(sc); free(be); free(ex); free(ew);
        bc_release(bx); bc_release(bw); bc_release(bs); bc_release(bb); bc_release(bo); bc_release(bex); bc_release(bew); bc_release(p);
    }
    // 2. dory2_elem (mode 0 relu2 & mode 4 seam_update, n=4, dim=512)
    {
        rng_state = 202u;
        uint32_t n = 4, D = 512, tot = n*D;
        float *a=malloc(tot*4), *b=malloc(tot*4), *c=malloc(tot*4), *d=malloc(D*4), *e=malloc(D*4);
        fill_rand(a, tot, 2.0f); fill_rand(b, tot, 2.0f); fill_rand(c, tot, 2.0f);
        fill_rand(d, D, 1.0f); fill_rand(e, D, 1.0f);
        uint64_t ba=mkbuf(dev,a,tot*4), bb=mkbuf(dev,b,tot*4), bc=mkbuf(dev,c,tot*4);
        uint64_t bd=mkbuf(dev,d,D*4), be=mkbuf(dev,e,D*4), bo=mkbuf(dev,NULL,tot*4);
        uint64_t p = mkpipe(dev, lib, "dory2_elem");
        for (uint32_t mode = 0; mode <= 4; mode++) {
            uint64_t cb=0, enc=0; check_rc(bc_cb_begin(q, &cb, &enc), "cb");
            check_rc(bc_enc_pipeline(enc, p), "pipe");
            check_rc(bc_enc_buffer(enc, 0, ba, 0), "b0"); check_rc(bc_enc_buffer(enc, 1, bb, 0), "b1");
            check_rc(bc_enc_buffer(enc, 2, bc, 0), "b2"); check_rc(bc_enc_buffer(enc, 3, bd, 0), "b3");
            check_rc(bc_enc_buffer(enc, 4, be, 0), "b4"); check_rc(bc_enc_buffer(enc, 5, bo, 0), "b5");
            uint32_t par[4] = {mode, n, D, 0u};
            check_rc(bc_enc_u32s(enc, 6, par, 4), "par");
            check_rc(bc_enc_dispatch(enc, (tot + 255) / 256, 1, 1, 256, 1, 1), "disp");
            uint64_t t0=0, t1=0; check_rc(bc_cb_commit(cb, enc), "commit"); check_rc(bc_cb_wait(cb, &t0, &t1), "wait");
            dump_floats(f, bo, tot);
        }
        free(a); free(b); free(c); free(d); free(e);
        bc_release(ba); bc_release(bb); bc_release(bc); bc_release(bd); bc_release(be); bc_release(bo); bc_release(p);
    }
    // 3. dory2_gdp_conv (n=8, m_vd=96, m_kd=48, kd=16 -> cd=160)
    {
        rng_state = 303u;
        uint32_t n = 8, m_vd = 96, m_kd = 48, kd = 16, cd = m_vd + m_kd + kd;
        float *v0=malloc(n*m_vd*4), *k0=malloc(n*m_kd*4), *q0=malloc(n*kd*4), *cw=malloc(cd*16), *st=malloc(cd*12);
        fill_rand(v0, n*m_vd, 1.0f); fill_rand(k0, n*m_kd, 1.0f); fill_rand(q0, n*kd, 1.0f);
        fill_rand(cw, cd*4, 0.5f); fill_rand(st, cd*3, 1.0f);
        uint64_t bv=mkbuf(dev,v0,n*m_vd*4), bk=mkbuf(dev,k0,n*m_kd*4), bq=mkbuf(dev,q0,n*kd*4);
        uint64_t bcw=mkbuf(dev,cw,cd*16), bst=mkbuf(dev,st,cd*12), bo=mkbuf(dev,NULL,n*cd*4);
        uint64_t p = mkpipe(dev, lib, "dory2_gdp_conv");
        uint64_t cb=0, enc=0; check_rc(bc_cb_begin(q, &cb, &enc), "cb");
        check_rc(bc_enc_pipeline(enc, p), "pipe");
        check_rc(bc_enc_buffer(enc, 0, bv, 0), "b0"); check_rc(bc_enc_buffer(enc, 1, bk, 0), "b1");
        check_rc(bc_enc_buffer(enc, 2, bq, 0), "b2"); check_rc(bc_enc_buffer(enc, 3, bcw, 0), "b3");
        check_rc(bc_enc_buffer(enc, 4, bst, 0), "b4"); check_rc(bc_enc_buffer(enc, 5, bo, 0), "b5");
        uint32_t par[4] = {n, m_vd, m_kd, kd};
        check_rc(bc_enc_u32s(enc, 6, par, 4), "par");
        check_rc(bc_enc_dispatch(enc, (cd + 255) / 256, 1, 1, 256, 1, 1), "disp");
        uint64_t t0=0, t1=0; check_rc(bc_cb_commit(cb, enc), "commit"); check_rc(bc_cb_wait(cb, &t0, &t1), "wait");
        dump_floats(f, bo, n*cd);
        dump_floats(f, bst, cd*3);
        free(v0); free(k0); free(q0); free(cw); free(st);
        bc_release(bv); bc_release(bk); bc_release(bq); bc_release(bcw); bc_release(bst); bc_release(bo); bc_release(p);
    }
    // 4. dory2_gdp_recur (n=1 and n=8, exact Dory2 dims sk=64, sv=32, hk=2, hv=24, m=3)
    for (int test_idx = 0; test_idx < 2; test_idx++) {
        rng_state = 404u + (uint32_t)test_idx;
        uint32_t n = test_idx == 0 ? 1u : 8u;
        uint32_t sk = 64, sv = 32, hk = 2, hv = 24, m = 3;
        uint32_t kd = hk*sk, vd = hv*sv, cd = m*vd + (m+1)*kd;
        float *cv=malloc(n*cd*4), *ar=malloc(n*hv*4), *br=malloc(n*m*hv*4), *z=malloc(n*vd*4);
        float *sa=malloc(hv*4), *dt=malloc(hv*4), *st=malloc(hv*sv*sk*4);
        fill_rand(cv, n*cd, 1.0f); fill_rand(ar, n*hv, 1.0f); fill_rand(br, n*m*hv, 1.0f);
        fill_rand(z, n*vd, 1.0f); fill_rand(dt, hv, 0.5f); fill_rand(st, hv*sv*sk, 0.2f);
        for (uint32_t h = 0; h < hv; h++) sa[h] = -0.05f - 0.1f * (float)(h % 5);
        uint64_t bcv=mkbuf(dev,cv,n*cd*4), bar=mkbuf(dev,ar,n*hv*4), bbr=mkbuf(dev,br,n*m*hv*4);
        uint64_t bz=mkbuf(dev,z,n*vd*4), bsa=mkbuf(dev,sa,hv*4), bdt=mkbuf(dev,dt,hv*4);
        uint64_t bst=mkbuf(dev,st,hv*sv*sk*4), bo=mkbuf(dev,NULL,n*vd*4);
        uint64_t p = mkpipe(dev, lib, "dory2_gdp_recur");
        uint64_t cb=0, enc=0; check_rc(bc_cb_begin(q, &cb, &enc), "cb");
        check_rc(bc_enc_pipeline(enc, p), "pipe");
        check_rc(bc_enc_buffer(enc, 0, bcv, 0), "b0"); check_rc(bc_enc_buffer(enc, 1, bar, 0), "b1");
        check_rc(bc_enc_buffer(enc, 2, bbr, 0), "b2"); check_rc(bc_enc_buffer(enc, 3, bz, 0), "b3");
        check_rc(bc_enc_buffer(enc, 4, bsa, 0), "b4"); check_rc(bc_enc_buffer(enc, 5, bdt, 0), "b5");
        check_rc(bc_enc_buffer(enc, 6, bst, 0), "b6"); check_rc(bc_enc_buffer(enc, 7, bo, 0), "b7");
        uint32_t par[6] = {n, sk, sv, hk, hv, m};
        check_rc(bc_enc_u32s(enc, 8, par, 6), "par");
        check_rc(bc_enc_dispatch(enc, hv, 1, 1, 128, 1, 1), "disp");
        uint64_t t0=0, t1=0; check_rc(bc_cb_commit(cb, enc), "commit"); check_rc(bc_cb_wait(cb, &t0, &t1), "wait");
        dump_floats(f, bo, n*vd);
        dump_floats(f, bst, hv*sv*sk);
        free(cv); free(ar); free(br); free(z); free(sa); free(dt); free(st);
        bc_release(bcv); bc_release(bar); bc_release(bbr); bc_release(bz); bc_release(bsa); bc_release(bdt); bc_release(bst); bc_release(bo); bc_release(p);
    }
    // 5. dory2_group_rmsnorm (n=4, groups=8, gdim=384)
    {
        rng_state = 505u;
        uint32_t n = 4, G = 8, gd = 384, tot = G*gd;
        float *x=malloc(n*tot*4), *w=malloc(tot*4);
        fill_rand(x, n*tot, 1.5f); fill_rand(w, tot, 1.0f);
        uint64_t bx=mkbuf(dev,x,n*tot*4), bw=mkbuf(dev,w,tot*4), bo=mkbuf(dev,NULL,n*tot*4);
        uint64_t p = mkpipe(dev, lib, "dory2_group_rmsnorm");
        uint64_t cb=0, enc=0; check_rc(bc_cb_begin(q, &cb, &enc), "cb");
        check_rc(bc_enc_pipeline(enc, p), "pipe");
        check_rc(bc_enc_buffer(enc, 0, bx, 0), "b0"); check_rc(bc_enc_buffer(enc, 1, bw, 0), "b1");
        check_rc(bc_enc_buffer(enc, 2, bo, 0), "b2");
        uint32_t par[4] = {n, G, gd, f32u(1e-5f)};
        check_rc(bc_enc_u32s(enc, 3, par, 4), "par");
        check_rc(bc_enc_dispatch(enc, n*G, 1, 1, 256, 1, 1), "disp");
        uint64_t t0=0, t1=0; check_rc(bc_cb_commit(cb, enc), "commit"); check_rc(bc_cb_wait(cb, &t0, &t1), "wait");
        dump_floats(f, bo, n*tot);
        free(x); free(w); bc_release(bx); bc_release(bw); bc_release(bo); bc_release(p);
    }
    // 6. dory2_kv_store (n=3, G=8, D=128, cap=16)
    {
        rng_state = 606u;
        uint32_t n = 3, G = 8, D = 128, cap = 16;
        float *k=malloc(n*G*D*4), *v=malloc(n*G*D*4);
        fill_rand(k, n*G*D, 2.0f); fill_rand(v, n*G*D, 2.0f);
        uint32_t rb[3] = {2*D, 5*D, 11*D};
        uint64_t bk=mkbuf(dev,k,n*G*D*4), bv=mkbuf(dev,v,n*G*D*4);
        uint64_t bkc=mkbuf(dev,NULL,G*cap*D*2), bvc=mkbuf(dev,NULL,G*cap*D*2);
        uint64_t brb=mkbuf(dev,rb,sizeof rb);
        // Zero caches
        uint8_t *z=calloc(G*cap*D*2, 1);
        check_rc(bc_buffer_write(bkc, 0, z, G*cap*D*2), "z1");
        check_rc(bc_buffer_write(bvc, 0, z, G*cap*D*2), "z2");
        free(z);
        uint64_t p = mkpipe(dev, lib, "dory2_kv_store");
        uint64_t cb=0, enc=0; check_rc(bc_cb_begin(q, &cb, &enc), "cb");
        check_rc(bc_enc_pipeline(enc, p), "pipe");
        check_rc(bc_enc_buffer(enc, 0, bk, 0), "b0"); check_rc(bc_enc_buffer(enc, 1, bv, 0), "b1");
        check_rc(bc_enc_buffer(enc, 2, bkc, 0), "b2"); check_rc(bc_enc_buffer(enc, 3, bvc, 0), "b3");
        check_rc(bc_enc_buffer(enc, 4, brb, 0), "b4");
        uint32_t par[4] = {n, G, D, cap*D};
        check_rc(bc_enc_u32s(enc, 5, par, 4), "par");
        check_rc(bc_enc_dispatch(enc, (G*(D/2)+63)/64, n, 1, 64, 1, 1), "disp");
        uint64_t t0=0, t1=0; check_rc(bc_cb_commit(cb, enc), "commit"); check_rc(bc_cb_wait(cb, &t0, &t1), "wait");
        dump_u16s(f, bkc, G*cap*D);
        dump_u16s(f, bvc, G*cap*D);
        free(k); free(v); bc_release(bk); bc_release(bv); bc_release(bkc); bc_release(bvc); bc_release(brb); bc_release(p);
    }

    bc_release(lib); bc_release(q); bc_release(dev);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s out.bin\n", argv[0]); return 1; }
    run_all(argv[1]);
    return 0;
}
