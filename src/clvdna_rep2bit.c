/*
 * clvdna_rep2bit.c — Zero compile-time dependency C11 lossless (ACGT-only) 2-bit DNA
 * repeat / reverse-complement / sticky 1-bp SNP literal coder (CLV2R1).
 *
 * Runtime requirement: libzstd.so.1 (loaded dynamically via dlopen) + POSIX clock_gettime.
 * Note on losslessness: read_fasta_bases() strips FASTA headers, newlines, case, N, and
 * IUPAC codes; round-trip verification checks exact equality of the ACGT-only base array.
 *
 * Build:
 *   gcc -O3 -std=c11 -Wall -Wextra -Werror -o bin/clvdna_rep2bit src/clvdna_rep2bit.c -ldl
 *
 * Usage:
 *   ./bin/clvdna_rep2bit selftest
 *   ./bin/clvdna_rep2bit bench <file1.fasta> [file2.fasta ...] [--level N]
 */

#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_BASES_CAP (256u * 1024u * 1024u)   /* 256 Mbp decoder safety cap */
#define MAX_STREAM_CAP (256u * 1024u * 1024u)  /* 256 MiB per stream safety cap */
#define K_BP 12
#define HT_BITS 20
#define HT_SIZE (1u << HT_BITS)
#define MAX_DIST 16777215u  /* 16 Mbp window */
#define MAX_SUBS 32
#define FLAG_RC 1u
#define FLAG_FUZZY 2u
#define FLAG_RAW_ZSTD 4u /* 1-bit MDL fallback: raw 2-bit packed DNA compressed with zstd */

/* ---- Dynamic libzstd loader (zero compile-time dependency) ---- */
typedef size_t (*zstd_compress_fn)(void *, size_t, const void *, size_t, int);
typedef size_t (*zstd_decompress_fn)(void *, size_t, const void *, size_t);
typedef size_t (*zstd_bound_fn)(size_t);
typedef unsigned (*zstd_iserr_fn)(size_t);

static void               *g_zstd_h = NULL;
static zstd_compress_fn   g_zstd_c = NULL;
static zstd_decompress_fn g_zstd_d = NULL;
static zstd_bound_fn      g_zstd_b = NULL;
static zstd_iserr_fn      g_zstd_e = NULL;

static int load_zstd(void) {
    const char *names[] = {
        "libzstd.so.1",
        "/usr/lib/x86_64-linux-gnu/libzstd.so.1",
        "/usr/lib/aarch64-linux-gnu/libzstd.so.1",
        NULL
    };
    for (int i = 0; names[i] && !g_zstd_h; i++) g_zstd_h = dlopen(names[i], RTLD_LAZY);
    if (!g_zstd_h) return 0;
    /* Use memcpy to satisfy strict ISO C11 function-pointer conversion rules */
    void *sc = dlsym(g_zstd_h, "ZSTD_compress");
    void *sd = dlsym(g_zstd_h, "ZSTD_decompress");
    void *sb = dlsym(g_zstd_h, "ZSTD_compressBound");
    void *se = dlsym(g_zstd_h, "ZSTD_isError");
    memcpy(&g_zstd_c, &sc, sizeof(sc));
    memcpy(&g_zstd_d, &sd, sizeof(sd));
    memcpy(&g_zstd_b, &sb, sizeof(sb));
    memcpy(&g_zstd_e, &se, sizeof(se));
    return (g_zstd_c && g_zstd_d && g_zstd_b && g_zstd_e);
}

static void unload_zstd(void) {
    if (g_zstd_h) { dlclose(g_zstd_h); g_zstd_h = NULL; }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ---- Growable byte buffer (overflow- & OOM-checked) ---- */
typedef struct { uint8_t *d; size_t len, cap; } buf_t;
static void buf_res(buf_t *b, size_t need) {
    if (need > SIZE_MAX - b->len) { fprintf(stderr, "buffer overflow\n"); exit(1); }
    if (b->len + need <= b->cap) return;
    size_t target = b->len + need;
    size_t nc = b->cap ? b->cap : 4096;
    while (nc < target) {
        if (nc > SIZE_MAX / 2) { nc = target; break; }
        nc *= 2;
    }
    uint8_t *nd = (uint8_t *)realloc(b->d, nc);
    if (!nd) { fprintf(stderr, "OOM\n"); exit(1); }
    b->d = nd;
    b->cap = nc;
}
static inline void buf_u8(buf_t *b, uint8_t v) { buf_res(b, 1); b->d[b->len++] = v; }
static inline void buf_var(buf_t *b, uint32_t v) {
    buf_res(b, 5);
    while (v >= 0x80u) { b->d[b->len++] = (uint8_t)((v & 0x7Fu) | 0x80u); v >>= 7; }
    b->d[b->len++] = (uint8_t)v;
}

/* Strict bounds- & overflow-safe varint reader (zero C11 shift UB!). Returns 0 on OK, -1 on error. */
static inline int read_var_checked(const uint8_t *p, size_t n, size_t *pos, uint32_t *out) {
    if (!p && n > 0) return -1;
    uint32_t v = 0;
    unsigned sh = 0;
    for (;;) {
        if (*pos >= n) return -1; /* truncated */
        uint8_t c = p[(*pos)++];
        uint32_t payload = (uint32_t)(c & 0x7Fu);
        if (sh == 28u && payload > 0x0Fu) return -1; /* uint32 overflow */
        v |= payload << sh;
        if (!(c & 0x80u)) { *out = v; return 0; }
        if (sh >= 28u) return -1; /* > 5 bytes: malformed */
        sh += 7u;
    }
}

/* ---- 2-bit bit-writer / bounds-checked reader ---- */
typedef struct { buf_t b; uint8_t cur; int bits; } bw_t;
static inline void bw_base(bw_t *w, uint8_t v) {
    w->cur = (uint8_t)((w->cur << 2) | (v & 3u));
    w->bits += 2;
    if (w->bits == 8) { buf_u8(&w->b, w->cur); w->cur = 0; w->bits = 0; }
}
static inline void bw_flush(bw_t *w) {
    if (w->bits > 0) { buf_u8(&w->b, (uint8_t)(w->cur << (8 - w->bits))); w->cur = 0; w->bits = 0; }
}
typedef struct { const uint8_t *d; size_t n, bi; int shift; } br_t;
static inline int br_base_checked(br_t *r, uint8_t *out) {
    if (!r->d || r->bi >= r->n) return -1;
    *out = (uint8_t)((r->d[r->bi] >> r->shift) & 3u);
    if (r->shift == 0) { r->shift = 6; r->bi++; } else { r->shift -= 2; }
    return 0;
}

/* ---- Pure ACGT FASTA reader (checked syscalls, allocs, and size cap) ---- */
static uint8_t *read_fasta_bases(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { perror("fseek"); fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { perror("ftell"); fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { perror("fseek"); fclose(f); return NULL; }
    size_t usz = (size_t)sz;
    uint8_t *raw = (uint8_t *)malloc(usz ? usz : 1);
    if (!raw) { fprintf(stderr, "OOM\n"); fclose(f); return NULL; }
    size_t nr = usz ? fread(raw, 1, usz, f) : 0;
    if (ferror(f)) { perror("fread"); free(raw); fclose(f); return NULL; }
    fclose(f);
    uint8_t *b = (uint8_t *)malloc(nr ? nr : 1);
    if (!b) { fprintf(stderr, "OOM\n"); free(raw); return NULL; }
    size_t n = 0;
    int in_hdr = 0;
    for (size_t i = 0; i < nr; i++) {
        uint8_t c = raw[i];
        if (c == '>') { in_hdr = 1; continue; }
        if (in_hdr) { if (c == '\n') in_hdr = 0; continue; }
        switch (c) {
            case 'A': case 'a': b[n++] = 0; break;
            case 'C': case 'c': b[n++] = 1; break;
            case 'G': case 'g': b[n++] = 2; break;
            case 'T': case 't': b[n++] = 3; break;
            default: break;
        }
    }
    free(raw);
    if (n > MAX_BASES_CAP) {
        fprintf(stderr, "input too large (%zu bp > cap %u)\n", n, MAX_BASES_CAP);
        free(b);
        return NULL;
    }
    *out_n = n;
    return b;
}

static uint8_t *pack_2bit(const uint8_t *bases, size_t n, size_t *out_bytes) {
    size_t nb = (n + 3u) / 4u;
    uint8_t *p = (uint8_t *)calloc(nb ? nb : 1, 1);
    if (!p) { fprintf(stderr, "OOM\n"); exit(1); }
    for (size_t i = 0; i < n; i++) {
        p[i >> 2] |= (uint8_t)((bases[i] & 3u) << (6u - ((i & 3u) << 1)));
    }
    *out_bytes = nb;
    return p;
}

static inline uint32_t hash24(uint32_t k) {
    return ((k * 2654435761u) >> (32 - HT_BITS)) & (HT_SIZE - 1u);
}
static inline uint32_t revcomp12(uint32_t k) {
    uint32_t rc = 0;
    for (int i = 0; i < K_BP; i++) { rc = (rc << 2) | ((k & 3u) ^ 3u); k >>= 2; }
    return rc;
}

enum { OP_LIT = 0, OP_FWD = 1, OP_RC = 2 };

typedef struct {
    uint32_t n_bases;
    uint32_t s_raw[5];
    uint32_t s_cmp[5];
    uint8_t *blob;
    size_t   total_bytes;
} rep_archive_t;

static void free_archive(rep_archive_t *a) { free(a->blob); memset(a, 0, sizeof(*a)); }

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t extend_fwd(
    const uint8_t *seq, uint32_t n, uint32_t i, uint32_t j,
    int use_fuzzy, uint32_t *sub_off, uint8_t *sub_alt, uint32_t *out_ns
) {
    uint32_t len = 0, ns = 0, max_len = n - i;
    while (len < max_len) {
        if (seq[i + len] == seq[j + len]) { len++; continue; }
        if (!use_fuzzy || ns >= MAX_SUBS || len < 10) break;
        uint32_t run = 0, rem = max_len - len - 1;
        uint32_t lim = rem < 10 ? rem : 10;
        while (run < lim && seq[i + len + 1 + run] == seq[j + len + 1 + run]) run++;
        if (run < 10) break;
        sub_off[ns] = len;
        sub_alt[ns] = seq[i + len];
        ns++;
        len += 1 + run;
    }
    *out_ns = ns;
    return len;
}

static uint32_t extend_rc(
    const uint8_t *seq, uint32_t n, uint32_t i, uint32_t j_end,
    int use_fuzzy, uint32_t *sub_off, uint8_t *sub_alt, uint32_t *out_ns
) {
    uint32_t len = 0, ns = 0;
    uint32_t max_len = n - i;
    if (j_end + 1 < max_len) max_len = j_end + 1;
    while (len < max_len) {
        if (seq[i + len] == (uint8_t)(seq[j_end - len] ^ 3u)) { len++; continue; }
        if (!use_fuzzy || ns >= MAX_SUBS || len < 10) break;
        uint32_t run = 0, rem = max_len - len - 1;
        uint32_t lim = rem < 10 ? rem : 10;
        while (run < lim && seq[i + len + 1 + run] == (uint8_t)(seq[j_end - len - 1 - run] ^ 3u)) run++;
        if (run < 10) break;
        sub_off[ns] = len;
        sub_alt[ns] = seq[i + len];
        ns++;
        len += 1 + run;
    }
    *out_ns = ns;
    return len;
}

static rep_archive_t encode_rep2bit(const uint8_t *seq, uint32_t n, int use_rc, int use_fuzzy, int zlevel) {
    uint32_t *ht_f0 = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));
    uint32_t *ht_f1 = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));
    uint32_t *ht_r0 = use_rc ? (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t)) : NULL;
    uint32_t *ht_r1 = use_rc ? (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t)) : NULL;
    if (!ht_f0 || !ht_f1 || (use_rc && (!ht_r0 || !ht_r1))) { fprintf(stderr, "OOM\n"); exit(1); }
    memset(ht_f0, 0xFF, HT_SIZE * sizeof(uint32_t));
    memset(ht_f1, 0xFF, HT_SIZE * sizeof(uint32_t));
    if (use_rc) {
        memset(ht_r0, 0xFF, HT_SIZE * sizeof(uint32_t));
        memset(ht_r1, 0xFF, HT_SIZE * sizeof(uint32_t));
    }

    buf_t s_ops = {0}, s_lens = {0}, s_dists = {0}, s_subs = {0};
    bw_t  s_raw = {0};
    uint32_t lit_start = 0, lit_len = 0;
    uint32_t tmp_so[MAX_SUBS], best_so[MAX_SUBS];
    uint8_t  tmp_sa[MAX_SUBS], best_sa[MAX_SUBS];

    uint32_t i = 0;
    while (i < n) {
        int best_op = 0;
        uint32_t best_len = 0, best_dist = 0, best_ns = 0;
        int64_t best_score = 0;

        if (n - i >= K_BP) {
            uint32_t k = 0;
            for (int t = 0; t < K_BP; t++) k = (k << 2) | seq[i + t];
            uint32_t hf = hash24(k);
            uint32_t cands[2] = {ht_f0[hf], ht_f1[hf]};
            for (int c = 0; c < 2; c++) {
                uint32_t j = cands[c];
                if (j == 0xFFFFFFFFu || j >= i || i - j > MAX_DIST) continue;
                uint32_t ns = 0;
                uint32_t ml = extend_fwd(seq, n, i, j, use_fuzzy, tmp_so, tmp_sa, &ns);
                if (ml >= 15) {
                    int64_t sc = (int64_t)ml * 2 - (20 + (int64_t)ns * 10);
                    if (sc > best_score) {
                        best_score = sc; best_op = OP_FWD; best_len = ml; best_dist = i - j; best_ns = ns;
                        memcpy(best_so, tmp_so, ns * sizeof(uint32_t));
                        memcpy(best_sa, tmp_sa, ns);
                    }
                }
            }
            if (use_rc) {
                uint32_t hr = hash24(k);
                uint32_t rcands[2] = {ht_r0[hr], ht_r1[hr]};
                for (int c = 0; c < 2; c++) {
                    uint32_t je = rcands[c];
                    if (je == 0xFFFFFFFFu || je >= i || i - je > MAX_DIST) continue;
                    uint32_t ns = 0;
                    uint32_t ml = extend_rc(seq, n, i, je, use_fuzzy, tmp_so, tmp_sa, &ns);
                    if (ml >= 15) {
                        int64_t sc = (int64_t)ml * 2 - (22 + (int64_t)ns * 10);
                        if (sc > best_score) {
                            best_score = sc; best_op = OP_RC; best_len = ml; best_dist = i - je; best_ns = ns;
                            memcpy(best_so, tmp_so, ns * sizeof(uint32_t));
                            memcpy(best_sa, tmp_sa, ns);
                        }
                    }
                }
            }
        }

        if (best_op != 0) {
            if (lit_len > 0) {
                buf_u8(&s_ops, OP_LIT);
                buf_var(&s_lens, lit_len);
                for (uint32_t p = lit_start; p < lit_start + lit_len; p++) bw_base(&s_raw, seq[p]);
                lit_len = 0;
            }
            buf_u8(&s_ops, (uint8_t)best_op);
            buf_var(&s_lens, best_len);
            buf_var(&s_dists, best_dist);
            if (use_fuzzy) {
                buf_var(&s_subs, best_ns);
                uint32_t prev = 0;
                for (uint32_t s = 0; s < best_ns; s++) {
                    buf_var(&s_subs, best_so[s] - prev);
                    prev = best_so[s] + 1;
                    bw_base(&s_raw, best_sa[s]);
                }
            }
            /* Overflow-safe bound: only index positions p where p + K_BP <= n */
            uint32_t max_p = (n >= K_BP) ? (n - K_BP) : 0;
            uint32_t lim = (i + best_len <= max_p) ? (i + best_len) : max_p;
            for (uint32_t p = i; p < lim; p += 2) {
                uint32_t kp = 0;
                for (int t = 0; t < K_BP; t++) kp = (kp << 2) | seq[p + t];
                uint32_t hf = hash24(kp);
                ht_f1[hf] = ht_f0[hf]; ht_f0[hf] = p;
                if (use_rc) {
                    uint32_t hr = hash24(revcomp12(kp));
                    ht_r1[hr] = ht_r0[hr]; ht_r0[hr] = p + K_BP - 1;
                }
            }
            i += best_len;
        } else {
            if (n - i >= K_BP) {
                uint32_t kp = 0;
                for (int t = 0; t < K_BP; t++) kp = (kp << 2) | seq[i + t];
                uint32_t hf = hash24(kp);
                ht_f1[hf] = ht_f0[hf]; ht_f0[hf] = i;
                if (use_rc) {
                    uint32_t hr = hash24(revcomp12(kp));
                    ht_r1[hr] = ht_r0[hr]; ht_r0[hr] = i + K_BP - 1;
                }
            }
            if (lit_len == 0) lit_start = i;
            lit_len++;
            i++;
        }
    }
    if (lit_len > 0) {
        buf_u8(&s_ops, OP_LIT);
        buf_var(&s_lens, lit_len);
        for (uint32_t p = lit_start; p < lit_start + lit_len; p++) bw_base(&s_raw, seq[p]);
    }
    bw_flush(&s_raw);

    free(ht_f0); free(ht_f1);
    if (use_rc) { free(ht_r0); free(ht_r1); }

    buf_t *streams[5] = {&s_ops, &s_lens, &s_dists, &s_subs, &s_raw.b};
    uint8_t *cbufs[5] = {0};
    rep_archive_t arch = {0};
    arch.n_bases = n;
    size_t body = 0;
    for (int s = 0; s < 5; s++) {
        if (streams[s]->len > MAX_STREAM_CAP) { fprintf(stderr, "stream exceeds cap\n"); exit(1); }
        arch.s_raw[s] = (uint32_t)streams[s]->len;
        if (streams[s]->len == 0) { arch.s_cmp[s] = 0; continue; }
        size_t cap = g_zstd_b(streams[s]->len);
        cbufs[s] = (uint8_t *)malloc(cap);
        if (!cbufs[s]) { fprintf(stderr, "OOM\n"); exit(1); }
        size_t cs = g_zstd_c(cbufs[s], cap, streams[s]->d, streams[s]->len, zlevel);
        if (g_zstd_e(cs) || cs > UINT32_MAX) { fprintf(stderr, "zstd compress failed\n"); exit(1); }
        arch.s_cmp[s] = (uint32_t)cs;
        body += cs;
    }
    arch.total_bytes = 56u + body;
    arch.blob = (uint8_t *)malloc(arch.total_bytes);
    if (!arch.blob) { fprintf(stderr, "OOM\n"); exit(1); }
    memcpy(arch.blob, "CLV2R1\0\0", 8);
    write_u32_le(arch.blob + 8, (uint32_t)((use_rc ? 1u : 0u) | (use_fuzzy ? 2u : 0u)));
    write_u32_le(arch.blob + 12, n);
    size_t off = 56u;
    for (int s = 0; s < 5; s++) {
        write_u32_le(arch.blob + 16 + s * 4, arch.s_raw[s]);
        write_u32_le(arch.blob + 36 + s * 4, arch.s_cmp[s]);
        if (arch.s_cmp[s] > 0) memcpy(arch.blob + off, cbufs[s], arch.s_cmp[s]);
        off += arch.s_cmp[s];
        free(cbufs[s]);
        free(streams[s]->d);
    }
    return arch;
}

/* 1-bit MDL fallback helper: packs raw 2-bit DNA into stream 4 (streams 0..3 empty). */
static rep_archive_t encode_raw_zstd(const uint8_t *seq, uint32_t n, int zlevel) {
    size_t pk_bytes = 0;
    uint8_t *pk = pack_2bit(seq, n, &pk_bytes);
    if (pk_bytes > MAX_STREAM_CAP) { fprintf(stderr, "stream exceeds cap\n"); free(pk); exit(1); }
    rep_archive_t arch = {0};
    arch.n_bases = n;
    arch.s_raw[4] = (uint32_t)pk_bytes;
    uint8_t *cbuf = NULL;
    size_t cs = 0;
    if (pk_bytes > 0) {
        size_t cap = g_zstd_b(pk_bytes);
        cbuf = (uint8_t *)malloc(cap);
        if (!cbuf) { fprintf(stderr, "OOM\n"); free(pk); exit(1); }
        cs = g_zstd_c(cbuf, cap, pk, pk_bytes, zlevel);
        if (g_zstd_e(cs) || cs > UINT32_MAX) { fprintf(stderr, "zstd compress failed\n"); free(cbuf); free(pk); exit(1); }
    }
    free(pk);
    arch.s_cmp[4] = (uint32_t)cs;
    arch.total_bytes = 56u + cs;
    arch.blob = (uint8_t *)malloc(arch.total_bytes);
    if (!arch.blob) { fprintf(stderr, "OOM\n"); free(cbuf); exit(1); }
    memcpy(arch.blob, "CLV2R1\0\0", 8);
    write_u32_le(arch.blob + 8, FLAG_RAW_ZSTD);
    write_u32_le(arch.blob + 12, n);
    for (int s = 0; s < 5; s++) {
        write_u32_le(arch.blob + 16 + s * 4, arch.s_raw[s]);
        write_u32_le(arch.blob + 36 + s * 4, arch.s_cmp[s]);
    }
    if (cs > 0) memcpy(arch.blob + 56u, cbuf, cs);
    free(cbuf);
    return arch;
}

/* Real 1-bit MDL selector: picks strictly smaller archive between rep2bit and raw zstd. */
static rep_archive_t encode_mdl2bit(const uint8_t *seq, uint32_t n, int use_rc, int use_fuzzy, int zlevel, int *used_fallback) {
    rep_archive_t r = encode_rep2bit(seq, n, use_rc, use_fuzzy, zlevel);
    rep_archive_t z = encode_raw_zstd(seq, n, zlevel);
    if (z.total_bytes < r.total_bytes) {
        free_archive(&r);
        if (used_fallback) *used_fallback = 1;
        return z;
    }
    free_archive(&z);
    if (used_fallback) *used_fallback = 0;
    return r;
}

/* Fully hardened decoder: returns NULL cleanly (zero crash, zero UB, zero leak) on ANY bad input! */
static uint8_t *decode_rep2bit(const uint8_t *blob, size_t blob_len, uint32_t *out_n) {
    if (!blob || !out_n || blob_len < 56u || memcmp(blob, "CLV2R1\0\0", 8) != 0) return NULL;
    uint32_t flags = read_u32_le(blob + 8);
    if (flags & ~(FLAG_RC | FLAG_FUZZY | FLAG_RAW_ZSTD)) return NULL;
    if ((flags & FLAG_RAW_ZSTD) && (flags & (FLAG_RC | FLAG_FUZZY))) return NULL;
    int use_rc = (int)(flags & FLAG_RC);
    int use_fuzzy = (int)((flags & FLAG_FUZZY) != 0);
    uint32_t n = read_u32_le(blob + 12);
    if (n > MAX_BASES_CAP) return NULL;

    /* Fast path: 1-bit MDL raw 2-bit packed DNA fallback */
    if (flags == FLAG_RAW_ZSTD) {
        for (int s = 0; s < 4; s++) {
            if (read_u32_le(blob + 16 + s * 4) != 0 || read_u32_le(blob + 36 + s * 4) != 0) return NULL;
        }
        size_t need_pk = ((size_t)n + 3u) / 4u;
        uint32_t r4 = read_u32_le(blob + 16 + 16);
        uint32_t c4 = read_u32_le(blob + 36 + 16);
        if ((size_t)r4 != need_pk || r4 > MAX_STREAM_CAP) return NULL;
        if (r4 == 0) {
            if (c4 != 0 || blob_len != 56u) return NULL;
            uint8_t *empty_out = (uint8_t *)malloc(1);
            if (!empty_out) return NULL;
            *out_n = 0;
            return empty_out;
        }
        if (c4 == 0 || c4 > blob_len - 56u || 56u + (size_t)c4 != blob_len) return NULL;
        uint8_t *pk = (uint8_t *)malloc(r4);
        if (!pk) return NULL;
        size_t got = g_zstd_d(pk, r4, blob + 56u, c4);
        if (g_zstd_e(got) || got != r4) { free(pk); return NULL; }
        uint8_t *out_raw = (uint8_t *)malloc(n ? n : 1);
        if (!out_raw) { free(pk); return NULL; }
        for (uint32_t i = 0; i < n; i++) {
            out_raw[i] = (uint8_t)((pk[i >> 2] >> (6u - ((i & 3u) << 1))) & 3u);
        }
        free(pk);
        *out_n = n;
        return out_raw;
    }

    uint8_t *raw[5] = {0};
    uint32_t rlen[5] = {0};
    uint8_t *out = NULL;
    size_t off = 56u;

    for (int s = 0; s < 5; s++) {
        rlen[s] = read_u32_le(blob + 16 + s * 4);
        uint32_t cl = read_u32_le(blob + 36 + s * 4);
        if (rlen[s] > MAX_STREAM_CAP) goto fail;
        if (rlen[s] == 0 && cl != 0) goto fail;
        if (off > blob_len || cl > blob_len - off) goto fail;
        if (rlen[s] > 0) {
            if (cl == 0) goto fail;
            raw[s] = (uint8_t *)malloc(rlen[s]);
            if (!raw[s]) goto fail;
            size_t got = g_zstd_d(raw[s], rlen[s], blob + off, cl);
            if (g_zstd_e(got) || got != rlen[s]) goto fail;
        }
        off += cl;
    }
    if (off != blob_len) goto fail; /* reject trailing garbage */

    out = (uint8_t *)malloc(n ? n : 1);
    if (!out) goto fail;

    size_t p_op = 0, p_len = 0, p_dist = 0, p_sub = 0;
    br_t br = {raw[4], rlen[4], 0, 6};
    uint32_t oi = 0;

    while (p_op < rlen[0]) {
        uint8_t op = raw[0][p_op++];
        if (op > OP_RC) goto fail;
        if (op == OP_RC && !use_rc) goto fail;
        uint32_t len = 0;
        if (read_var_checked(raw[1], rlen[1], &p_len, &len) != 0) goto fail;
        if (len > n - oi) goto fail;

        if (op == OP_LIT) {
            for (uint32_t k = 0; k < len; k++) {
                uint8_t bv = 0;
                if (br_base_checked(&br, &bv) != 0) goto fail;
                out[oi + k] = bv;
            }
            oi += len;
        } else {
            uint32_t dist = 0;
            if (read_var_checked(raw[2], rlen[2], &p_dist, &dist) != 0) goto fail;
            if (dist == 0 || dist > oi) goto fail;
            uint32_t ns = 0;
            if (use_fuzzy) {
                if (read_var_checked(raw[3], rlen[3], &p_sub, &ns) != 0) goto fail;
                if (ns > len) goto fail;
            }
            uint32_t s_idx = 0, next_sub = 0xFFFFFFFFu, pos_acc = 0;
            if (s_idx < ns) {
                uint32_t d = 0;
                if (read_var_checked(raw[3], rlen[3], &p_sub, &d) != 0) goto fail;
                if (d >= len) goto fail;
                pos_acc = d;
                next_sub = pos_acc;
            }
            if (op == OP_FWD) {
                uint32_t j = oi - dist;
                for (uint32_t k = 0; k < len; k++) {
                    if (k == next_sub) {
                        uint8_t bv = 0;
                        if (br_base_checked(&br, &bv) != 0) goto fail;
                        out[oi + k] = bv;
                        s_idx++;
                        if (s_idx < ns) {
                            uint32_t d = 0;
                            if (read_var_checked(raw[3], rlen[3], &p_sub, &d) != 0) goto fail;
                            if (d >= len - pos_acc - 1u) goto fail;
                            pos_acc += 1u + d;
                            next_sub = pos_acc;
                        } else {
                            next_sub = 0xFFFFFFFFu;
                        }
                    } else {
                        out[oi + k] = out[j + k];
                    }
                }
            } else { /* OP_RC */
                uint32_t je = oi - dist;
                if (len > je + 1u) goto fail;
                for (uint32_t k = 0; k < len; k++) {
                    if (k == next_sub) {
                        uint8_t bv = 0;
                        if (br_base_checked(&br, &bv) != 0) goto fail;
                        out[oi + k] = bv;
                        s_idx++;
                        if (s_idx < ns) {
                            uint32_t d = 0;
                            if (read_var_checked(raw[3], rlen[3], &p_sub, &d) != 0) goto fail;
                            if (d >= len - pos_acc - 1u) goto fail;
                            pos_acc += 1u + d;
                            next_sub = pos_acc;
                        } else {
                            next_sub = 0xFFFFFFFFu;
                        }
                    } else {
                        out[oi + k] = (uint8_t)(out[je - k] ^ 3u);
                    }
                }
            }
            oi += len;
        }
    }
    if (oi != n) goto fail;
    if (p_len != rlen[1] || p_dist != rlen[2] || p_sub != rlen[3]) goto fail;
    /* Require raw2 consumed up to final padding byte */
    size_t used_raw2 = br.bi + ((br.shift != 6) ? 1u : 0u);
    if (used_raw2 != rlen[4]) goto fail;

    for (int s = 0; s < 5; s++) free(raw[s]);
    *out_n = n;
    return out;

fail:
    free(out);
    for (int s = 0; s < 5; s++) free(raw[s]);
    return NULL;
}

/* ---- Built-in 0B round-trip + malformed-input security self-test ---- */
static int run_selftest(void) {
    /* 1. Synthetic DNA with exact tandem, overlapping 5-bp repeat, RC palindrome, and 1-bp SNP! */
    const uint32_t n = 4096;
    uint8_t *seq = (uint8_t *)malloc(n);
    if (!seq) return 1;
    uint32_t st = 123456789u;
    for (uint32_t i = 0; i < n; i++) { st = st * 1664525u + 1013904223u; seq[i] = (uint8_t)((st >> 30) & 3u); }
    for (uint32_t i = 500; i < 900; i++) seq[i] = seq[500 + (i % 5)];          /* overlapping 5-bp repeat */
    seq[612] ^= 1; seq[733] ^= 2;                                              /* 1-bp SNPs inside overlap! */
    for (uint32_t i = 1500; i < 1800; i++) seq[i] = seq[i - 1000];             /* exact copy */
    for (uint32_t i = 2200; i < 2500; i++) seq[i] = (uint8_t)(seq[1799 - (i - 2200)] ^ 3u); /* RC copy */
    seq[2350] ^= 3;                                                            /* SNP inside RC copy */

    for (int m = 0; m < 3; m++) {
        int rc = (m >= 1), fz = (m == 2);
        rep_archive_t a = encode_rep2bit(seq, n, rc, fz, 6);
        uint32_t dn = 0;
        uint8_t *dec = decode_rep2bit(a.blob, a.total_bytes, &dn);
        if (!dec || dn != n || memcmp(dec, seq, n) != 0) {
            fprintf(stderr, "SELFTEST FAIL round-trip m=%d\n", m);
            free(dec); free_archive(&a); free(seq); return 1;
        }
        free(dec);
        /* Reject truncated blob */
        if (decode_rep2bit(a.blob, a.total_bytes - 1, &dn) != NULL) {
            fprintf(stderr, "SELFTEST FAIL accepted truncated blob\n");
            free_archive(&a); free(seq); return 1;
        }
        free_archive(&a);
    }
    /* 1b. MDL selector: picks rep2bit on repetitive DNA (171-bp mod-4-shifted repeat!) & FLAG_RAW_ZSTD on random DNA */
    int rejects = 0;
    const uint32_t mn = 16384;
    uint8_t *mseq = (uint8_t *)malloc(mn);
    uint8_t *rseq = (uint8_t *)malloc(mn);
    if (!mseq || !rseq) { free(mseq); free(rseq); free(seq); return 1; }
    uint32_t rs = 987654321u;
    for (uint32_t i = 0; i < mn; i++) { rs = rs * 1664525u + 1013904223u; rseq[i] = (uint8_t)((rs >> 30) & 3u); }
    for (uint32_t i = 0; i < 171; i++) mseq[i] = rseq[i];
    for (uint32_t i = 171; i < mn; i++) mseq[i] = mseq[i - 171];
    mseq[2000] ^= 1; mseq[6000] ^= 2; /* 1-bp SNPs */
    int fb_rep = -1, fb_rnd = -1;
    rep_archive_t m_rep = encode_mdl2bit(mseq, mn, 1, 1, 6, &fb_rep);
    rep_archive_t m_rnd = encode_mdl2bit(rseq, mn, 1, 1, 6, &fb_rnd);
    uint32_t mrn = 0, mzn = 0;
    uint8_t *d_mr = decode_rep2bit(m_rep.blob, m_rep.total_bytes, &mrn);
    uint8_t *d_mz = decode_rep2bit(m_rnd.blob, m_rnd.total_bytes, &mzn);
    if (!d_mr || mrn != mn || memcmp(d_mr, mseq, mn) != 0 || fb_rep != 0 ||
        !d_mz || mzn != mn || memcmp(d_mz, rseq, mn) != 0 || fb_rnd != 1) {
        fprintf(stderr, "SELFTEST FAIL mdl selector (fb_rep=%d fb_rnd=%d rep=%zu rnd=%zu)\n",
                fb_rep, fb_rnd, m_rep.total_bytes, m_rnd.total_bytes);
        free(d_mr); free(d_mz); free_archive(&m_rep); free_archive(&m_rnd); free(mseq); free(rseq); free(seq); return 1;
    }
    free(d_mr); free(d_mz);
    free(mseq);
    /* Reject invalid FLAG_RAW_ZSTD combos */
    uint8_t bad_fb[64];
    memcpy(bad_fb, m_rnd.blob, 56);
    write_u32_le(bad_fb + 8, FLAG_RAW_ZSTD | FLAG_RC);
    if (decode_rep2bit(bad_fb, 56, &mrn) != NULL) { free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    rejects++;
    write_u32_le(bad_fb + 8, FLAG_RAW_ZSTD | FLAG_FUZZY);
    if (decode_rep2bit(bad_fb, 56, &mrn) != NULL) { free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    rejects++;
    write_u32_le(bad_fb + 8, FLAG_RAW_ZSTD);
    write_u32_le(bad_fb + 16, 1); /* nonzero s_raw[0] */
    if (decode_rep2bit(bad_fb, 56, &mrn) != NULL) { free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    rejects++;
    write_u32_le(bad_fb + 16, 0);
    write_u32_le(bad_fb + 36, 1); /* nonzero s_cmp[0] */
    if (decode_rep2bit(bad_fb, 56, &mrn) != NULL) { free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    rejects++;
    write_u32_le(bad_fb + 36, 0);
    write_u32_le(bad_fb + 16 + 16, 1); /* s_raw[4] != (n+3)/4 */
    if (decode_rep2bit(bad_fb, 56, &mrn) != NULL) { free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    rejects++;
    /* Valid empty FLAG_RAW_ZSTD archive + encoder-generated empty MDL round-trip */
    memset(bad_fb, 0, 56);
    memcpy(bad_fb, "CLV2R1\0\0", 8);
    write_u32_le(bad_fb + 8, FLAG_RAW_ZSTD);
    uint8_t *ef = decode_rep2bit(bad_fb, 56, &mrn);
    if (!ef || mrn != 0) { free(ef); free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    free(ef);
    int fb_empty = -1;
    rep_archive_t m_empty = encode_mdl2bit(NULL, 0, 1, 1, 6, &fb_empty);
    uint8_t *d_em = decode_rep2bit(m_empty.blob, m_empty.total_bytes, &mrn);
    if (!d_em || mrn != 0) { free(d_em); free_archive(&m_empty); free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    free(d_em);
    free_archive(&m_empty);
    /* Truncated & trailing-garbage FLAG_RAW_ZSTD */
    if (decode_rep2bit(m_rnd.blob, m_rnd.total_bytes - 1, &mrn) != NULL) { free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    rejects++;
    uint8_t *rnd_pad = (uint8_t *)malloc(m_rnd.total_bytes + 1);
    if (!rnd_pad) { free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    memcpy(rnd_pad, m_rnd.blob, m_rnd.total_bytes);
    rnd_pad[m_rnd.total_bytes] = 0xAA;
    if (decode_rep2bit(rnd_pad, m_rnd.total_bytes + 1, &mrn) != NULL) { free(rnd_pad); free_archive(&m_rep); free_archive(&m_rnd); free(rseq); free(seq); return 1; }
    rejects++;
    free(rnd_pad);
    free_archive(&m_rep);
    free_archive(&m_rnd);
    free(rseq);
    free(seq);

    /* 2. Reject crafted bad headers & corrupted streams cleanly (zero crash, zero leak!) */
    uint8_t bad[64];
    uint32_t dn = 0;
    memset(bad, 0, sizeof(bad));
    memcpy(bad, "CLV2R1\0\0", 8);
    /* cl = 0xFFFFFFFF OOB read */
    write_u32_le(bad + 12, 16); write_u32_le(bad + 16, 4); write_u32_le(bad + 36, 0xFFFFFFFFu);
    if (decode_rep2bit(bad, 56, &dn) != NULL) return 1;
    rejects++;
    /* rlen = 0xFFFFFFFF DoS */
    write_u32_le(bad + 16, 0xFFFFFFFFu); write_u32_le(bad + 36, 1);
    if (decode_rep2bit(bad, 56, &dn) != NULL) return 1;
    rejects++;
    /* bad flags */
    write_u32_le(bad + 8, 8); write_u32_le(bad + 16, 0); write_u32_le(bad + 36, 0);
    if (decode_rep2bit(bad, 56, &dn) != NULL) return 1;
    rejects++;
    /* malformed 5-byte varint with shift UB */
    uint8_t badv[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01};
    size_t vp = 0; uint32_t vo = 0;
    if (read_var_checked(badv, sizeof(badv), &vp, &vo) == 0) return 1;
    rejects++;
    /* truncated varint */
    uint8_t trv[2] = {0x80, 0x80}; vp = 0;
    if (read_var_checked(trv, sizeof(trv), &vp, &vo) == 0) return 1;
    rejects++;
    /* helper: craft valid zstd-compressed bad ops */
    uint8_t ops_bad_op[1] = {99}, lens_1[1] = {10}, dist_0[1] = {0};
    uint8_t c0[64], c1[64], c2[64];
    size_t z0 = g_zstd_c(c0, sizeof(c0), ops_bad_op, 1, 1);
    size_t z1 = g_zstd_c(c1, sizeof(c1), lens_1, 1, 1);
    uint8_t pkt[256]; memset(pkt, 0, sizeof(pkt));
    memcpy(pkt, "CLV2R1\0\0", 8); write_u32_le(pkt + 12, 10);
    write_u32_le(pkt + 16, 1); write_u32_le(pkt + 20, 1);
    write_u32_le(pkt + 36, (uint32_t)z0); write_u32_le(pkt + 40, (uint32_t)z1);
    memcpy(pkt + 56, c0, z0); memcpy(pkt + 56 + z0, c1, z1);
    if (decode_rep2bit(pkt, 56 + z0 + z1, &dn) != NULL) return 1;
    rejects++;
    /* dist == 0 on OP_FWD */
    uint8_t ops_fwd[1] = {OP_FWD};
    z0 = g_zstd_c(c0, sizeof(c0), ops_fwd, 1, 1);
    size_t z2 = g_zstd_c(c2, sizeof(c2), dist_0, 1, 1);
    memset(pkt, 0, sizeof(pkt)); memcpy(pkt, "CLV2R1\0\0", 8); write_u32_le(pkt + 12, 10);
    write_u32_le(pkt + 16, 1); write_u32_le(pkt + 20, 1); write_u32_le(pkt + 24, 1);
    write_u32_le(pkt + 36, (uint32_t)z0); write_u32_le(pkt + 40, (uint32_t)z1); write_u32_le(pkt + 44, (uint32_t)z2);
    memcpy(pkt + 56, c0, z0); memcpy(pkt + 56 + z0, c1, z1); memcpy(pkt + 56 + z0 + z1, c2, z2);
    if (decode_rep2bit(pkt, 56 + z0 + z1 + z2, &dn) != NULL) return 1;
    rejects++;
    /* OP_RC when flags=0 */
    uint8_t ops_rc[1] = {OP_RC};
    z0 = g_zstd_c(c0, sizeof(c0), ops_rc, 1, 1);
    memcpy(pkt + 56, c0, z0); memcpy(pkt + 56 + z0, c1, z1); memcpy(pkt + 56 + z0 + z1, c2, z2);
    if (decode_rep2bit(pkt, 56 + z0 + z1 + z2, &dn) != NULL) return 1;
    rejects++;
    /* Empty n=0 valid archive */
    uint8_t empty[56]; memset(empty, 0, sizeof(empty)); memcpy(empty, "CLV2R1\0\0", 8);
    uint8_t *ed = decode_rep2bit(empty, 56, &dn);
    if (!ed || dn != 0) { free(ed); return 1; }
    free(ed);

    printf("SELFTEST_OK (5/5 round-trips incl. MDL + %d malformed rejects + 2 empty)\n", rejects);
    return 0;
}

static void run_bench_file(const char *path, int zlevel) {
    size_t n = 0;
    uint8_t *bases = read_fasta_bases(path, &n);
    if (!bases || n < 64) { free(bases); return; }

    size_t pk_bytes = 0;
    uint8_t *pk = pack_2bit(bases, n, &pk_bytes);
    size_t zcap = g_zstd_b(pk_bytes);
    uint8_t *zbuf = (uint8_t *)malloc(zcap);
    uint8_t *zdec = (uint8_t *)malloc(pk_bytes ? pk_bytes : 1);
    if (!zbuf || !zdec) { fprintf(stderr, "OOM\n"); exit(1); }

    double tz0 = now_ms();
    size_t z_sz = g_zstd_c(zbuf, zcap, pk, pk_bytes, zlevel);
    double tz_ms = now_ms() - tz0;
    if (g_zstd_e(z_sz)) { fprintf(stderr, "baseline zstd compress failed\n"); exit(1); }
    double tzd0 = now_ms();
    size_t zd = g_zstd_d(zdec, pk_bytes, zbuf, z_sz);
    double tzd_ms = now_ms() - tzd0;
    if (g_zstd_e(zd) || zd != pk_bytes || memcmp(zdec, pk, pk_bytes) != 0) {
        fprintf(stderr, "baseline zstd verify failed\n"); exit(1);
    }

    const char *lbls[3] = {"ex", "ex+rc", "ex+rc+fz"};
    int rc_f[3] = {0, 1, 1};
    int fz_f[3] = {0, 0, 1};
    double best_bpb = (double)z_sz * 8.0 / (double)n;
    const char *best_name = "zstd";
    const char *bn = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
    printf("%-34s | n=%7zu | zstd-%d=%6zuB (%.4f bpb, %.1f/%.1fms)",
           bn, n, zlevel, z_sz, best_bpb, tz_ms, tzd_ms);

    for (int m = 0; m < 3; m++) {
        double t0 = now_ms();
        rep_archive_t a = encode_rep2bit(bases, (uint32_t)n, rc_f[m], fz_f[m], zlevel);
        double te = now_ms() - t0;
        uint32_t dn = 0;
        double td0 = now_ms();
        uint8_t *dec = decode_rep2bit(a.blob, a.total_bytes, &dn);
        double td = now_ms() - td0;
        int ok = (dec && dn == n && memcmp(dec, bases, n) == 0);
        double bpb = (double)a.total_bytes * 8.0 / (double)n;
        double pct = 100.0 * ((double)a.total_bytes - (double)z_sz) / (double)z_sz;
        printf(" | %s=%6zuB (%.4f, %+.1f%%, %.0f/%.0fms %s)", lbls[m], a.total_bytes, bpb, pct, te, td, ok ? "OK" : "FAIL");
        if (bpb < best_bpb) { best_bpb = bpb; best_name = lbls[m]; }
        if (!ok) { fprintf(stderr, "\nLOSSLESS VERIFY FAILED on %s (%s)!\n", path, lbls[m]); exit(2); }
        free(dec);
        free_archive(&a);
    }
    /* Real 1-bit MDL mode (chooses min(zstd, ex+rc+fz) automatically) */
    int used_fb = 0;
    double tm0 = now_ms();
    rep_archive_t am = encode_mdl2bit(bases, (uint32_t)n, 1, 1, zlevel, &used_fb);
    double tme = now_ms() - tm0;
    uint32_t mdn = 0;
    double tmd0 = now_ms();
    uint8_t *mdec = decode_rep2bit(am.blob, am.total_bytes, &mdn);
    double tmd = now_ms() - tmd0;
    int mok = (mdec && mdn == n && memcmp(mdec, bases, n) == 0);
    double mbpb = (double)am.total_bytes * 8.0 / (double)n;
    double mpct = 100.0 * ((double)am.total_bytes - (double)z_sz) / (double)z_sz;
    printf(" | mdl=%6zuB (%.4f, %+.1f%%, %.0f/%.0fms %s %s)", am.total_bytes, mbpb, mpct, tme, tmd, used_fb ? "FB" : "REP", mok ? "OK" : "FAIL");
    if (!mok) { fprintf(stderr, "\nLOSSLESS VERIFY FAILED on %s (mdl)!\n", path); exit(2); }
    free(mdec);
    free_archive(&am);
    printf(" | WIN=%s\n", best_name);
    free(zdec); free(zbuf); free(pk); free(bases);
}

int main(int argc, char **argv) {
    if (!load_zstd()) { fprintf(stderr, "libzstd.so.1 not found\n"); return 1; }
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) {
        int rc = run_selftest();
        unload_zstd();
        return rc;
    }
    if (argc < 3 || strcmp(argv[1], "bench") != 0) {
        fprintf(stderr, "usage: %s selftest | bench <file1.fasta> [...] [--level N]\n", argv[0]);
        unload_zstd();
        return 1;
    }
    int zlevel = 19;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--level") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for --level\n"); unload_zstd(); return 1; }
            char *end = NULL;
            long lv = strtol(argv[++i], &end, 10);
            if (*end != '\0' || lv < 1 || lv > 22) { fprintf(stderr, "invalid --level (1..22)\n"); unload_zstd(); return 1; }
            zlevel = (int)lv;
        }
    }
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--level") == 0) { i++; continue; }
        run_bench_file(argv[i], zlevel);
    }
    unload_zstd();
    return 0;
}
