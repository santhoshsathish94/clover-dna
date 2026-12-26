/*
 * clvdna_rep2bit.c — Zero-dependency C11 lossless 2-bit DNA repeat/RC/fuzzy literal coder.
 *
 * Designed to replace raw byte-aligned `zstd -19` on unmatched repeat/HOR literal streams
 * in clover-dna (clvdna). Works at TRUE 2-bit base alignment (immune to 1/2/3-bp shifts
 * that scramble byte-aligned LZ77/zstd/lzma!), adds:
 *   - Exact forward matches (up to 16 Mbp lookback — catches 171-bp HORs, 2,057-bp DXZ1,
 *     29-bp CRISPR arrays, and 176 KB phage direct terminal repeats!)
 *   - Reverse-complement matches (catches Alu inverted repeats, RNA hairpins, TIRs!)
 *   - Sticky 1-bp SNP bridge (a single mismatch doesn't shatter a 171-bp or 2,057-bp match
 *     if >= 10 exact matching bases follow immediately!)
 *   - 5 separated streams compressed via dynamic dlopen("libzstd.so.1") at level 19.
 *
 * Build (zero dev headers required):
 *   gcc -O3 -std=c11 -Wall -Wextra -o bin/clvdna_rep2bit src/clvdna_rep2bit.c -ldl
 *
 * Benchmark / lossless verify (encodes, decodes, asserts exact byte-for-byte match!):
 *   ./bin/clvdna_rep2bit bench <file.fasta> [zstd_level]
 */

#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- Dynamic libzstd loader (zero compile-time dependency) ---- */
typedef size_t (*zstd_compress_fn)(void *, size_t, const void *, size_t, int);
typedef size_t (*zstd_decompress_fn)(void *, size_t, const void *, size_t);
typedef size_t (*zstd_bound_fn)(size_t);
typedef unsigned (*zstd_iserr_fn)(size_t);

static zstd_compress_fn   g_zstd_c = NULL;
static zstd_decompress_fn g_zstd_d = NULL;
static zstd_bound_fn      g_zstd_b = NULL;
static zstd_iserr_fn      g_zstd_e = NULL;

static int load_zstd(void) {
    const char *names[] = {"libzstd.so.1", "/usr/lib/x86_64-linux-gnu/libzstd.so.1", "/usr/lib/aarch64-linux-gnu/libzstd.so.1", NULL};
    void *h = NULL;
    for (int i = 0; names[i] && !h; i++) h = dlopen(names[i], RTLD_LAZY);
    if (!h) return 0;
    g_zstd_c = (zstd_compress_fn)dlsym(h, "ZSTD_compress");
    g_zstd_d = (zstd_decompress_fn)dlsym(h, "ZSTD_decompress");
    g_zstd_b = (zstd_bound_fn)dlsym(h, "ZSTD_compressBound");
    g_zstd_e = (zstd_iserr_fn)dlsym(h, "ZSTD_isError");
    return (g_zstd_c && g_zstd_d && g_zstd_b && g_zstd_e);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ---- Growable byte buffer ---- */
typedef struct { uint8_t *d; size_t len, cap; } buf_t;
static void buf_res(buf_t *b, size_t need) {
    if (b->len + need <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 4096;
    while (nc < b->len + need) nc *= 2;
    b->d = (uint8_t *)realloc(b->d, nc);
    if (!b->d) { fprintf(stderr, "OOM\n"); exit(1); }
    b->cap = nc;
}
static inline void buf_u8(buf_t *b, uint8_t v) { buf_res(b, 1); b->d[b->len++] = v; }
static inline void buf_var(buf_t *b, uint32_t v) {
    buf_res(b, 5);
    while (v >= 0x80) { b->d[b->len++] = (uint8_t)((v & 0x7F) | 0x80); v >>= 7; }
    b->d[b->len++] = (uint8_t)v;
}
static inline uint32_t read_var(const uint8_t *p, size_t n, size_t *pos) {
    uint32_t v = 0; int sh = 0;
    while (*pos < n) {
        uint8_t c = p[(*pos)++];
        v |= (uint32_t)(c & 0x7F) << sh;
        if (!(c & 0x80)) return v;
        sh += 7;
    }
    return v;
}

/* ---- 2-bit bit-writer / reader for packed raw bases ---- */
typedef struct { buf_t b; uint8_t cur; int bits; } bw_t;
static inline void bw_base(bw_t *w, uint8_t v) {
    w->cur = (uint8_t)((w->cur << 2) | (v & 3));
    w->bits += 2;
    if (w->bits == 8) { buf_u8(&w->b, w->cur); w->cur = 0; w->bits = 0; }
}
static inline void bw_flush(bw_t *w) {
    if (w->bits > 0) { buf_u8(&w->b, (uint8_t)(w->cur << (8 - w->bits))); w->cur = 0; w->bits = 0; }
}
typedef struct { const uint8_t *d; size_t n, bi; int shift; } br_t;
static inline uint8_t br_base(br_t *r) {
    uint8_t v = (uint8_t)((r->d[r->bi] >> r->shift) & 3);
    if (r->shift == 0) { r->shift = 6; r->bi++; } else { r->shift -= 2; }
    return v;
}

/* ---- Pure ACGT FASTA reader (returns base array in 0..3) ---- */
static uint8_t *read_fasta_bases(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *raw = (uint8_t *)malloc((size_t)sz);
    size_t nr = fread(raw, 1, (size_t)sz, f);
    fclose(f);
    uint8_t *b = (uint8_t *)malloc(nr);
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
    *out_n = n;
    return b;
}

/* ---- Pack bases -> raw 2-bit bytes ---- */
static uint8_t *pack_2bit(const uint8_t *bases, size_t n, size_t *out_bytes) {
    size_t nb = (n + 3) / 4;
    uint8_t *p = (uint8_t *)calloc(nb, 1);
    for (size_t i = 0; i < n; i++) {
        p[i >> 2] |= (uint8_t)((bases[i] & 3) << (6 - ((i & 3) << 1)));
    }
    *out_bytes = nb;
    return p;
}

/* ---- Rolling 12-bp k-mer & hash ---- */
#define K_BP 12
#define K_MASK ((1u << (2 * K_BP)) - 1u)
#define HT_BITS 20
#define HT_SIZE (1u << HT_BITS)
#define MAX_DIST 16777215u  /* 16 Mbp window */
#define MAX_SUBS 32

static inline uint32_t hash24(uint32_t k) {
    return ((k * 2654435761u) >> (32 - HT_BITS)) & (HT_SIZE - 1u);
}
static inline uint32_t revcomp12(uint32_t k) {
    uint32_t rc = 0;
    for (int i = 0; i < K_BP; i++) { rc = (rc << 2) | ((k & 3u) ^ 3u); k >>= 2; }
    return rc;
}

/* Match opcodes */
enum { OP_LIT = 0, OP_FWD = 1, OP_RC = 2 };

typedef struct {
    uint32_t n_bases;
    uint32_t s_raw[5]; /* uncompressed sizes of ops, lens, dists, subs, raw2 */
    uint32_t s_cmp[5]; /* zstd-compressed sizes */
    uint8_t *blob;
    size_t   total_bytes;
} rep_archive_t;

static void free_archive(rep_archive_t *a) { free(a->blob); memset(a, 0, sizeof(*a)); }

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFF); p[1] = (uint8_t)((v >> 8) & 0xFF);
    p[2] = (uint8_t)((v >> 16) & 0xFF); p[3] = (uint8_t)((v >> 24) & 0xFF);
}
static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Extend FWD match with optional sticky 1-bp SNP bridge (>=10 exact bases after mismatch). */
static uint32_t extend_fwd(
    const uint8_t *seq, uint32_t n, uint32_t i, uint32_t j,
    int use_fuzzy, uint32_t *sub_off, uint8_t *sub_alt, uint32_t *out_ns
) {
    uint32_t len = 0, ns = 0, max_len = n - i;
    while (len < max_len) {
        if (seq[i + len] == seq[j + len]) { len++; continue; }
        if (!use_fuzzy || ns >= MAX_SUBS || len < 10) break;
        /* Check >= 10 exact matching bases right after this single mismatch! */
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

/* Extend RC match: seq[i+m] == (seq[j_end - m] ^ 3). */
static uint32_t extend_rc(
    const uint8_t *seq, uint32_t n, uint32_t i, uint32_t j_end,
    int use_fuzzy, uint32_t *sub_off, uint8_t *sub_alt, uint32_t *out_ns
) {
    uint32_t len = 0, ns = 0;
    uint32_t max_len = n - i;
    if (j_end + 1 < max_len) max_len = j_end + 1;
    while (len < max_len) {
        if (seq[i + len] == (uint8_t)(seq[j_end - len] ^ 3)) { len++; continue; }
        if (!use_fuzzy || ns >= MAX_SUBS || len < 10) break;
        uint32_t run = 0, rem = max_len - len - 1;
        uint32_t lim = rem < 10 ? rem : 10;
        while (run < lim && seq[i + len + 1 + run] == (uint8_t)(seq[j_end - len - 1 - run] ^ 3)) run++;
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
    /* 2 candidate slots per hash bucket for both FWD and RC tables */
    uint32_t *ht_f0 = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));
    uint32_t *ht_f1 = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));
    uint32_t *ht_r0 = use_rc ? (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t)) : NULL;
    uint32_t *ht_r1 = use_rc ? (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t)) : NULL;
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
        int best_score = 0; /* net saved bases proxy: len*2 - (20 + ns*10) */

        if (i + K_BP <= n) {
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
                    int sc = (int)ml * 2 - (20 + (int)ns * 10);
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
                        int sc = (int)ml * 2 - (22 + (int)ns * 10);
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
            /* Index every 2nd base inside match for strong nested/overlapping repeat hits */
            uint32_t lim = (i + best_len + K_BP <= n) ? (i + best_len) : (n >= K_BP ? n - K_BP : 0);
            for (uint32_t p = i; p < lim; p += 2) {
                uint32_t kp = 0;
                for (int t = 0; t < K_BP; t++) kp = (kp << 2) | seq[p + t];
                uint32_t hf = hash24(kp);
                ht_f1[hf] = ht_f0[hf]; ht_f0[hf] = p;
                if (use_rc && p + K_BP - 1 < n) {
                    uint32_t hr = hash24(revcomp12(kp));
                    ht_r1[hr] = ht_r0[hr]; ht_r0[hr] = p + K_BP - 1;
                }
            }
            i += best_len;
        } else {
            if (i + K_BP <= n) {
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
        arch.s_raw[s] = (uint32_t)streams[s]->len;
        if (streams[s]->len == 0) { arch.s_cmp[s] = 0; continue; }
        size_t cap = g_zstd_b(streams[s]->len);
        cbufs[s] = (uint8_t *)malloc(cap);
        size_t cs = g_zstd_c(cbufs[s], cap, streams[s]->d, streams[s]->len, zlevel);
        if (g_zstd_e(cs)) { fprintf(stderr, "zstd compress failed\n"); exit(1); }
        arch.s_cmp[s] = (uint32_t)cs;
        body += cs;
    }
    /* Header: magic(8) + flags(4) + n_bases(4) + 5*raw(20) + 5*cmp(20) = 56 bytes */
    arch.total_bytes = 56 + body;
    arch.blob = (uint8_t *)malloc(arch.total_bytes);
    memcpy(arch.blob, "CLV2R1\0\0", 8);
    write_u32_le(arch.blob + 8, (uint32_t)(use_rc | (use_fuzzy << 1)));
    write_u32_le(arch.blob + 12, n);
    size_t off = 56;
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

static uint8_t *decode_rep2bit(const uint8_t *blob, size_t blob_len, uint32_t *out_n) {
    if (blob_len < 56 || memcmp(blob, "CLV2R1\0\0", 8) != 0) return NULL;
    uint32_t flags = read_u32_le(blob + 8);
    int use_fuzzy = (flags >> 1) & 1;
    uint32_t n = read_u32_le(blob + 12);
    uint8_t *raw[5] = {0};
    uint32_t rlen[5] = {0};
    size_t off = 56;
    for (int s = 0; s < 5; s++) {
        rlen[s] = read_u32_le(blob + 16 + s * 4);
        uint32_t cl = read_u32_le(blob + 36 + s * 4);
        if (rlen[s] > 0) {
            raw[s] = (uint8_t *)malloc(rlen[s]);
            size_t got = g_zstd_d(raw[s], rlen[s], blob + off, cl);
            if (g_zstd_e(got) || got != rlen[s]) { fprintf(stderr, "zstd decompress failed s=%d\n", s); exit(1); }
        }
        off += cl;
    }

    uint8_t *out = (uint8_t *)malloc(n);
    size_t p_op = 0, p_len = 0, p_dist = 0, p_sub = 0;
    br_t br = {raw[4], rlen[4], 0, 6};
    uint32_t oi = 0;
    while (p_op < rlen[0]) {
        uint8_t op = raw[0][p_op++];
        uint32_t len = read_var(raw[1], rlen[1], &p_len);
        if (op == OP_LIT) {
            for (uint32_t k = 0; k < len; k++) out[oi++] = br_base(&br);
        } else {
            uint32_t dist = read_var(raw[2], rlen[2], &p_dist);
            uint32_t ns = use_fuzzy ? read_var(raw[3], rlen[3], &p_sub) : 0;
            uint32_t s_idx = 0, next_sub = 0xFFFFFFFFu, pos_acc = 0;
            if (s_idx < ns) {
                pos_acc += read_var(raw[3], rlen[3], &p_sub);
                next_sub = pos_acc;
            }
            if (op == OP_FWD) {
                uint32_t j = oi - dist;
                for (uint32_t k = 0; k < len; k++) {
                    if (k == next_sub) {
                        out[oi + k] = br_base(&br);
                        s_idx++;
                        if (s_idx < ns) { pos_acc += 1u + read_var(raw[3], rlen[3], &p_sub); next_sub = pos_acc; }
                        else { next_sub = 0xFFFFFFFFu; }
                    } else {
                        out[oi + k] = out[j + k];
                    }
                }
            } else {
                uint32_t je = oi - dist;
                for (uint32_t k = 0; k < len; k++) {
                    if (k == next_sub) {
                        out[oi + k] = br_base(&br);
                        s_idx++;
                        if (s_idx < ns) { pos_acc += 1u + read_var(raw[3], rlen[3], &p_sub); next_sub = pos_acc; }
                        else { next_sub = 0xFFFFFFFFu; }
                    } else {
                        out[oi + k] = (uint8_t)(out[je - k] ^ 3);
                    }
                }
            }
            oi += len;
        }
    }
    for (int s = 0; s < 5; s++) free(raw[s]);
    if (oi != n) { fprintf(stderr, "len mismatch %u vs %u\n", oi, n); free(out); return NULL; }
    *out_n = n;
    return out;
}

static void run_bench_file(const char *path, int zlevel) {
    size_t n = 0;
    uint8_t *bases = read_fasta_bases(path, &n);
    if (!bases || n < 64) { free(bases); return; }

    /* Baseline: raw 2-bit packed + zstd -level (what clvdna currently ships!) */
    size_t pk_bytes = 0;
    uint8_t *pk = pack_2bit(bases, n, &pk_bytes);
    size_t zcap = g_zstd_b(pk_bytes);
    uint8_t *zbuf = (uint8_t *)malloc(zcap);
    double tz0 = now_ms();
    size_t z_sz = g_zstd_c(zbuf, zcap, pk, pk_bytes, zlevel);
    double tz_ms = now_ms() - tz0;

    const char *lbls[3] = {"ex", "ex+rc", "ex+rc+fz"};
    int rc_f[3] = {0, 1, 1};
    int fz_f[3] = {0, 0, 1};
    double best_bpb = (double)z_sz * 8.0 / (double)n;
    const char *best_name = "zstd";
    printf("%-34s | n=%7zu | zstd-%d=%6zuB (%.4f bpb, %.1fms)",
           strrchr(path, '/') ? strrchr(path, '/') + 1 : path, n, zlevel, z_sz, best_bpb, tz_ms);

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
    printf(" | WIN=%s\n", best_name);
    free(zbuf); free(pk); free(bases);
}

int main(int argc, char **argv) {
    if (!load_zstd()) { fprintf(stderr, "libzstd.so.1 not found\n"); return 1; }
    if (argc < 3 || strcmp(argv[1], "bench") != 0) {
        fprintf(stderr, "usage: %s bench <file1.fasta> [file2.fasta ...] [--level N]\n", argv[0]);
        return 1;
    }
    int zlevel = 19;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--level") == 0 && i + 1 < argc) { zlevel = atoi(argv[++i]); }
    }
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--level") == 0) { i++; continue; }
        run_bench_file(argv[i], zlevel);
    }
    return 0;
}
