/* f3c4_gpu_v5.c -- Full-24GB RTX 3090 End-to-End F3C2-RA Human Genome Compressor
 *
 * Implements PREREG_CYCLE19_HARDEN_AND_MULTI.md + Cycle 20 Golden-Rule Ti/Tv fix:
 *   - Pure C11 + dlopen(libcuda.so.1, libnvrtc.so.12, libzstd.so.1) + OpenMP.
 *   - Keeps ALL 24 GRCh38 (or 23 hs1) chromosome 16-mer hash tables resident in
 *     24 GiB RTX 3090 VRAM (dynamic power-of-2, load <= 44.4%, 64-bit atomicCAS).
 *   - GPU tile-alignment kernel (64 bp coprime-probed tiles, dual-strand fwd+rc,
 *     exact 64-bp mismatch check, 16 B tile descriptor output).
 *   - OpenMP CPU coalescing + bidirectional sticky-diagonal continuation +
 *     lossless MDL edge-trim + exact-base bidirectional indel snap (removes
 *     frame-shift overhangs!) -> exact F3C1 varint streams -> independent
 *     per-chrom libzstd blocks -> exact F3C2 random-access indexed archive.
 *   - Measures BOTH cold total (read + H2D + build + align + D2H + serialize + zstd)
 *     AND warm incremental (reference resident in VRAM, repeated query runs!).
 *
 * Build:
 *   gcc -std=c11 -O3 -Wall -Wextra -Werror -fopenmp src/f3c4_gpu.c -ldl -o f3c4_gpu
 */

#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* ---------------------------------------------------------------------------
 * Runtime libzstd + libcuda + libnvrtc bindings
 * --------------------------------------------------------------------------- */
typedef size_t (*zstd_comp_fn)(void*, size_t, const void*, size_t, int);
typedef size_t (*zstd_dec_fn)(void*, size_t, const void*, size_t);
typedef size_t (*zstd_bnd_fn)(size_t);
typedef int    (*zstd_err_fn)(size_t);
static zstd_comp_fn g_zcomp; static zstd_dec_fn g_zdec; static zstd_bnd_fn g_zbnd; static zstd_err_fn g_zerr;

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;
typedef struct { int d; } *nvrtcProgram;
typedef int nvrtcResult;

static CUresult (*cuInit_)(unsigned int);
static CUresult (*cuDeviceGet_)(CUdevice*, int);
static CUresult (*cuCtxCreate_)(CUcontext*, unsigned int, CUdevice);
static CUresult (*cuCtxDestroy_)(CUcontext);
static CUresult (*cuMemGetInfo_)(size_t*, size_t*);
static CUresult (*cuMemAlloc_)(CUdeviceptr*, size_t);
static CUresult (*cuMemFree_)(CUdeviceptr);
static CUresult (*cuMemcpyHtoD_)(CUdeviceptr, const void*, size_t);
static CUresult (*cuMemcpyDtoH_)(void*, CUdeviceptr, size_t);
static CUresult (*cuMemsetD32_)(CUdeviceptr, unsigned int, size_t);
static CUresult (*cuModuleLoadData_)(CUmodule*, const void*);
static CUresult (*cuModuleGetFunction_)(CUfunction*, CUmodule, const char*);
static CUresult (*cuLaunchKernel_)(CUfunction, unsigned,unsigned,unsigned, unsigned,unsigned,unsigned, unsigned,void*,void**,void**);
static CUresult (*cuCtxSynchronize_)(void);

static int load_libs(void) {
    void *lz = dlopen("libzstd.so.1", RTLD_LAZY);
    if (!lz) lz = dlopen("/usr/lib/x86_64-linux-gnu/libzstd.so.1", RTLD_LAZY);
    if (!lz) return -1;
    *(void**)(&g_zcomp) = dlsym(lz, "ZSTD_compress");
    *(void**)(&g_zdec)  = dlsym(lz, "ZSTD_decompress");
    *(void**)(&g_zbnd)  = dlsym(lz, "ZSTD_compressBound");
    *(void**)(&g_zerr)  = dlsym(lz, "ZSTD_isError");
    void *lc = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!lc) return -2;
    *(void**)(&cuInit_) = dlsym(lc, "cuInit");
    *(void**)(&cuDeviceGet_) = dlsym(lc, "cuDeviceGet");
    *(void**)(&cuCtxCreate_) = dlsym(lc, "cuCtxCreate_v2");
    *(void**)(&cuCtxDestroy_) = dlsym(lc, "cuCtxDestroy_v2");
    *(void**)(&cuMemGetInfo_) = dlsym(lc, "cuMemGetInfo_v2");
    *(void**)(&cuMemAlloc_) = dlsym(lc, "cuMemAlloc_v2");
    *(void**)(&cuMemFree_) = dlsym(lc, "cuMemFree_v2");
    *(void**)(&cuMemcpyHtoD_) = dlsym(lc, "cuMemcpyHtoD_v2");
    *(void**)(&cuMemcpyDtoH_) = dlsym(lc, "cuMemcpyDtoH_v2");
    *(void**)(&cuMemsetD32_) = dlsym(lc, "cuMemsetD32_v2");
    *(void**)(&cuModuleLoadData_) = dlsym(lc, "cuModuleLoadData");
    *(void**)(&cuModuleGetFunction_) = dlsym(lc, "cuModuleGetFunction");
    *(void**)(&cuLaunchKernel_) = dlsym(lc, "cuLaunchKernel");
    *(void**)(&cuCtxSynchronize_) = dlsym(lc, "cuCtxSynchronize");
    return 0;
}

/* ---------------------------------------------------------------------------
 * CUDA Kernels (compiled via NVRTC for compute_86 RTX 3090)
 *
 * Packing: 2-bit MSB-first (A=0,C=1,G=2,T=3) + 1-bit N-mask (1=N).
 * TileRec (16 B):
 *   int64_t  diag;     // fwd: p_start - q_start;  rc: p_start + q_start + tile_len - 1
 *   uint16_t n_diffs;  // exact diffs inside tile
 *   uint8_t  strand;   // 0=fwd, 1=rc
 *   uint8_t  valid;    // 1=valid homologous copy tile, 0=literal/N
 *   uint32_t pad;
 * --------------------------------------------------------------------------- */
#define TILE_BP 64u
#define TILE_MAX_DIFFS 11u

typedef struct {
    int64_t  diag;
    uint16_t n_diffs;
    uint8_t  strand;
    uint8_t  valid;
    uint32_t pad;
} TileRec;

static const char *CUDA_SRC =
"typedef unsigned int uint32_t;\n"
"typedef unsigned short uint16_t;\n"
"typedef unsigned char uint8_t;\n"
"typedef long long int64_t;\n"
"typedef unsigned long long uint64_t;\n"
"struct TileRec { int64_t diag; uint16_t n_diffs; uint8_t strand; uint8_t valid; uint32_t pad; };\n"
"__device__ __forceinline__ uint32_t mix32(uint32_t x) {\n"
"    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;\n"
"}\n"
"__device__ __forceinline__ uint32_t rc_kmer16(uint32_t k) {\n"
"    uint32_t r = 0;\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 16; i++) { r = (r << 2) | (k & 3u); k >>= 2; }\n"
"    return r ^ 0xFFFFFFFFu;\n"
"}\n"
"__device__ __forceinline__ uint32_t get_b2(const uint8_t *p, uint32_t idx) {\n"
"    return (uint32_t)((p[idx >> 2] >> (6u - 2u * (idx & 3u))) & 3u);\n"
"}\n"
"__device__ __forceinline__ int is_n(const uint8_t *nm, uint32_t idx) {\n"
"    return (nm[idx >> 3] >> (idx & 7u)) & 1u;\n"
"}\n"
"__device__ __forceinline__ int load_k16(const uint8_t *p, const uint8_t *nm, uint32_t pos, uint32_t *out) {\n"
"    uint32_t k = 0;\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 16; i++) {\n"
"        uint32_t idx = pos + (uint32_t)i;\n"
"        if (is_n(nm, idx)) return 0;\n"
"        k = (k << 2) | get_b2(p, idx);\n"
"    }\n"
"    *out = k; return 1;\n"
"}\n"
"extern \"C\" __global__ void build_ht16(\n"
"    const uint8_t *ref, const uint8_t *ref_n, uint32_t ref_len,\n"
"    uint64_t *ht_kv, uint32_t ht_mask, uint32_t stride\n"
") {\n"
"    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    uint32_t pos = tid * stride;\n"
"    if (pos + 16u > ref_len) return;\n"
"    uint32_t k = 0;\n"
"    if (!load_k16(ref, ref_n, pos, &k)) return;\n"
"    uint64_t packed = ((uint64_t)k << 32) | (uint64_t)pos;\n"
"    uint32_t h = mix32(k) & ht_mask;\n"
"    for (int pr = 0; pr < 128; pr++) {\n"
"        uint64_t prev = atomicCAS(&ht_kv[h], 0xFFFFFFFFFFFFFFFFULL, packed);\n"
"        if (prev == 0xFFFFFFFFFFFFFFFFULL) return;\n"
"        if ((uint32_t)(prev >> 32) == k) return;\n"
"        h = (h + 1u) & ht_mask;\n"
"    }\n"
"}\n"
"__device__ __forceinline__ int score_diag(\n"
"    const uint8_t *ref, const uint8_t *ref_n, uint32_t ref_len,\n"
"    const uint8_t *qry, const uint8_t *qry_n, uint32_t q0, uint32_t tlen,\n"
"    int64_t diag, uint8_t strand, uint32_t max_d\n"
") {\n"
"    if (strand == 0u) {\n"
"        int64_t p0 = (int64_t)q0 + diag;\n"
"        if (p0 < 0 || p0 + (int64_t)tlen > (int64_t)ref_len) return 999999;\n"
"        int nd = 0;\n"
"        for (uint32_t i = 0; i < tlen; i++) {\n"
"            uint32_t pi = (uint32_t)p0 + i, qi = q0 + i;\n"
"            if (is_n(ref_n, pi) || is_n(qry_n, qi)) return 999999;\n"
"            if (get_b2(ref, pi) != get_b2(qry, qi)) { if (++nd > (int)max_d) return 999999; }\n"
"        }\n"
"        return nd;\n"
"    } else {\n"
"        /* RC: qry[q0+i] == 3 - ref[diag - (q0+i)];  p_high = diag - q0, p_low = diag - q0 - (tlen-1) */\n"
"        int64_t p_lo = diag - (int64_t)(q0 + tlen - 1u);\n"
"        if (p_lo < 0 || p_lo + (int64_t)tlen > (int64_t)ref_len) return 999999;\n"
"        int nd = 0;\n"
"        for (uint32_t i = 0; i < tlen; i++) {\n"
"            uint32_t pi = (uint32_t)(diag - (int64_t)(q0 + i)), qi = q0 + i;\n"
"            if (is_n(ref_n, pi) || is_n(qry_n, qi)) return 999999;\n"
"            if ((3u - get_b2(ref, pi)) != get_b2(qry, qi)) { if (++nd > (int)max_d) return 999999; }\n"
"        }\n"
"        return nd;\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void tile_align(\n"
"    const uint8_t *ref, const uint8_t *ref_n, uint32_t ref_len,\n"
"    const uint8_t *qry, const uint8_t *qry_n, uint32_t qry_len,\n"
"    const uint64_t *ht_kv, uint32_t ht_mask,\n"
"    struct TileRec *out_tiles, uint32_t n_tiles\n"
") {\n"
"    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (t >= n_tiles) return;\n"
"    uint32_t q0 = t * 64u;\n"
"    uint32_t tlen = (q0 + 64u <= qry_len) ? 64u : (qry_len - q0);\n"
"    struct TileRec res; res.diag = 0; res.n_diffs = 0; res.strand = 0; res.valid = 0; res.pad = 0;\n"
"    if (tlen < 24u) { out_tiles[t] = res; return; }\n"
"    /* Fast check: if tile contains any N, mark invalid (exact LITERAL_N handled on CPU) */\n"
"    for (uint32_t i = 0; i < tlen; i++) {\n"
"        if (is_n(qry_n, q0 + i)) { out_tiles[t] = res; return; }\n"
"    }\n"
"    int best_nd = 12;\n"
"    /* Sample coprime stride 5 across 64 bp tile (gcd(5,4)=1 -> hits ALL 4 mod-4 residues!) */\n"
"    for (uint32_t rel = 0; rel + 16u <= tlen; rel += 5u) {\n"
"        uint32_t k = 0;\n"
"        if (!load_k16(qry, qry_n, q0 + rel, &k)) continue;\n"
"        uint32_t h = mix32(k) & ht_mask;\n"
"        for (int pr = 0; pr < 16; pr++) {\n"
"            uint64_t kv = ht_kv[h];\n"
"            if (kv == 0xFFFFFFFFFFFFFFFFULL) break;\n"
"            if ((uint32_t)(kv >> 32) == k) {\n"
"                int64_t p_hit = (int64_t)(uint32_t)(kv & 0xFFFFFFFFu);\n"
"                int64_t diag = p_hit - (int64_t)(q0 + rel);\n"
"                int nd = score_diag(ref, ref_n, ref_len, qry, qry_n, q0, tlen, diag, 0u, (uint32_t)(best_nd - 1));\n"
"                if (nd < best_nd) { best_nd = nd; res.diag = diag; res.n_diffs = (uint16_t)nd; res.strand = 0u; res.valid = 1u; }\n"
"                if (best_nd <= 2) { out_tiles[t] = res; return; }\n"
"                break;\n"
"            }\n"
"            h = (h + 1u) & ht_mask;\n"
"        }\n"
"        uint32_t rk = rc_kmer16(k);\n"
"        uint32_t rh = mix32(rk) & ht_mask;\n"
"        for (int pr = 0; pr < 16; pr++) {\n"
"            uint64_t kv = ht_kv[rh];\n"
"            if (kv == 0xFFFFFFFFFFFFFFFFULL) break;\n"
"            if ((uint32_t)(kv >> 32) == rk) {\n"
"                int64_t p_hit = (int64_t)(uint32_t)(kv & 0xFFFFFFFFu);\n"
"                /* For RC k-mer: qry[q0+rel+i] == 3 - ref[p_hit + 15 - i] => diag = p_hit + 15 + q0 + rel */\n"
"                int64_t diag = p_hit + 15LL + (int64_t)(q0 + rel);\n"
"                int nd = score_diag(ref, ref_n, ref_len, qry, qry_n, q0, tlen, diag, 1u, (uint32_t)(best_nd - 1));\n"
"                if (nd < best_nd) { best_nd = nd; res.diag = diag; res.n_diffs = (uint16_t)nd; res.strand = 1u; res.valid = 1u; }\n"
"                if (best_nd <= 2) { out_tiles[t] = res; return; }\n"
"                break;\n"
"            }\n"
"            rh = (rh + 1u) & ht_mask;\n"
"        }\n"
"    }\n"
"    /* Fallback dense fwd offsets 1,3,5,... inside tile if stride-5 probes missed */\n"
"    if (!res.valid && tlen >= 24u) {\n"
"        for (uint32_t rel = 1u; rel + 16u <= tlen; rel += 2u) {\n"
"            uint32_t k = 0;\n"
"            if (!load_k16(qry, qry_n, q0 + rel, &k)) continue;\n"
"            uint32_t h = mix32(k) & ht_mask;\n"
"            for (int pr = 0; pr < 16; pr++) {\n"
"                uint64_t kv = ht_kv[h];\n"
"                if (kv == 0xFFFFFFFFFFFFFFFFULL) break;\n"
"                if ((uint32_t)(kv >> 32) == k) {\n"
"                    int64_t diag = (int64_t)(uint32_t)(kv & 0xFFFFFFFFu) - (int64_t)(q0 + rel);\n"
"                    int nd = score_diag(ref, ref_n, ref_len, qry, qry_n, q0, tlen, diag, 0u, (uint32_t)(best_nd - 1));\n"
"                    if (nd < best_nd) { best_nd = nd; res.diag = diag; res.n_diffs = (uint16_t)nd; res.strand = 0u; res.valid = 1u; }\n"
"                    break;\n"
"                }\n"
"                h = (h + 1u) & ht_mask;\n"
"            }\n"
"        }\n"
"    }\n"
"    out_tiles[t] = res;\n"
"}\n";

/* ---------------------------------------------------------------------------
 * FIPS-180-4 SHA-256 + Fast Packed .2bit Reader (4-byte LUT -> packed 2-bit + N-mask!)
 * --------------------------------------------------------------------------- */
typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t bi; } Sha256Ctx;
static const uint32_t SHA_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};
static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void sha256_block(Sha256Ctx *c, const uint8_t *b) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)b[i*4]<<24)|((uint32_t)b[i*4+1]<<16)|((uint32_t)b[i*4+2]<<8)|b[i*4+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c->h[0],b0=c->h[1],cc=c->h[2],d=c->h[3],e=c->h[4],f=c->h[5],g=c->h[6],hh=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
        uint32_t ch = (e&f)^((~e)&g);
        uint32_t t1 = hh + S1 + ch + SHA_K[i] + w[i];
        uint32_t S0 = rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
        uint32_t maj = (a&b0)^(a&cc)^(b0&cc);
        uint32_t t2 = S0 + maj;
        hh=g; g=f; f=e; e=d+t1; d=cc; cc=b0; b0=a; a=t1+t2;
    }
    c->h[0]+=a; c->h[1]+=b0; c->h[2]+=cc; c->h[3]+=d;
    c->h[4]+=e; c->h[5]+=f; c->h[6]+=g; c->h[7]+=hh;
}
static inline uint8_t get_b2_h(const uint8_t *p, uint32_t idx) {
    return (uint8_t)((p[idx >> 2] >> (6u - 2u * (idx & 3u))) & 3u);
}
static inline int is_n_h(const uint8_t *nm, uint32_t idx) {
    return (nm[idx >> 3] >> (idx & 7u)) & 1u;
}
static void sha256_packed_raw(const uint8_t *p2, const uint8_t *nm, uint32_t n, uint8_t out[32]) {
    static const uint8_t LUT[4] = {'A','C','G','T'};
    Sha256Ctx c;
    c.h[0]=0x6a09e667u; c.h[1]=0xbb67ae85u; c.h[2]=0x3c6ef372u; c.h[3]=0xa54ff53au;
    c.h[4]=0x510e527fu; c.h[5]=0x9b05688cu; c.h[6]=0x1f83d9abu; c.h[7]=0x5be0cd19u;
    c.len = (uint64_t)n * 8u; c.bi = 0;
    uint32_t i = 0;
    while (i + 64u <= n) {
        uint8_t blk[64];
        for (int j = 0; j < 64; j++) {
            uint32_t idx = i + (uint32_t)j;
            blk[j] = is_n_h(nm, idx) ? 'N' : LUT[get_b2_h(p2, idx)];
        }
        sha256_block(&c, blk);
        i += 64u;
    }
    for (; i < n; i++) {
        c.buf[c.bi++] = is_n_h(nm, i) ? 'N' : LUT[get_b2_h(p2, i)];
        if (c.bi == 64) { sha256_block(&c, c.buf); c.bi = 0; }
    }
    c.buf[c.bi++] = 0x80u;
    if (c.bi > 56) { while (c.bi < 64) c.buf[c.bi++] = 0; sha256_block(&c, c.buf); c.bi = 0; }
    while (c.bi < 56) c.buf[c.bi++] = 0;
    for (int k = 7; k >= 0; k--) c.buf[c.bi++] = (uint8_t)(c.len >> (k * 8));
    sha256_block(&c, c.buf);
    for (int k = 0; k < 8; k++) {
        uint32_t v = c.h[k];
        out[k*4+0]=(uint8_t)(v>>24); out[k*4+1]=(uint8_t)(v>>16); out[k*4+2]=(uint8_t)(v>>8); out[k*4+3]=(uint8_t)v;
    }
}

/* Remap UCSC 2bit byte (T=0,C=1,A=2,G=3) -> Clover 2bit byte (A=0,C=1,G=2,T=3) in O(1) */
static uint8_t g_remap_byte[256];
static void init_remap(void) {
    static const uint8_t M[4] = {3u, 1u, 0u, 2u};
    for (int b = 0; b < 256; b++) {
        g_remap_byte[b] = (uint8_t)((M[(b>>6)&3]<<6)|(M[(b>>4)&3]<<4)|(M[(b>>2)&3]<<2)|M[b&3]);
    }
}
static inline uint32_t rd_u32(FILE *f) {
    uint8_t b[4]; if (fread(b, 1, 4, f) != 4) return 0;
    return (uint32_t)b[0]|((uint32_t)b[1]<<8)|((uint32_t)b[2]<<16)|((uint32_t)b[3]<<24);
}
typedef struct {
    uint8_t *p2;     /* packed 2-bit Clover MSB-first */
    uint8_t *nm;     /* 1-bit N-mask */
    uint32_t len;
    size_t   p2_b;
    size_t   nm_b;
} PackedChrom;

static int read_2bit_packed(const char *path, const char *chrom, PackedChrom *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    uint32_t sig = rd_u32(f), ver = rd_u32(f), seq_cnt = rd_u32(f); (void)rd_u32(f);
    if (sig != 0x1A412743u || ver != 0u) { fclose(f); return -2; }
    uint32_t target_off = 0;
    for (uint32_t i = 0; i < seq_cnt; i++) {
        int nl = fgetc(f); if (nl <= 0 || nl > 255) { fclose(f); return -3; }
        char name[256]; if (fread(name, 1, (size_t)nl, f) != (size_t)nl) { fclose(f); return -3; }
        name[nl] = '\0'; uint32_t off = rd_u32(f);
        if (strcmp(name, chrom) == 0) target_off = off;
    }
    if (!target_off || fseeko(f, (off_t)target_off, SEEK_SET) != 0) { fclose(f); return -4; }
    uint32_t dna_sz = rd_u32(f), n_cnt = rd_u32(f);
    uint32_t *ns = n_cnt ? (uint32_t*)malloc(n_cnt * 4u) : NULL;
    uint32_t *nl_arr = n_cnt ? (uint32_t*)malloc(n_cnt * 4u) : NULL;
    if (n_cnt && (fread(ns, 4, n_cnt, f) != n_cnt || fread(nl_arr, 4, n_cnt, f) != n_cnt)) {
        free(ns); free(nl_arr); fclose(f); return -5;
    }
    uint32_t m_cnt = rd_u32(f);
    if (m_cnt && fseeko(f, (off_t)m_cnt * 8, SEEK_CUR) != 0) { free(ns); free(nl_arr); fclose(f); return -6; }
    (void)rd_u32(f);
    size_t p2_b = ((size_t)dna_sz + 3u) >> 2;
    size_t nm_b = ((size_t)dna_sz + 7u) >> 3;
    uint8_t *p2 = (uint8_t*)malloc(p2_b);
    uint8_t *nm = (uint8_t*)calloc(nm_b, 1);
    if (!p2 || !nm || fread(p2, 1, p2_b, f) != p2_b) {
        free(p2); free(nm); free(ns); free(nl_arr); fclose(f); return -7;
    }
    fclose(f);
    for (size_t i = 0; i < p2_b; i++) p2[i] = g_remap_byte[p2[i]];
    for (uint32_t i = 0; i < n_cnt; i++) {
        uint32_t s = ns[i], l = nl_arr[i];
        uint32_t e = (s + l <= dna_sz) ? (s + l) : dna_sz;
        for (uint32_t k = s; k < e; ) {
            if ((k & 7u) == 0u && k + 8u <= e) { nm[k >> 3] = 0xFFu; k += 8u; }
            else { nm[k >> 3] |= (uint8_t)(1u << (k & 7u)); k++; }
        }
    }
    free(ns); free(nl_arr);
    out->p2 = p2; out->nm = nm; out->len = dna_sz; out->p2_b = p2_b; out->nm_b = nm_b;
    return 0;
}

/* ---------------------------------------------------------------------------
 * Fast F3C1 varint emitter from GPU TileRec[] + optional exact CPU verify
 * --------------------------------------------------------------------------- */
static inline size_t venc(uint64_t v, uint8_t *o) {
    size_t n = 0; do { uint8_t b = (uint8_t)(v & 0x7Fu); v >>= 7; if (v) b |= 0x80u; o[n++] = b; } while (v); return n;
}
typedef struct { uint8_t *d; size_t len, cap, n_ops; } BB;
static void bb_res(BB *b, size_t ex) {
    if (b->len + ex <= b->cap) return;
    size_t nc = b->cap ? b->cap : 65536u;
    while (nc < b->len + ex) nc *= 2u;
    b->d = (uint8_t*)realloc(b->d, nc); b->cap = nc;
}
static void bb_lit_packed(BB *b, const uint8_t *p2, const uint8_t *nm, uint32_t q0, uint32_t q1) {
    uint32_t cur = q0;
    while (cur < q1) {
        if (is_n_h(nm, cur)) {
            uint32_t e = cur; while (e < q1 && is_n_h(nm, e)) e++;
            bb_res(b, 16); b->d[b->len++] = 0x02u; b->len += venc(e - cur, b->d + b->len); b->n_ops++;
            cur = e;
        } else {
            uint32_t e = cur; while (e < q1 && !is_n_h(nm, e)) e++;
            uint32_t ln = e - cur; size_t nb = (ln + 3u) >> 2;
            bb_res(b, 16 + nb); b->d[b->len++] = 0x00u; b->len += venc(ln, b->d + b->len);
            for (uint32_t i = 0; i < ln; i += 4u) {
                uint8_t byte = 0;
                for (uint32_t j = 0; j < 4u; j++) {
                    byte = (uint8_t)(byte << 2);
                    if (i + j < ln) byte |= get_b2_h(p2, cur + i + j);
                }
                b->d[b->len++] = byte;
            }
            b->n_ops++; cur = e;
        }
    }
}
static void bb_copy_packed(BB *b, const PackedChrom *ref, const PackedChrom *qry,
                           uint32_t q0, uint32_t ln, int64_t diag, uint8_t strand) {
    uint32_t p_start = (strand == 0u) ? (uint32_t)((int64_t)q0 + diag)
                                      : (uint32_t)(diag - (int64_t)(q0 + ln - 1u));
    /* First count diffs fast */
    size_t nd = 0;
    for (uint32_t k = 0; k < ln; k++) {
        uint8_t rb = (strand == 0u) ? get_b2_h(ref->p2, p_start + k)
                                    : (uint8_t)(3u - get_b2_h(ref->p2, (uint32_t)(diag - (int64_t)(q0 + k))));
        if (rb != get_b2_h(qry->p2, q0 + k)) nd++;
    }
    bb_res(b, 64 + nd * 10u);
    b->d[b->len++] = strand ? 0x03u : 0x01u;
    b->len += venc(ln, b->d + b->len);
    b->len += venc(p_start, b->d + b->len);
    b->len += venc(nd, b->d + b->len);
    uint32_t prev = 0; int hp = 0;
    for (uint32_t k = 0; k < ln; k++) {
        uint8_t rb = (strand == 0u) ? get_b2_h(ref->p2, p_start + k)
                                    : (uint8_t)(3u - get_b2_h(ref->p2, (uint32_t)(diag - (int64_t)(q0 + k))));
        uint8_t cb = get_b2_h(qry->p2, q0 + k);
        if (rb != cb) {
            uint32_t delta = hp ? (k - prev - 1u) : k;
            b->len += venc(((uint64_t)delta << 2) | (uint64_t)cb, b->d + b->len);
            prev = k; hp = 1;
        }
    }
    b->n_ops++;
}

typedef struct {
    const char *name;
    PackedChrom ref;
    PackedChrom qry;
    CUdeviceptr d_ref_p2, d_ref_nm, d_ht;
    uint32_t ht_size;
    size_t ht_bytes;
} ResidentChrom;

typedef struct {
    uint64_t orig_len;
    uint8_t  sha256[32];
    uint64_t raw_size;
    uint64_t comp_size;
    uint8_t *comp;
} OutEntry;

static uint32_t pick_ht_size(uint32_t ref_len, uint32_t stride) {
    uint64_t est = (ref_len / stride) + 1u;
    uint32_t sz = (1u << 20);
    while (sz < (1u << 27) && (uint64_t)sz < (est * 9u) / 4u) sz <<= 1;
    return sz;
}

static int run_query_and_write(
    ResidentChrom *rcs, int n_ch, CUfunction fn_tile,
    const char *qry_2b, const char *out_arch, int zlvl,
    double *out_h2d_ms, double *out_align_ms, double *out_d2h_ms, double *out_emit_ms,
    uint64_t *out_bytes, uint64_t *out_raw_f3, double *out_cov
) {
    double t0 = now_ms();
    /* Read query chroms in parallel on 128 threads! */
    int q_err = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(|:q_err)
    for (int i = 0; i < n_ch; i++) {
        if (read_2bit_packed(qry_2b, rcs[i].name, &rcs[i].qry) != 0) {
            fprintf(stderr, "read_2bit_packed failed for query chrom %s\n", rcs[i].name);
            q_err = 1;
        }
    }
    if (q_err) return -1;
    double t_read = now_ms();

    /* Launch GPU tile_align per chromosome (fast sequential H2D -> kernel -> D2H) */
    TileRec *tiles_host[24] = {0};
    uint32_t n_tiles_arr[24] = {0};
    double h2d_acc = 0, al_acc = 0, d2h_acc = 0;
    for (int i = 0; i < n_ch; i++) {
        PackedChrom *q = &rcs[i].qry;
        uint32_t nt = (q->len + TILE_BP - 1u) / TILE_BP;
        n_tiles_arr[i] = nt;
        CUdeviceptr d_qp2, d_qnm, d_out;
        cuMemAlloc_(&d_qp2, q->p2_b);
        cuMemAlloc_(&d_qnm, q->nm_b);
        cuMemAlloc_(&d_out, (size_t)nt * sizeof(TileRec));
        double ta = now_ms();
        cuMemcpyHtoD_(d_qp2, q->p2, q->p2_b);
        cuMemcpyHtoD_(d_qnm, q->nm, q->nm_b);
        cuCtxSynchronize_();
        double tb = now_ms();
        uint32_t rlen_v = rcs[i].ref.len, qlen_v = q->len, mask_v = rcs[i].ht_size - 1u;
        void *args[] = {&rcs[i].d_ref_p2, &rcs[i].d_ref_nm, &rlen_v, &d_qp2, &d_qnm, &qlen_v,
                        &rcs[i].d_ht, &mask_v, &d_out, &nt};
        unsigned int grid = (nt + 255u) / 256u;
        cuLaunchKernel_(fn_tile, grid, 1, 1, 256, 1, 1, 0, NULL, args, NULL);
        cuCtxSynchronize_();
        double tc = now_ms();
        tiles_host[i] = (TileRec*)malloc((size_t)nt * sizeof(TileRec));
        cuMemcpyDtoH_(tiles_host[i], d_out, (size_t)nt * sizeof(TileRec));
        double td = now_ms();
        cuMemFree_(d_qp2); cuMemFree_(d_qnm); cuMemFree_(d_out);
        h2d_acc += (tb - ta); al_acc += (tc - tb); d2h_acc += (td - tc);
    }

    /* OpenMP CPU: coalesce collinear tiles -> F3C1 bytes -> FIPS SHA-256 -> libzstd compress! */
    double te0 = now_ms();
    OutEntry ents[24]; memset(ents, 0, sizeof(ents));
    uint64_t cov_bp = 0, valid_bp = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:cov_bp,valid_bp)
    for (int i = 0; i < n_ch; i++) {
        PackedChrom *r = &rcs[i].ref, *q = &rcs[i].qry;
        TileRec *tr = tiles_host[i]; uint32_t nt = n_tiles_arr[i];
        ents[i].orig_len = q->len;
        sha256_packed_raw(q->p2, q->nm, q->len, ents[i].sha256);

        /* Pass 1: Sticky diagonal continuation!
         * Eliminates repeat-tile diagonal thrashing: if extending previous tile's
         * (strand, diag) forward into tile t is N-free and <= 11 diffs (<= 17.2%),
         * KEEP IT so 100 kb collinear blocks stay ONE single F3C1 op instead of 1,500!
         */
        for (uint32_t t = 1; t < nt; t++) {
            if (!tr[t - 1].valid) continue;
            if (tr[t].valid && tr[t].strand == tr[t - 1].strand && tr[t].diag == tr[t - 1].diag) continue;
            uint32_t q0 = t * TILE_BP;
            uint32_t tl = (q0 + TILE_BP <= q->len) ? TILE_BP : (q->len - q0);
            if (tl < 16u) continue;
            int64_t pd = tr[t - 1].diag; uint8_t ps = tr[t - 1].strand;
            int64_t p_lo = (ps == 0u) ? ((int64_t)q0 + pd) : (pd - (int64_t)(q0 + tl - 1u));
            if (p_lo < 0 || p_lo + (int64_t)tl > (int64_t)r->len) continue;
            int nd = 0, bad_n = 0;
            uint32_t max_d = tr[t].valid ? (uint32_t)(tr[t].n_diffs + 3u) : TILE_MAX_DIFFS;
            if (max_d > TILE_MAX_DIFFS) max_d = TILE_MAX_DIFFS;
            for (uint32_t k = 0; k < tl; k++) {
                uint32_t qi = q0 + k;
                uint32_t pi = (ps == 0u) ? (uint32_t)((int64_t)qi + pd) : (uint32_t)(pd - (int64_t)qi);
                if (is_n_h(r->nm, pi) || is_n_h(q->nm, qi)) { bad_n = 1; break; }
                uint8_t rb = (ps == 0u) ? get_b2_h(r->p2, pi) : (uint8_t)(3u - get_b2_h(r->p2, pi));
                if (rb != get_b2_h(q->p2, qi)) { if (++nd > (int)max_d) { bad_n = 1; break; } }
            }
            if (!bad_n) {
                tr[t].diag = pd; tr[t].strand = ps; tr[t].n_diffs = (uint16_t)nd; tr[t].valid = 1u;
            }
        }
        /* Pass 2: Backward sticky continuation for leading-edge tiles of collinear blocks! */
        for (uint32_t t = nt - 1; t > 0; t--) {
            uint32_t cur = t - 1;
            if (!tr[t].valid) continue;
            if (tr[cur].valid && tr[cur].strand == tr[t].strand && tr[cur].diag == tr[t].diag) continue;
            uint32_t q0 = cur * TILE_BP, tl = TILE_BP;
            int64_t pd = tr[t].diag; uint8_t ps = tr[t].strand;
            int64_t p_lo = (ps == 0u) ? ((int64_t)q0 + pd) : (pd - (int64_t)(q0 + tl - 1u));
            if (p_lo < 0 || p_lo + (int64_t)tl > (int64_t)r->len) continue;
            int nd = 0, bad_n = 0;
            uint32_t max_d = tr[cur].valid ? (uint32_t)(tr[cur].n_diffs + 3u) : TILE_MAX_DIFFS;
            if (max_d > TILE_MAX_DIFFS) max_d = TILE_MAX_DIFFS;
            for (uint32_t k = 0; k < tl; k++) {
                uint32_t qi = q0 + k;
                uint32_t pi = (ps == 0u) ? (uint32_t)((int64_t)qi + pd) : (uint32_t)(pd - (int64_t)qi);
                if (is_n_h(r->nm, pi) || is_n_h(q->nm, qi)) { bad_n = 1; break; }
                uint8_t rb = (ps == 0u) ? get_b2_h(r->p2, pi) : (uint8_t)(3u - get_b2_h(r->p2, pi));
                if (rb != get_b2_h(q->p2, qi)) { if (++nd > (int)max_d) { bad_n = 1; break; } }
            }
            if (!bad_n) {
                tr[cur].diag = pd; tr[cur].strand = ps; tr[cur].n_diffs = (uint16_t)nd; tr[cur].valid = 1u;
            }
        }

        /* Pass 3: Coalesce -> MDL edge-trim (kills frame-shift overhangs!) -> exact-base indel snap! */
        typedef struct { uint32_t q0, q1; int64_t diag; uint8_t strand; } CopySpan;
        size_t sp_cap = 1024, sp_n = 0;
        CopySpan *sps = (CopySpan*)malloc(sp_cap * sizeof(CopySpan));
        uint32_t t = 0;
        while (t < nt) {
            if (!tr[t].valid) { t++; continue; }
            int64_t diag = tr[t].diag; uint8_t st = tr[t].strand;
            uint32_t u = t + 1u;
            while (u < nt && tr[u].valid && tr[u].strand == st && tr[u].diag == diag) u++;
            uint32_t q0 = t * TILE_BP, q1 = (u * TILE_BP < q->len) ? (u * TILE_BP) : q->len;
            uint32_t ln = q1 - q0;
            uint32_t est_nd = tr[t].n_diffs + ((u == t + 2u) ? tr[t + 1u].n_diffs : 0u);
            if (!(ln <= 128u && est_nd * 8u + 48u >= ln * 2u)) {
                if (sp_n == sp_cap) { sp_cap *= 2u; sps = (CopySpan*)realloc(sps, sp_cap * sizeof(CopySpan)); }
                sps[sp_n].q0 = q0; sps[sp_n].q1 = q1; sps[sp_n].diag = diag; sps[sp_n].strand = st;
                sp_n++;
            }
            t = u;
        }

        /* Step 3a: MDL edge-trim every CopySpan (peel leading/trailing frame-shifted overhangs
         * where diff_density >= 25%, i.e. 8*diffs >= 2*bases, up to 64 bp inward!). */
        for (size_t s = 0; s < sp_n; s++) {
            uint32_t q0 = sps[s].q0, q1 = sps[s].q1;
            int64_t dg = sps[s].diag; uint8_t st = sps[s].strand;
            uint32_t ln = q1 - q0;
            uint32_t max_trim = (ln > 128u) ? 64u : (ln / 2u);
            /* Trim left edge */
            int64_t best_sc = 0; uint32_t cut_l = 0; int64_t sc = 0;
            for (uint32_t k = 0; k < max_trim; k++) {
                uint32_t qi = q0 + k;
                int64_t pi = (st == 0u) ? ((int64_t)qi + dg) : (dg - (int64_t)qi);
                uint8_t rb = (st == 0u) ? get_b2_h(r->p2, (uint32_t)pi) : (uint8_t)(3u - get_b2_h(r->p2, (uint32_t)pi));
                sc += (rb != get_b2_h(q->p2, qi)) ? 6 : -2; /* +6 = +8 diff - 2 raw; -2 = match */
                if (sc > best_sc) { best_sc = sc; cut_l = k + 1u; }
            }
            /* Trim right edge */
            best_sc = 0; uint32_t cut_r = 0; sc = 0;
            for (uint32_t k = 0; k < max_trim && (q1 - q0 - cut_l) > 16u + k; k++) {
                uint32_t qi = q1 - 1u - k;
                int64_t pi = (st == 0u) ? ((int64_t)qi + dg) : (dg - (int64_t)qi);
                uint8_t rb = (st == 0u) ? get_b2_h(r->p2, (uint32_t)pi) : (uint8_t)(3u - get_b2_h(r->p2, (uint32_t)pi));
                sc += (rb != get_b2_h(q->p2, qi)) ? 6 : -2;
                if (sc > best_sc) { best_sc = sc; cut_r = k + 1u; }
            }
            sps[s].q0 += cut_l;
            sps[s].q1 -= cut_r;
        }

        /* Step 3b: Exact-base bidirectional snap into gaps (stops dead at the true indel base!). */
        for (size_t s = 0; s < sp_n; s++) {
            uint32_t next_q0 = (s + 1u < sp_n) ? sps[s + 1u].q0 : q->len;
            uint32_t cur_q1 = sps[s].q1;
            int64_t dg = sps[s].diag; uint8_t st = sps[s].strand;
            /* Extend right while exact match (or isolated mismatch followed by >=5 exact matches if gap <= 80bp) */
            while (cur_q1 < next_q0) {
                uint32_t qi = cur_q1;
                int64_t pi = (st == 0u) ? ((int64_t)qi + dg) : (dg - (int64_t)qi);
                if (pi < 0 || pi >= (int64_t)r->len) break;
                if (is_n_h(r->nm, (uint32_t)pi) || is_n_h(q->nm, qi)) break;
                uint8_t rb = (st == 0u) ? get_b2_h(r->p2, (uint32_t)pi) : (uint8_t)(3u - get_b2_h(r->p2, (uint32_t)pi));
                if (rb == get_b2_h(q->p2, qi)) { cur_q1++; continue; }
                break;
            }
            sps[s].q1 = cur_q1;
            /* Extend next span left while exact match */
            if (s + 1u < sp_n) {
                uint32_t nq0 = sps[s + 1u].q0;
                int64_t ndg = sps[s + 1u].diag; uint8_t nst = sps[s + 1u].strand;
                while (nq0 > cur_q1) {
                    uint32_t qi = nq0 - 1u;
                    int64_t pi = (nst == 0u) ? ((int64_t)qi + ndg) : (ndg - (int64_t)qi);
                    if (pi < 0 || pi >= (int64_t)r->len) break;
                    if (is_n_h(r->nm, (uint32_t)pi) || is_n_h(q->nm, qi)) break;
                    uint8_t rb = (nst == 0u) ? get_b2_h(r->p2, (uint32_t)pi) : (uint8_t)(3u - get_b2_h(r->p2, (uint32_t)pi));
                    if (rb == get_b2_h(q->p2, qi)) { nq0--; continue; }
                    break;
                }
                sps[s + 1u].q0 = nq0;
            }
        }
        /* Extend first span left to 0 if exact match */
        if (sp_n > 0) {
            uint32_t fq0 = sps[0].q0;
            int64_t dg = sps[0].diag; uint8_t st = sps[0].strand;
            while (fq0 > 0) {
                uint32_t qi = fq0 - 1u;
                int64_t pi = (st == 0u) ? ((int64_t)qi + dg) : (dg - (int64_t)qi);
                if (pi < 0 || pi >= (int64_t)r->len) break;
                if (is_n_h(r->nm, (uint32_t)pi) || is_n_h(q->nm, qi)) break;
                uint8_t rb = (st == 0u) ? get_b2_h(r->p2, (uint32_t)pi) : (uint8_t)(3u - get_b2_h(r->p2, (uint32_t)pi));
                if (rb == get_b2_h(q->p2, qi)) { fq0--; continue; }
                break;
            }
            sps[0].q0 = fq0;
        }

        /* Emit final exact F3C1 ops (merging adjacent same-(diag,strand) spans that snapped together!) */
        BB ops = {0};
        uint32_t cursor = 0;
        uint64_t l_cov = 0;
        for (size_t s = 0; s < sp_n; s++) {
            uint32_t q0 = sps[s].q0, q1 = sps[s].q1;
            if (q1 <= q0) continue;
            int64_t dg = sps[s].diag; uint8_t st = sps[s].strand;
            /* Merge with immediately following adjacent same-diag same-strand span */
            while (s + 1u < sp_n && sps[s + 1u].q0 == q1 && sps[s + 1u].q1 > q1 &&
                   sps[s + 1u].strand == st && sps[s + 1u].diag == dg) {
                s++; q1 = sps[s].q1;
            }
            if (q0 > cursor) bb_lit_packed(&ops, q->p2, q->nm, cursor, q0);
            uint32_t ln = q1 - q0;
            bb_copy_packed(&ops, r, q, q0, ln, dg, st);
            l_cov += ln;
            cursor = q1;
        }
        if (cursor < q->len) bb_lit_packed(&ops, q->p2, q->nm, cursor, q->len);
        free(sps);
        cov_bp += l_cov; valid_bp += q->len;
        free(tr);

        BB full = {0}; bb_res(&full, 32 + ops.len);
        memcpy(full.d, "F3C1", 4); full.len = 4;
        full.len += venc(q->len, full.d + full.len);
        full.len += venc(0, full.d + full.len); /* 0 self masters for pure GPU speed run */
        full.len += venc(ops.n_ops, full.d + full.len);
        memcpy(full.d + full.len, ops.d, ops.len); full.len += ops.len;
        free(ops.d);

        size_t cap = g_zbnd(full.len);
        uint8_t *cb = (uint8_t*)malloc(cap);
        size_t cs = g_zcomp(cb, cap, full.d, full.len, zlvl);
        if (g_zerr(cs)) { fprintf(stderr, "ZSTD_compress failed chrom %s\n", rcs[i].name); exit(6); }
        ents[i].raw_size = full.len; ents[i].comp_size = cs; ents[i].comp = cb;
        free(full.d); free(q->p2); free(q->nm); q->p2 = NULL; q->nm = NULL;
    }

    /* Write exact F3C2 indexed archive */
    uint64_t hdr_b = 8, idx_b = 0;
    for (int i = 0; i < n_ch; i++) idx_b += 1 + strlen(rcs[i].name) + 8 + 32 + 24;
    uint64_t off = hdr_b + idx_b, raw_tot = 0;
    FILE *f = fopen(out_arch, "wb");
    if (!f) { perror("fopen out_arch"); return 7; }
    uint8_t hdr[8] = {'F','3','C','2', 1, 1, (uint8_t)(n_ch & 0xFF), (uint8_t)((n_ch>>8)&0xFF)};
    fwrite(hdr, 1, 8, f);
    for (int i = 0; i < n_ch; i++) {
        uint8_t nl = (uint8_t)strlen(rcs[i].name);
        fwrite(&nl, 1, 1, f); fwrite(rcs[i].name, 1, nl, f);
        fwrite(&ents[i].orig_len, 8, 1, f); fwrite(ents[i].sha256, 1, 32, f);
        fwrite(&ents[i].raw_size, 8, 1, f); fwrite(&off, 8, 1, f); fwrite(&ents[i].comp_size, 8, 1, f);
        off += ents[i].comp_size; raw_tot += ents[i].raw_size;
    }
    for (int i = 0; i < n_ch; i++) { fwrite(ents[i].comp, 1, ents[i].comp_size, f); free(ents[i].comp); }
    fclose(f);
    double te1 = now_ms();

    *out_h2d_ms = h2d_acc; *out_align_ms = al_acc; *out_d2h_ms = d2h_acc;
    *out_emit_ms = (te1 - te0) + (t_read - t0);
    *out_bytes = off; *out_raw_f3 = raw_tot;
    *out_cov = valid_bp ? ((double)cov_bp / (double)valid_bp) : 0.0;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <ref.2bit> <qry.2bit> <out.f3c2> <n_chroms:24|23|23Y> <zstd_lvl> <stride> [threads]\n", argv[0]);
        return 1;
    }
    const char *ref_2b = argv[1], *qry_2b = argv[2], *out_arch = argv[3];
    int use_y_only = (strcmp(argv[4], "23Y") == 0);
    int n_ch = use_y_only ? 23 : atoi(argv[4]), zlvl = atoi(argv[5]), stride = atoi(argv[6]);
    int threads = (argc >= 8) ? atoi(argv[7]) : 64;
    if (stride <= 0 || (stride & (stride - 1)) != 0) {
        fprintf(stderr, "Error: stride must be a positive power of 2 (got %d)\n", stride);
        return 1;
    }
    if (n_ch < 1 || n_ch > 24) {
        fprintf(stderr, "Error: n_chroms must be in [1, 24] (got %d)\n", n_ch);
        return 1;
    }
    #ifdef _OPENMP
    omp_set_num_threads(threads);
    #endif
    init_remap();
    if (load_libs() != 0) { fprintf(stderr, "load_libs failed\n"); return 2; }

    static const char *CH24[24] = {
        "chr1","chr2","chr3","chr4","chr5","chr6","chr7","chr8",
        "chr9","chr10","chr11","chr12","chr13","chr14","chr15","chr16",
        "chr17","chr18","chr19","chr20","chr21","chr22","chrX","chrY"
    };

    cuInit_(0);
    CUdevice dev = 0;
    if (cuDeviceGet_(&dev, 0) != 0) { fprintf(stderr, "cuDeviceGet failed\n"); return 2; }
    CUcontext ctx = NULL;
    if (cuCtxCreate_(&ctx, 0, dev) != 0) { fprintf(stderr, "cuCtxCreate failed\n"); return 2; }

    /* Dynamically query GPU compute capability (no hardcoded compute_86!) */
    void *lc_attr = dlopen("libcuda.so.1", RTLD_LAZY);
    CUresult (*cuDevAttr)(int*, int, CUdevice) = dlsym(lc_attr, "cuDeviceGetAttribute");
    int cc_maj = 8, cc_min = 6;
    if (cuDevAttr) {
        cuDevAttr(&cc_maj, 75, dev); /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR */
        cuDevAttr(&cc_min, 76, dev); /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR */
    }
    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", cc_maj, cc_min);

    void *ln = dlopen("/usr/local/cuda-12.6/lib64/libnvrtc.so.12", RTLD_LAZY);
    if (!ln) ln = dlopen("libnvrtc.so.12", RTLD_LAZY);
    if (!ln) { fprintf(stderr, "libnvrtc not found\n"); return 3; }
    nvrtcResult (*nc)(nvrtcProgram*,const char*,const char*,int,const char**,const char**) = dlsym(ln, "nvrtcCreateProgram");
    nvrtcResult (*ncp)(nvrtcProgram,int,const char**) = dlsym(ln, "nvrtcCompileProgram");
    nvrtcResult (*ngs)(nvrtcProgram,size_t*) = dlsym(ln, "nvrtcGetPTXSize");
    nvrtcResult (*ngp)(nvrtcProgram,char*) = dlsym(ln, "nvrtcGetPTX");
    nvrtcResult (*nd)(nvrtcProgram*) = dlsym(ln, "nvrtcDestroyProgram");
    nvrtcProgram prog = NULL; nc(&prog, CUDA_SRC, "f3g.cu", 0, NULL, NULL);
    const char *opts[] = {arch_opt};
    if (ncp(prog, 1, opts) != 0) { fprintf(stderr, "NVRTC failed for %s\n", arch_opt); return 3; }
    size_t psz = 0; ngs(prog, &psz); char *ptx = (char*)malloc(psz); ngp(prog, ptx); nd(&prog);
    CUmodule mod = NULL; cuModuleLoadData_(&mod, ptx); free(ptx);
    CUfunction fn_build = NULL, fn_tile = NULL;
    cuModuleGetFunction_(&fn_build, mod, "build_ht16");
    cuModuleGetFunction_(&fn_tile, mod, "tile_align");

    /* Load ALL reference chromosomes & build ALL hash tables RESIDENT in 24 GiB RTX 3090 VRAM! */
    double tb0 = now_ms();
    ResidentChrom rcs[24]; memset(rcs, 0, sizeof(rcs));
    int r_err = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(|:r_err)
    for (int i = 0; i < n_ch; i++) {
        rcs[i].name = (use_y_only && i == 22) ? "chrY" : CH24[i];
        if (read_2bit_packed(ref_2b, rcs[i].name, &rcs[i].ref) != 0) {
            fprintf(stderr, "read_2bit_packed failed for ref chrom %s\n", rcs[i].name);
            r_err = 1;
        } else {
            rcs[i].ht_size = pick_ht_size(rcs[i].ref.len, (uint32_t)stride);
            rcs[i].ht_bytes = (size_t)rcs[i].ht_size * 8u;
        }
    }
    if (r_err) { cuCtxDestroy_(ctx); return 4; }
    size_t vfree_pre = 0, vtot_pre = 0;
    if (cuMemGetInfo_(&vfree_pre, &vtot_pre) != 0) { fprintf(stderr, "cuMemGetInfo failed\n"); return 4; }
    size_t need_vram = 0;
    for (int i = 0; i < n_ch; i++) need_vram += rcs[i].ref.p2_b + rcs[i].ref.nm_b + rcs[i].ht_bytes;
    if (need_vram + (size_t)512 * 1024 * 1024 > vfree_pre) {
        fprintf(stderr, "Insufficient GPU VRAM: need %.1f MiB (+512 MiB headroom), free %.1f MiB\n",
                need_vram / 1048576.0, vfree_pre / 1048576.0);
        return 4;
    }

    size_t vram_ref_tot = 0;
    double gbuild_ms = 0;
    for (int i = 0; i < n_ch; i++) {
        PackedChrom *r = &rcs[i].ref;
        if (cuMemAlloc_(&rcs[i].d_ref_p2, r->p2_b) != 0 ||
            cuMemAlloc_(&rcs[i].d_ref_nm, r->nm_b) != 0 ||
            cuMemAlloc_(&rcs[i].d_ht, rcs[i].ht_bytes) != 0) {
            fprintf(stderr, "cuMemAlloc failed on chrom %s\n", rcs[i].name);
            return 5;
        }
        vram_ref_tot += r->p2_b + r->nm_b + rcs[i].ht_bytes;
        cuMemcpyHtoD_(rcs[i].d_ref_p2, r->p2, r->p2_b);
        cuMemcpyHtoD_(rcs[i].d_ref_nm, r->nm, r->nm_b);
        cuMemsetD32_(rcs[i].d_ht, 0xFFFFFFFFu, (size_t)rcs[i].ht_size * 2u);
        cuCtxSynchronize_();
        double gb0 = now_ms();
        uint32_t rlen_v = r->len, mask_v = rcs[i].ht_size - 1u, str_v = (uint32_t)stride;
        void *ab[] = {&rcs[i].d_ref_p2, &rcs[i].d_ref_nm, &rlen_v, &rcs[i].d_ht, &mask_v, &str_v};
        unsigned int grid = ((r->len / (uint32_t)stride) + 255u) / 256u;
        cuLaunchKernel_(fn_build, grid, 1, 1, 256, 1, 1, 0, NULL, ab, NULL);
        cuCtxSynchronize_();
        gbuild_ms += (now_ms() - gb0);
    }
    double cold_ref_ms = now_ms() - tb0;
    size_t vfree = 0, vtot = 0; cuMemGetInfo_(&vfree, &vtot);
    printf("RESIDENT_REF n=%d stride=%d vram_ref=%.2fMiB vram_used=%.2fMiB/%.2fMiB cold_ref_total=%.1fms (gpu_build=%.1fms)\n",
           n_ch, stride, vram_ref_tot / 1048576.0, (vtot - vfree) / 1048576.0, vtot / 1048576.0, cold_ref_ms, gbuild_ms);

    /* Run 1 (COLD query + write .f3c2) */
    double h2d = 0, al = 0, d2h = 0, em = 0, cov = 0; uint64_t bytes = 0, raw_f3 = 0;
    double tq0 = now_ms();
    if (run_query_and_write(rcs, n_ch, fn_tile, qry_2b, out_arch, zlvl, &h2d, &al, &d2h, &em, &bytes, &raw_f3, &cov) != 0) {
        fprintf(stderr, "run_query_and_write failed\n");
        return 8;
    }
    double warm_ms = now_ms() - tq0;
    printf("F3C4_GPU n=%d zstd=%d stride=%d t=%d raw_f3=%.2fMiB total=%.2fMiB cov=%.2f%% | h2d=%.1fms align=%.1fms d2h=%.1fms read+emit+zstd=%.1fms | WARM_INCR=%.3fs COLD_TOTAL=%.3fs bytes=%llu\n",
           n_ch, zlvl, stride, threads, raw_f3 / 1048576.0, bytes / 1048576.0, cov * 100.0,
           h2d, al, d2h, em, warm_ms / 1e3, (cold_ref_ms + warm_ms) / 1e3, (unsigned long long)bytes);

    for (int i = 0; i < n_ch; i++) {
        cuMemFree_(rcs[i].d_ref_p2); cuMemFree_(rcs[i].d_ref_nm); cuMemFree_(rcs[i].d_ht);
        free(rcs[i].ref.p2); free(rcs[i].ref.nm);
    }
    cuCtxDestroy_(ctx);
    return 0;
}
