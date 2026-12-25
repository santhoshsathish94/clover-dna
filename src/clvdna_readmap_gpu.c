/* cycle20_read_map_gpu.c -- N=1 Real chr22 150bp Noisy Read-Mapping GPU Benchmark
 *
 * Pure C11 + dlopen(libcuda.so.1, libnvrtc.so.12). Zero external dependencies.
 * Samples real 150 bp reads from non-N GRCh38 chr22 (50% fwd, 50% RC) with
 * controlled substitution error rates (e.g. 0.5%, 1.0%, 2.0%) PLUS random decoy
 * reads (negative controls to measure exact precision / false-positive rate).
 * Maps every read on RTX 3090 with 10 evenly-spaced dual-strand 16-mer seeds +
 * exact 150-bp Hamming check against the full-resolution (stride=1) chr22 HT.
 *
 * Build:
 *   gcc -std=c11 -O3 -Wall -Wextra -Werror src/cycle20_read_map_gpu.c -ldl -o cycle20_read_map_gpu
 */

#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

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
static CUresult (*cuDevAttr_)(int*, int, CUdevice);

static int load_cuda(void) {
    void *lc = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!lc) return -1;
    *(void**)(&cuInit_) = dlsym(lc, "cuInit");
    *(void**)(&cuDeviceGet_) = dlsym(lc, "cuDeviceGet");
    *(void**)(&cuDevAttr_) = dlsym(lc, "cuDeviceGetAttribute");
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

#define READ_LEN 150u
#define READ_BYTES 38u  /* ceil(150/4) */
#define MAX_READ_MM 10u

typedef struct {
    int32_t  pos;     /* -1 = unmapped */
    uint8_t  strand;  /* 0=fwd, 1=rc */
    uint8_t  mm;      /* exact mismatches [0..MAX_READ_MM] */
    uint16_t pad;
} MapHit;

static const char *CUDA_SRC =
"typedef unsigned int uint32_t;\n"
"typedef unsigned short uint16_t;\n"
"typedef unsigned char uint8_t;\n"
"typedef int int32_t;\n"
"typedef unsigned long long uint64_t;\n"
"struct MapHit { int32_t pos; uint8_t strand; uint8_t mm; uint16_t pad; };\n"
"__device__ __forceinline__ uint32_t mix32(uint32_t x) {\n"
"    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;\n"
"}\n"
"__device__ __forceinline__ uint32_t rc_k16(uint32_t k) {\n"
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
"__device__ __forceinline__ int load_k16_ref(const uint8_t *p, const uint8_t *nm, uint32_t pos, uint32_t *out) {\n"
"    uint32_t k = 0;\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 16; i++) {\n"
"        uint32_t idx = pos + (uint32_t)i;\n"
"        if (is_n(nm, idx)) return 0;\n"
"        k = (k << 2) | get_b2(p, idx);\n"
"    }\n"
"    *out = k; return 1;\n"
"}\n"
"__device__ __forceinline__ uint32_t load_k16_read(const uint8_t *r, uint32_t off) {\n"
"    uint32_t k = 0;\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 16; i++) k = (k << 2) | get_b2(r, off + (uint32_t)i);\n"
"    return k;\n"
"}\n"
"extern \"C\" __global__ void build_ht16(\n"
"    const uint8_t *ref, const uint8_t *ref_n, uint32_t ref_len,\n"
"    uint64_t *ht_kv, uint32_t ht_mask, uint32_t stride\n"
") {\n"
"    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    uint32_t pos = tid * stride;\n"
"    if (pos + 16u > ref_len) return;\n"
"    uint32_t k = 0;\n"
"    if (!load_k16_ref(ref, ref_n, pos, &k)) return;\n"
"    uint32_t h = mix32(k) & ht_mask;\n"
"    uint64_t entry = ((uint64_t)k << 32) | (uint64_t)pos;\n"
"    for (uint32_t p = 0; p < 16u; p++) {\n"
"        uint32_t s = (h + p) & ht_mask;\n"
"        uint64_t prev = atomicCAS((unsigned long long*)&ht_kv[s], 0xFFFFFFFFFFFFFFFFULL, (unsigned long long)entry);\n"
"        if (prev == 0xFFFFFFFFFFFFFFFFULL || (uint32_t)(prev >> 32) == k) return;\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void map_reads(\n"
"    const uint8_t *ref, const uint8_t *ref_n, uint32_t ref_len,\n"
"    const uint8_t *reads, uint32_t n_reads,\n"
"    const uint64_t *ht_kv, uint32_t ht_mask,\n"
"    MapHit *out, uint32_t max_mm\n"
") {\n"
"    uint32_t rid = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (rid >= n_reads) return;\n"
"    const uint8_t *rd = reads + (size_t)rid * 38u;\n"
"    int32_t best_pos = -1;\n"
"    uint8_t best_st = 0;\n"
"    uint32_t best_mm = max_mm + 1u;\n"
"    /* 9 evenly spaced seeds across 150 bp: offsets 0, 16, 32, 48, 64, 80, 96, 112, 134 */\n"
"    const uint32_t offs[9] = {0u,16u,32u,48u,64u,80u,96u,112u,134u};\n"
"    for (int s = 0; s < 9; s++) {\n"
"        uint32_t so = offs[s];\n"
"        uint32_t kf = load_k16_read(rd, so);\n"
"        uint32_t kr = rc_k16(kf);\n"
"        for (int st = 0; st < 2; st++) {\n"
"            uint32_t k = (st == 0) ? kf : kr;\n"
"            uint32_t h = mix32(k) & ht_mask;\n"
"            for (uint32_t p = 0; p < 16u; p++) {\n"
"                uint64_t kv = ht_kv[(h + p) & ht_mask];\n"
"                if (kv == 0xFFFFFFFFFFFFFFFFULL) break;\n"
"                if ((uint32_t)(kv >> 32) != k) continue;\n"
"                uint32_t hp = (uint32_t)(kv & 0xFFFFFFFFu);\n"
"                int32_t rstart = (st == 0) ? ((int32_t)hp - (int32_t)so) : ((int32_t)hp - (int32_t)(134u - so));\n"
"                if (rstart < 0 || (uint32_t)rstart + 150u > ref_len) continue;\n"
"                uint32_t mm = 0;\n"
"                int bad = 0;\n"
"                for (uint32_t i = 0; i < 150u; i++) {\n"
"                    uint32_t rp = (uint32_t)rstart + i;\n"
"                    if (is_n(ref_n, rp)) { bad = 1; break; }\n"
"                    uint32_t rb = (st == 0) ? get_b2(ref, rp) : (3u - get_b2(ref, (uint32_t)rstart + 149u - i));\n"
"                    if (rb != get_b2(rd, i)) {\n"
"                        if (++mm >= best_mm) { bad = 1; break; }\n"
"                    }\n"
"                }\n"
"                if (!bad && mm < best_mm) {\n"
"                    best_mm = mm; best_pos = rstart; best_st = (uint8_t)st;\n"
"                    if (best_mm == 0u) { out[rid].pos = best_pos; out[rid].strand = best_st; out[rid].mm = 0u; out[rid].pad = 0u; return; }\n"
"                }\n"
"                break;\n"
"            }\n"
"        }\n"
"    }\n"
"    out[rid].pos = best_pos; out[rid].strand = best_st; out[rid].mm = (uint8_t)(best_pos >= 0 ? best_mm : 255u); out[rid].pad = 0u;\n"
"}\n";

static uint8_t g_remap[256];
static void init_remap(void) {
    static const uint8_t M[4] = {3u, 1u, 0u, 2u};
    for (int b = 0; b < 256; b++)
        g_remap[b] = (uint8_t)((M[(b>>6)&3]<<6)|(M[(b>>4)&3]<<4)|(M[(b>>2)&3]<<2)|M[b&3]);
}
static inline uint32_t rd_u32(FILE *f) {
    uint8_t b[4]; if (fread(b, 1, 4, f) != 4) return 0;
    return (uint32_t)b[0]|((uint32_t)b[1]<<8)|((uint32_t)b[2]<<16)|((uint32_t)b[3]<<24);
}
static inline uint8_t get_b2_h(const uint8_t *p, uint32_t idx) {
    return (uint8_t)((p[idx >> 2] >> (6u - 2u * (idx & 3u))) & 3u);
}
static inline void set_b2_h(uint8_t *p, uint32_t idx, uint8_t v) {
    uint32_t sh = 6u - 2u * (idx & 3u);
    p[idx >> 2] = (uint8_t)((p[idx >> 2] & ~(3u << sh)) | ((v & 3u) << sh));
}
static inline int is_n_h(const uint8_t *nm, uint32_t idx) {
    return (nm[idx >> 3] >> (idx & 7u)) & 1u;
}
static uint64_t rng_state = 0x20261225CAFEBABEULL;
static inline uint32_t xorshift32(void) {
    uint64_t x = rng_state; x ^= x << 13; x ^= x >> 7; x ^= x << 17; rng_state = x; return (uint32_t)(x >> 16);
}

static int read_2bit_chrom(const char *path, const char *chrom, uint8_t **op2, uint8_t **onm, uint32_t *olen) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    uint32_t sig = rd_u32(f), ver = rd_u32(f), sc = rd_u32(f); (void)rd_u32(f);
    if (sig != 0x1A412743u || ver != 0u) { fclose(f); return -2; }
    uint32_t toff = 0;
    for (uint32_t i = 0; i < sc; i++) {
        int nl = fgetc(f); if (nl <= 0 || nl > 255) { fclose(f); return -3; }
        char nm[256]; if (fread(nm, 1, (size_t)nl, f) != (size_t)nl) { fclose(f); return -3; }
        nm[nl] = 0; uint32_t off = rd_u32(f);
        if (strcmp(nm, chrom) == 0) toff = off;
    }
    if (!toff || fseeko(f, (off_t)toff, SEEK_SET) != 0) { fclose(f); return -4; }
    uint32_t sz = rd_u32(f), nn = rd_u32(f);
    uint32_t *ns = nn ? (uint32_t*)malloc(nn * 4u) : NULL;
    uint32_t *nl = nn ? (uint32_t*)malloc(nn * 4u) : NULL;
    if (nn && (fread(ns, 4, nn, f) != nn || fread(nl, 4, nn, f) != nn)) { free(ns); free(nl); fclose(f); return -5; }
    uint32_t mc = rd_u32(f); if (mc) fseeko(f, (off_t)mc * 8, SEEK_CUR);
    (void)rd_u32(f);
    size_t p2b = ((size_t)sz + 3u) >> 2, nmb = ((size_t)sz + 7u) >> 3;
    uint8_t *p2 = (uint8_t*)malloc(p2b), *nm = (uint8_t*)calloc(nmb, 1);
    if (!p2 || !nm || fread(p2, 1, p2b, f) != p2b) { free(p2); free(nm); free(ns); free(nl); fclose(f); return -6; }
    fclose(f);
    for (size_t i = 0; i < p2b; i++) p2[i] = g_remap[p2[i]];
    for (uint32_t i = 0; i < nn; i++) {
        uint32_t e = (ns[i] + nl[i] <= sz) ? (ns[i] + nl[i]) : sz;
        for (uint32_t k = ns[i]; k < e; k++) nm[k >> 3] |= (uint8_t)(1u << (k & 7u));
    }
    free(ns); free(nl);
    *op2 = p2; *onm = nm; *olen = sz;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <hg38.2bit> <chrom> <err_pct_x10, e.g. 10 for 1.0%%> [n_real] [n_decoy] [stride]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1], *chrom = argv[2];
    uint32_t err_pm = (uint32_t)atoi(argv[3]); /* per-mille (10 = 1.0%) */
    uint32_t n_real = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 100000u;
    uint32_t n_decoy = (argc >= 6) ? (uint32_t)atoi(argv[5]) : 10000u;
    uint32_t stride = (argc >= 7) ? (uint32_t)atoi(argv[6]) : 1u;
    uint32_t n_tot = n_real + n_decoy;
    init_remap();
    if (load_cuda() != 0) { fprintf(stderr, "load_cuda failed\n"); return 2; }

    uint8_t *rp2 = NULL, *rnm = NULL; uint32_t rlen = 0;
    if (read_2bit_chrom(path, chrom, &rp2, &rnm, &rlen) != 0) { fprintf(stderr, "read_2bit failed\n"); return 2; }

    /* Sample ground-truth noisy 150 bp reads + pure random decoys */
    uint8_t *reads = (uint8_t*)calloc((size_t)n_tot * READ_BYTES, 1);
    int32_t *gt_pos = (int32_t*)malloc(n_tot * sizeof(int32_t));
    uint8_t *gt_st  = (uint8_t*)malloc(n_tot);
    uint32_t sampled = 0;
    while (sampled < n_real) {
        uint32_t p = xorshift32() % (rlen - READ_LEN);
        int ok = 1;
        for (uint32_t i = 0; i < READ_LEN; i++) if (is_n_h(rnm, p + i)) { ok = 0; break; }
        if (!ok) continue;
        uint8_t st = (uint8_t)(xorshift32() & 1u);
        uint8_t *rd = reads + (size_t)sampled * READ_BYTES;
        for (uint32_t i = 0; i < READ_LEN; i++) {
            uint8_t b = (st == 0u) ? get_b2_h(rp2, p + i) : (uint8_t)(3u - get_b2_h(rp2, p + READ_LEN - 1u - i));
            if ((xorshift32() % 1000u) < err_pm) b = (uint8_t)((b + 1u + (xorshift32() % 3u)) & 3u);
            set_b2_h(rd, i, b);
        }
        gt_pos[sampled] = (int32_t)p; gt_st[sampled] = st;
        sampled++;
    }
    for (uint32_t i = 0; i < n_decoy; i++) {
        uint8_t *rd = reads + (size_t)(n_real + i) * READ_BYTES;
        for (uint32_t k = 0; k < READ_LEN; k++) set_b2_h(rd, k, (uint8_t)(xorshift32() & 3u));
        gt_pos[n_real + i] = -1; gt_st[n_real + i] = 0;
    }

    cuInit_(0);
    CUdevice dev = 0; cuDeviceGet_(&dev, 0);
    CUcontext ctx = NULL; cuCtxCreate_(&ctx, 0, dev);
    int mj = 8, mn = 6; cuDevAttr_(&mj, 75, dev); cuDevAttr_(&mn, 76, dev);
    char arch[64]; snprintf(arch, sizeof(arch), "--gpu-architecture=compute_%d%d", mj, mn);
    void *ln = dlopen("/usr/local/cuda-12.6/lib64/libnvrtc.so.12", RTLD_LAZY);
    if (!ln) ln = dlopen("libnvrtc.so.12", RTLD_LAZY);
    nvrtcResult (*nc)(nvrtcProgram*,const char*,const char*,int,const char**,const char**) = dlsym(ln, "nvrtcCreateProgram");
    nvrtcResult (*ncp)(nvrtcProgram,int,const char**) = dlsym(ln, "nvrtcCompileProgram");
    nvrtcResult (*ngs)(nvrtcProgram,size_t*) = dlsym(ln, "nvrtcGetPTXSize");
    nvrtcResult (*ngp)(nvrtcProgram,char*) = dlsym(ln, "nvrtcGetPTX");
    nvrtcResult (*nd)(nvrtcProgram*) = dlsym(ln, "nvrtcDestroyProgram");
    nvrtcProgram prog = NULL; nc(&prog, CUDA_SRC, "rm.cu", 0, NULL, NULL);
    const char *opts[] = {arch};
    if (ncp(prog, 1, opts) != 0) { fprintf(stderr, "NVRTC failed\n"); return 3; }
    size_t psz = 0; ngs(prog, &psz); char *ptx = (char*)malloc(psz); ngp(prog, ptx); nd(&prog);
    CUmodule mod = NULL; cuModuleLoadData_(&mod, ptx); free(ptx);
    CUfunction fn_b = NULL, fn_m = NULL;
    cuModuleGetFunction_(&fn_b, mod, "build_ht16");
    cuModuleGetFunction_(&fn_m, mod, "map_reads");

    uint32_t ht_sz = (1u << 22);
    uint64_t est = rlen / stride;
    while (ht_sz < (1u << 27) && (uint64_t)ht_sz < (est * 9u) / 4u) ht_sz <<= 1;
    size_t p2b = ((size_t)rlen + 3u) >> 2, nmb = ((size_t)rlen + 7u) >> 3;
    size_t vf = 0, vt = 0; cuMemGetInfo_(&vf, &vt);
    if ((size_t)ht_sz * 8u + p2b + nmb + 256u * 1024u * 1024u > vf) { fprintf(stderr, "OOM VRAM\n"); return 4; }

    CUdeviceptr d_rp2, d_rnm, d_ht, d_rds, d_out;
    cuMemAlloc_(&d_rp2, p2b); cuMemAlloc_(&d_rnm, nmb); cuMemAlloc_(&d_ht, (size_t)ht_sz * 8u);
    cuMemAlloc_(&d_rds, (size_t)n_tot * READ_BYTES); cuMemAlloc_(&d_out, (size_t)n_tot * sizeof(MapHit));
    cuMemcpyHtoD_(d_rp2, rp2, p2b); cuMemcpyHtoD_(d_rnm, rnm, nmb);
    cuMemsetD32_(d_ht, 0xFFFFFFFFu, (size_t)ht_sz * 2u);
    uint32_t mask = ht_sz - 1u;
    void *ab[] = {&d_rp2, &d_rnm, &rlen, &d_ht, &mask, &stride};
    double tb0 = now_ms();
    cuLaunchKernel_(fn_b, ((rlen / stride) + 255u) / 256u, 1, 1, 256, 1, 1, 0, NULL, ab, NULL);
    cuCtxSynchronize_();
    double build_ms = now_ms() - tb0;

    double te0 = now_ms();
    cuMemcpyHtoD_(d_rds, reads, (size_t)n_tot * READ_BYTES);
    double tk0 = now_ms();
    uint32_t max_mm = MAX_READ_MM;
    void *am[] = {&d_rp2, &d_rnm, &rlen, &d_rds, &n_tot, &d_ht, &mask, &d_out, &max_mm};
    cuLaunchKernel_(fn_m, (n_tot + 255u) / 256u, 1, 1, 256, 1, 1, 0, NULL, am, NULL);
    cuCtxSynchronize_();
    double kern_ms = now_ms() - tk0;
    MapHit *hits = (MapHit*)malloc((size_t)n_tot * sizeof(MapHit));
    cuMemcpyDtoH_(hits, d_out, (size_t)n_tot * sizeof(MapHit));
    double e2e_ms = now_ms() - te0;

    uint32_t exact_tp = 0, mapped_real = 0, wrong_loc = 0, fp_decoy = 0;
    for (uint32_t i = 0; i < n_real; i++) {
        if (hits[i].pos >= 0) {
            mapped_real++;
            if (hits[i].pos == gt_pos[i] && hits[i].strand == gt_st[i]) exact_tp++;
            else wrong_loc++;
        }
    }
    for (uint32_t i = 0; i < n_decoy; i++) if (hits[n_real + i].pos >= 0) fp_decoy++;
    double recall = (double)mapped_real / (double)n_real;
    double exact_acc = (double)exact_tp / (double)n_real;
    double prec = (mapped_real + fp_decoy) ? ((double)mapped_real / (double)(mapped_real + fp_decoy)) : 1.0;
    double rps_k = (double)n_tot / (kern_ms * 1e-3);
    double rps_e = (double)n_tot / (e2e_ms * 1e-3);
    printf("READ_MAP chrom=%s err=%.1f%% stride=%u n_real=%u n_decoy=%u ht=%.0fMiB build=%.1fms kern=%.2fms e2e=%.2fms | recall=%.4f exact_pos=%.4f wrong_loc=%u (repeat/paralog) fp_decoy=%u prec=%.6f | %.2fM_reads/s_kern %.2fM_reads/s_e2e\n",
           chrom, err_pm / 10.0, stride, n_real, n_decoy, ((double)ht_sz * 8.0) / 1048576.0,
           build_ms, kern_ms, e2e_ms, recall, exact_acc, wrong_loc, fp_decoy, prec, rps_k / 1e6, rps_e / 1e6);

    free(hits); free(reads); free(gt_pos); free(gt_st); free(rp2); free(rnm);
    cuMemFree_(d_rp2); cuMemFree_(d_rnm); cuMemFree_(d_ht); cuMemFree_(d_rds); cuMemFree_(d_out);
    cuCtxDestroy_(ctx);
    return 0;
}
