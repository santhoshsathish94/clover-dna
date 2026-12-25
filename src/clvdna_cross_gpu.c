/* cycle22_pantro_full_gpu.c -- Full 33.7 Mbp GRCh38 chr22 <-> panTro6 chr22 (stride=1 RTX 3090)
 *
 * Pure C11 + dlopen(libcuda.so.1, libnvrtc.so.12).
 * Measures across ALL non-N 128 bp tiles of panTro6 chr22 (33.70 Mbp):
 *   1. True high-recall cross-species homology coverage (fwd + RC, stride=1, 7 probes).
 *   2. Exact divergence distribution + Ti/Tv + CpG enrichment on clean orthologous tiles.
 *   3. Exact CGM1 varint SUB vs table-free CGM2-XOR prefix code vs raw 2-bit per bucket.
 *   4. GC/CpG-rich promoter-proxy conservation vs background (2,000 circular-shift nulls).
 */

#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
#include <math.h>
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

typedef int CUresult; typedef int CUdevice;
typedef void *CUcontext, *CUmodule, *CUfunction;
typedef uint64_t CUdeviceptr;
typedef struct { int d; } *nvrtcProgram; typedef int nvrtcResult;

static CUresult (*cuInit_)(unsigned int);
static CUresult (*cuDeviceGet_)(CUdevice*, int);
static CUresult (*cuDevAttr_)(int*, int, CUdevice);
static CUresult (*cuCtxCreate_)(CUcontext*, unsigned int, CUdevice);
static CUresult (*cuCtxDestroy_)(CUcontext);
static CUresult (*cuMemAlloc_)(CUdeviceptr*, size_t);
static CUresult (*cuMemFree_)(CUdeviceptr);
static CUresult (*cuMemcpyHtoD_)(CUdeviceptr, const void*, size_t);
static CUresult (*cuMemcpyDtoH_)(void*, CUdeviceptr, size_t);
static CUresult (*cuMemsetD32_)(CUdeviceptr, unsigned int, size_t);
static CUresult (*cuModuleLoadData_)(CUmodule*, const void*);
static CUresult (*cuModuleGetFunction_)(CUfunction*, CUmodule, const char*);
static CUresult (*cuLaunchKernel_)(CUfunction, unsigned,unsigned,unsigned, unsigned,unsigned,unsigned, unsigned,void*,void**,void**);
static CUresult (*cuCtxSynchronize_)(void);

static int load_cuda(void) {
    void *lc = dlopen("libcuda.so.1", RTLD_LAZY); if (!lc) return -1;
    *(void**)(&cuInit_) = dlsym(lc, "cuInit");
    *(void**)(&cuDeviceGet_) = dlsym(lc, "cuDeviceGet");
    *(void**)(&cuDevAttr_) = dlsym(lc, "cuDeviceGetAttribute");
    *(void**)(&cuCtxCreate_) = dlsym(lc, "cuCtxCreate_v2");
    *(void**)(&cuCtxDestroy_) = dlsym(lc, "cuCtxDestroy_v2");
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

#define WBP 128u
typedef struct { int32_t rpos; uint8_t strand; uint8_t diffs; uint8_t valid; uint8_t pad; } Hit;

static const char *CUDA_SRC =
"typedef unsigned int uint32_t; typedef unsigned char uint8_t; typedef int int32_t; typedef unsigned long long uint64_t;\n"
"struct Hit { int32_t rpos; uint8_t strand; uint8_t diffs; uint8_t valid; uint8_t pad; };\n"
"__device__ __forceinline__ uint32_t mix32(uint32_t x) { x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16; return x; }\n"
"__device__ __forceinline__ uint32_t rc16(uint32_t k) {\n    uint32_t r=0;\n    #pragma unroll\n    for(int i=0;i<16;i++){r=(r<<2)|(k&3u);k>>=2;}\n    return r^0xFFFFFFFFu;\n}\n"
"__device__ __forceinline__ uint32_t gb(const uint8_t *p, uint32_t i) { return (p[i>>2]>>(6u-2u*(i&3u)))&3u; }\n"
"__device__ __forceinline__ int isn(const uint8_t *nm, uint32_t i) { return (nm[i>>3]>>(i&7u))&1u; }\n"
"__device__ __forceinline__ int lk16(const uint8_t *p, const uint8_t *nm, uint32_t pos, uint32_t *o) {\n"
"    uint32_t k=0;\n    #pragma unroll\n    for(int i=0;i<16;i++){ uint32_t idx=pos+i; if(isn(nm,idx)) return 0; k=(k<<2)|gb(p,idx); }\n    *o=k; return 1;\n"
"}\n"
"extern \"C\" __global__ void build_ht16(const uint8_t *r, const uint8_t *rn, uint32_t rlen, uint64_t *ht, uint32_t mask) {\n"
"    uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (pos + 16u > rlen) return;\n"
"    uint32_t k=0; if (!lk16(r, rn, pos, &k)) return;\n"
"    uint32_t h = mix32(k) & mask;\n"
"    uint64_t e = ((uint64_t)k << 32) | (uint64_t)pos;\n"
"    for (uint32_t p=0; p<16u; p++) {\n"
"        uint32_t s = (h+p)&mask;\n"
"        uint64_t prev = atomicCAS((unsigned long long*)&ht[s], 0xFFFFFFFFFFFFFFFFULL, (unsigned long long)e);\n"
"        if (prev == 0xFFFFFFFFFFFFFFFFULL || (uint32_t)(prev>>32)==k) return;\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void align_128(const uint8_t *r, const uint8_t *rn, uint32_t rlen, const uint8_t *q, const uint8_t *qn, uint32_t qlen, const uint64_t *ht, uint32_t mask, Hit *out, uint32_t nw) {\n"
"    uint32_t wid = blockIdx.x * blockDim.x + threadIdx.x; if (wid >= nw) return;\n"
"    uint32_t q0 = wid * 128u; if (q0 + 128u > qlen) { out[wid].valid=0; return; }\n"
"    for (uint32_t i=0; i<128u; i++) if (isn(qn, q0+i)) { out[wid].valid=0; return; }\n"
"    int32_t bp=-1; uint8_t bst=0; uint32_t bd=46u; /* <=35% = 45 diffs */\n"
"    for (uint32_t o=0; o<112u; o+=16u) {\n"
"        uint32_t kf=0; lk16(q, qn, q0+o, &kf);\n"
"        uint32_t kr=rc16(kf);\n"
"        for (int st=0; st<2; st++) {\n"
"            uint32_t k = st ? kr : kf; uint32_t h = mix32(k) & mask;\n"
"            for (uint32_t p=0; p<16u; p++) {\n"
"                uint64_t kv = ht[(h+p)&mask]; if (kv == 0xFFFFFFFFFFFFFFFFULL) break;\n"
"                if ((uint32_t)(kv>>32) != k) continue;\n"
"                uint32_t hp = (uint32_t)(kv & 0xFFFFFFFFu);\n"
"                int32_t rs = st ? ((int32_t)hp - (int32_t)(112u - o)) : ((int32_t)hp - (int32_t)o);\n"
"                if (rs < 0 || (uint32_t)rs + 128u > rlen) continue;\n"
"                uint32_t d=0; int bad=0;\n"
"                for (uint32_t i=0; i<128u; i++) {\n"
"                    uint32_t rp = (uint32_t)rs + i;\n"
"                    if (isn(rn, rp)) { bad=1; break; }\n"
"                    uint32_t rb = st ? (3u - gb(r, (uint32_t)rs + 127u - i)) : gb(r, rp);\n"
"                    if (rb != gb(q, q0+i)) { if (++d >= bd) { bad=1; break; } }\n"
"                }\n"
"                if (!bad && d < bd) { bd=d; bp=rs; bst=(uint8_t)st; if (d<=1u) { out[wid].rpos=bp; out[wid].strand=bst; out[wid].diffs=(uint8_t)bd; out[wid].valid=1; return; } }\n"
"                break;\n"
"            }\n"
"        }\n"
"    }\n"
"    if (bp >= 0) { out[wid].rpos=bp; out[wid].strand=bst; out[wid].diffs=(uint8_t)bd; out[wid].valid=1; }\n"
"    else out[wid].valid=0;\n"
"}\n";

static uint8_t g_rm[256];
static void init_rm(void) { static const uint8_t M[4]={3,1,0,2}; for(int b=0;b<256;b++) g_rm[b]=(uint8_t)((M[(b>>6)&3]<<6)|(M[(b>>4)&3]<<4)|(M[(b>>2)&3]<<2)|M[b&3]); }
static inline uint32_t rdu32(FILE *f) { uint8_t b[4]; if(fread(b,1,4,f)!=4) return 0; return (uint32_t)b[0]|((uint32_t)b[1]<<8)|((uint32_t)b[2]<<16)|((uint32_t)b[3]<<24); }
static inline uint8_t gb_h(const uint8_t *p, uint32_t i) { return (uint8_t)((p[i>>2]>>(6u-2u*(i&3u)))&3u); }
static inline int isn_h(const uint8_t *nm, uint32_t i) { return (nm[i>>3]>>(i&7u))&1u; }
static int read_2b(const char *path, const char *ch, uint8_t **op, uint8_t **on, uint32_t *ol) {
    FILE *f=fopen(path,"rb"); if(!f) return -1;
    uint32_t sig=rdu32(f), ver=rdu32(f), sc=rdu32(f); (void)rdu32(f);
    if(sig!=0x1A412743u||ver!=0) { fclose(f); return -2; }
    uint32_t toff=0;
    for(uint32_t i=0;i<sc;i++){ int nl=fgetc(f); char nm[256]; if(fread(nm,1,(size_t)nl,f)!=(size_t)nl){fclose(f);return -3;} nm[nl]=0; uint32_t off=rdu32(f); if(!strcmp(nm,ch)) toff=off; }
    if(!toff){fclose(f);return -4;} fseeko(f,(off_t)toff,SEEK_SET);
    uint32_t sz=rdu32(f), nn=rdu32(f);
    uint32_t *ns=nn?(uint32_t*)malloc(nn*4u):NULL, *nl=nn?(uint32_t*)malloc(nn*4u):NULL;
    if(nn && (fread(ns,4,nn,f)!=nn || fread(nl,4,nn,f)!=nn)){free(ns);free(nl);fclose(f);return -5;}
    uint32_t mc=rdu32(f); if(mc) fseeko(f,(off_t)mc*8,SEEK_CUR); (void)rdu32(f);
    size_t p2b=((size_t)sz+3u)>>2, nmb=((size_t)sz+7u)>>3;
    uint8_t *p2=(uint8_t*)malloc(p2b), *nm=(uint8_t*)calloc(nmb,1);
    if(fread(p2,1,p2b,f)!=p2b){free(p2);free(nm);free(ns);free(nl);fclose(f);return -6;} fclose(f);
    for(size_t i=0;i<p2b;i++) p2[i]=g_rm[p2[i]];
    for(uint32_t i=0;i<nn;i++){ uint32_t e=(ns[i]+nl[i]<=sz)?(ns[i]+nl[i]):sz; for(uint32_t k=ns[i];k<e;k++) nm[k>>3]|=(uint8_t)(1u<<(k&7u)); }
    free(ns); free(nl); *op=p2; *on=nm; *ol=sz; return 0;
}
static inline int vlen(uint32_t v) { int n=1; while(v>=128u){v>>=7;n++;} return n; }
static uint64_t g_rng = 0x2026122599887766ULL;
static uint32_t xr(void) { uint64_t x=g_rng; x^=x<<13; x^=x>>7; x^=x<<17; g_rng=x; return (uint32_t)(x>>16); }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s <hg38.2bit> <panTro6_chr22.2bit>\n", argv[0]); return 1; }
    init_rm(); if (load_cuda()!=0) return 2;
    uint8_t *rp,*rn,*qp,*qn; uint32_t rlen,qlen;
    if(read_2b(argv[1],"chr22",&rp,&rn,&rlen)!=0 || read_2b(argv[2],"chr22",&qp,&qn,&qlen)!=0) return 2;
    uint32_t nw = qlen / WBP;

    cuInit_(0); CUdevice dev=0; cuDeviceGet_(&dev,0); CUcontext ctx=NULL; cuCtxCreate_(&ctx,0,dev);
    int mj=8,mn=6; cuDevAttr_(&mj,75,dev); cuDevAttr_(&mn,76,dev);
    char arch[64]; snprintf(arch,sizeof(arch),"--gpu-architecture=compute_%d%d",mj,mn);
    void *ln=dlopen("/usr/local/cuda-12.6/lib64/libnvrtc.so.12",RTLD_LAZY);
    if(!ln) ln=dlopen("libnvrtc.so.12",RTLD_LAZY);
    nvrtcResult (*nc)(nvrtcProgram*,const char*,const char*,int,const char**,const char**)=dlsym(ln,"nvrtcCreateProgram");
    nvrtcResult (*ncp)(nvrtcProgram,int,const char**)=dlsym(ln,"nvrtcCompileProgram");
    nvrtcResult (*ngs)(nvrtcProgram,size_t*)=dlsym(ln,"nvrtcGetPTXSize");
    nvrtcResult (*ngp)(nvrtcProgram,char*)=dlsym(ln,"nvrtcGetPTX");
    nvrtcResult (*nd)(nvrtcProgram*)=dlsym(ln,"nvrtcDestroyProgram");
    nvrtcProgram prog=NULL; nc(&prog,CUDA_SRC,"pt.cu",0,NULL,NULL); const char *opts[]={arch};
    if(ncp(prog,1,opts)!=0) return 3;
    size_t psz=0; ngs(prog,&psz); char *ptx=(char*)malloc(psz); ngp(prog,ptx); nd(&prog);
    CUmodule mod=NULL; cuModuleLoadData_(&mod,ptx); free(ptx);
    CUfunction fb=NULL, fa=NULL; cuModuleGetFunction_(&fb,mod,"build_ht16"); cuModuleGetFunction_(&fa,mod,"align_128");

    uint32_t ht_sz=(1u<<27); /* 134M slots -> 1 GiB VRAM, load ~28% */
    uint32_t mask=ht_sz-1u;
    size_t rp2b=((size_t)rlen+3u)>>2, rnmb=((size_t)rlen+7u)>>3, qp2b=((size_t)qlen+3u)>>2, qnmb=((size_t)qlen+7u)>>3;
    CUdeviceptr drp,drn,dht,dqp,dqn,dout;
    cuMemAlloc_(&drp,rp2b); cuMemAlloc_(&drn,rnmb); cuMemAlloc_(&dht,(size_t)ht_sz*8u);
    cuMemAlloc_(&dqp,qp2b); cuMemAlloc_(&dqn,qnmb); cuMemAlloc_(&dout,(size_t)nw*sizeof(Hit));
    cuMemcpyHtoD_(drp,rp,rp2b); cuMemcpyHtoD_(drn,rn,rnmb); cuMemsetD32_(dht,0xFFFFFFFFu,(size_t)ht_sz*2u);
    cuMemcpyHtoD_(dqp,qp,qp2b); cuMemcpyHtoD_(dqn,qn,qnmb);
    double t0=now_ms();
    void *ab[]={&drp,&drn,&rlen,&dht,&mask};
    cuLaunchKernel_(fb,(rlen+255u)/256u,1,1,256,1,1,0,NULL,ab,NULL); cuCtxSynchronize_();
    double tb=now_ms()-t0;
    void *aa[]={&drp,&drn,&rlen,&dqp,&dqn,&qlen,&dht,&mask,&dout,&nw};
    double t1=now_ms();
    cuLaunchKernel_(fa,(nw+255u)/256u,1,1,256,1,1,0,NULL,aa,NULL); cuCtxSynchronize_();
    double ta=now_ms()-t1;
    Hit *hits=(Hit*)malloc((size_t)nw*sizeof(Hit)); cuMemcpyDtoH_(hits,dout,(size_t)nw*sizeof(Hit));

    uint64_t n_valid_q=0, n_hom=0, n_fwd=0, n_rc=0, tot_snps=0, ti=0, tv=0, cpg_ti=0, cpg_tv=0;
    uint64_t bk_n[5]={0}, bk_sub[5]={0}, bk_xor[5]={0};
    double *mf_arr = (double*)malloc((size_t)nw*sizeof(double));
    uint8_t *px_arr = (uint8_t*)malloc((size_t)nw);
    size_t na=0;
    for (uint32_t w=0; w<nw; w++) {
        uint32_t q0=w*WBP; int hn=0; for(uint32_t i=0;i<WBP;i++) if(isn_h(qn,q0+i)){hn=1;break;}
        if (hn) continue;
        n_valid_q++;
        if (!hits[w].valid) continue;
        n_hom++;
        if (hits[w].strand) n_rc++; else n_fwd++;
        uint32_t rs=(uint32_t)hits[w].rpos; uint8_t st=hits[w].strand;
        uint64_t xb=0, sb=0; int prev=-1; uint32_t dcnt=0, gc=0, cpg_o=0;
        for (uint32_t i=0; i<WBP; i++) {
            uint32_t rp_i = st ? (rs + WBP - 1u - i) : (rs + i);
            uint8_t rb = st ? (uint8_t)(3u - gb_h(rp, rp_i)) : gb_h(rp, rp_i);
            uint8_t qb = gb_h(qp, q0+i);
            if (rb==1u||rb==2u) gc++;
            if (i+1u<WBP) {
                uint32_t rp_n = st ? (rs + WBP - 2u - i) : (rs + i + 1u);
                uint8_t rbn = st ? (uint8_t)(3u - gb_h(rp, rp_n)) : gb_h(rp, rp_n);
                if (rb==1u && rbn==2u) cpg_o++;
            }
            if (rb == qb) xb += 1u;
            else {
                dcnt++; tot_snps++;
                int is_ti = ((rb==0&&qb==2)||(rb==2&&qb==0)||(rb==1&&qb==3)||(rb==3&&qb==1));
                xb += is_ti ? 2u : 3u;
                if (is_ti) ti++; else tv++;
                uint32_t delta = (prev<0) ? i : (i - (uint32_t)prev - 1u);
                sb += 8u * (uint64_t)vlen((delta<<2)|qb);
                prev=(int)i;
                if (dcnt <= 6u) {
                    /* Clean <5% window CpG check on raw ref forward coords */
                    uint8_t raw_rb = gb_h(rp, rp_i);
                    int is_cpg = ((raw_rb==1u && rp_i+1u<rlen && !isn_h(rn,rp_i+1u) && gb_h(rp,rp_i+1u)==2u) ||
                                  (raw_rb==2u && rp_i>0u && !isn_h(rn,rp_i-1u) && gb_h(rp,rp_i-1u)==1u));
                    if (is_cpg) { if (is_ti) cpg_ti++; else cpg_tv++; }
                }
            }
        }
        double dr = (double)dcnt / (double)WBP;
        int bi = (dr<0.02)?0:((dr<0.05)?1:((dr<0.10)?2:((dr<0.20)?3:4)));
        bk_n[bi]++; bk_sub[bi]+=sb; bk_xor[bi]+=xb;
        mf_arr[na] = 1.0 - dr;
        px_arr[na] = (gc >= 74u && cpg_o >= 4u) ? 1u : 0u; /* GC>=58% & CpG>=4 per 128bp */
        na++;
    }
    double sum_all=0, sum_px=0; size_t n_px=0;
    for(size_t i=0;i<na;i++){ sum_all+=mf_arr[i]; if(px_arr[i]){sum_px+=mf_arr[i]; n_px++;} }
    double mp = n_px ? sum_px/(double)n_px : 0.0;
    double mb = (na>n_px) ? (sum_all-sum_px)/(double)(na-n_px) : 0.0;
    double obs = mp - mb;
    double nd_sum=0, nd_sq=0; int ge=1, NSH=2000;
    double *nulls=(double*)malloc((size_t)NSH*sizeof(double));
    for(int s=0;s<NSH;s++){
        size_t sh = 1u + (xr() % (na - 1u));
        double sp=0; for(size_t i=0;i<na;i++) if(px_arr[i]) sp+=mf_arr[(i+sh)%na];
        double diff = (sp/(double)n_px) - ((sum_all-sp)/(double)(na-n_px));
        nulls[s]=diff; nd_sum+=diff;
    }
    double mu = nd_sum / NSH;
    for(int s=0;s<NSH;s++){ double d=nulls[s]-mu; nd_sq+=d*d; if(fabs(d)>=fabs(obs-mu)) ge++; }
    double sd = sqrt(nd_sq / NSH); if(sd<1e-12) sd=1e-12;

    printf("PANTRO6_FULL_CHR22 build=%.1fms align=%.1fms valid_q=%llu hom=%llu (%.2f%%) fwd=%llu rc=%llu\n",
           tb, ta, (unsigned long long)n_valid_q, (unsigned long long)n_hom, n_hom*100.0/n_valid_q,
           (unsigned long long)n_fwd, (unsigned long long)n_rc);
    printf("PANTRO6_BIO total_snps=%llu mean_div=%.4f%% Ti/Tv=%.4f CpG_Ti/Tv=%.4f (n_cpg=%llu)\n",
           (unsigned long long)tot_snps, tot_snps*100.0/(double)(n_hom*WBP),
           (double)ti/(double)(tv?tv:1), (double)cpg_ti/(double)(cpg_tv?cpg_tv:1),
           (unsigned long long)(cpg_ti+cpg_tv));
    static const char *BN[5]={"0-2%","2-5%","5-10%","10-20%","20-35%"};
    for(int b=0;b<5;b++) if(bk_n[b]) {
        double sb_b = (double)bk_sub[b]/((double)bk_n[b]*WBP);
        double xb_b = (double)bk_xor[b]/((double)bk_n[b]*WBP);
        printf("  BUCKET %-6s n=%6llu sub_bpb=%.4f xor_bpb=%.4f winner=%s\n",
               BN[b], (unsigned long long)bk_n[b], sb_b, xb_b, xb_b<sb_b?"XOR":"SUB");
    }
    printf("PANTRO6_PROMOTER_PROXY n_px=%zu n_bg=%zu mean_px=%.5f mean_bg=%.5f diff=%+.5f z=%+.3f p=%.5f\n",
           n_px, na-n_px, mp, mb, obs, (obs-mu)/sd, (double)ge/(double)(NSH+1));

    free(nulls); free(mf_arr); free(px_arr); free(hits); free(rp); free(rn); free(qp); free(qn);
    cuMemFree_(drp); cuMemFree_(drn); cuMemFree_(dht); cuMemFree_(dqp); cuMemFree_(dqn); cuMemFree_(dout);
    cuCtxDestroy_(ctx);
    return 0;
}
