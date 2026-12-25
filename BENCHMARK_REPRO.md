# Reproducible Benchmark Guide (`clover-dna` vs `AGC v3.2.5`)

Every headline number in [README.md](README.md) and [COMMUNITY_LEARNINGS.md](COMMUNITY_LEARNINGS.md) can be reproduced on Linux x86_64 using `gcc`, `python3` (>= 3.10), and runtime `libzstd.so.1` (plus an optional `24 GB` NVIDIA GPU with `libcuda.so.1` and `libnvrtc.so.12`).

---

## 1. Zero-Download Sanity Check
```bash
make test
```
Checks:
- Syntax compilation of all Python tools.
- `clvdna_bundle.py` pack/list byte conservation, cyclic `parent_id` rejection, and corrupted-header rejection.
- Exact `SHA-256` verification of every committed JSON manifest under `results/`.
- LF-only line endings, zero BOM, and zero internal leaks.

---

## 2. Official Input Genomes (Public UCSC `.2bit` / T2T Assemblies)
Place canonical `chr1..chr22, chrX, chrY` `.2bit` files in `genomes/`:
- `genomes/hg38.2bit` (`GRCh38`)
- `genomes/hs1.2bit` (`T2T-CHM13v2.0`)
- `genomes/hg002_mat.2bit` (`T2T-HG002v1.1` maternal, `chr1..chr22, chrX`)
- `genomes/hg002_pat.2bit` (`T2T-HG002v1.1` paternal, `chr1..chr22, chrY`)
- Optional baseline: official `AGC v3.2.5` binary from `refresh-bio/agc`.

---

## 3. CPU Compressor & Random-Access Extractor (`0 MiB` GPU VRAM)
```bash
make cpu
./bin/clvdna_cpu encode genomes/hg38.2bit genomes/hs1.2bit hs1_cpu.cdna 24 19 32 4 24
./bin/clvdna_cpu extract hs1_cpu.cdna genomes/hg38.2bit chr22 1
```
*(Arguments: `encode <ref.2bit> <qry.2bit> <out> <threads> <zstd_lvl> <k_self> [stride] [n_chroms]`, `extract <arch> <ref.2bit> <chrom> <verify_sha>`.)*

---

## 4. `24 GB` GPU Compressor (`clvdna_gpu`) & Multi-Genome Bundle (`clvdna_bundle.py`)
```bash
make gpu
# Compress 3 genomes (24/24 + 23/23 + 23/23 exact SHA-256 verified)
./bin/clvdna_gpu genomes/hg38.2bit genomes/hs1.2bit       hs1_v5_z19.cdna       24  19 4 64
./bin/clvdna_gpu genomes/hs1.2bit  genomes/hg002_mat.2bit hg002_mat_v5_z19.cdna 23  19 4 64
./bin/clvdna_gpu genomes/hs1.2bit  genomes/hg002_pat.2bit hg002_pat_v5_z19.cdna 23Y 19 4 64

# Verify 100% lossless SHA-256 per chromosome
./bin/clvdna_cpu extract hs1_v5_z19.cdna genomes/hg38.2bit chr1 1
./bin/clvdna_cpu extract hg002_pat_v5_z19.cdna genomes/hs1.2bit chrY 1

# Pack & test 0/1/2-hop extraction from one unified 4-genome bundle
python3 src/clvdna_bundle.py pack --out human4.cdnam \
  --member "hg38:-1:0:hg38.2bit.zst19" \
  --member "hs1:0:1:hs1_v5_z19.cdna" \
  --member "hg002_mat:1:1:hg002_mat_v5_z19.cdna" \
  --member "hg002_pat:1:1:hg002_pat_v5_z19.cdna"
python3 src/clvdna_bundle.py extract human4.cdnam hg002_mat chr22 out_chr22.raw
```

---

## 5. `VCF v4.2` / `Ti/Tv` Audit, Read-Map, 3-mer Ceiling & `panTro6 chr22`
```bash
# Ti/Tv, CpG & residual entropy check
python3 src/clvdna_vcf_audit.py --arch hs1_v5_z19.cdna --ref genomes/hg38.2bit \
  --chroms chr1,chr9,chr13,chr15,chr22,chrX,chrY --out-json results/hs1_titv.json --vcf-chr22 hs1_chr22.vcf

# Single-chromosome 150 bp noisy read mapping (100K real + 10K random decoys)
./bin/clvdna_readmap_gpu genomes/hg38.2bit chr22 10 100000 10000 1

# Leave-half-out 1 Mbp spatial CV trinucleotide/CpG ceiling vs zstd -19
python3 src/clvdna_context_cv.py --arch hs1_v5_z19.cdna --ref genomes/hg38.2bit \
  --chroms chr1,chr9,chr22,chrX,chrY --out-json results/trinuc_hs1.json

# Fetch ONLY panTro6 chr22 (~8 MiB via HTTP Range) and run full 33.7 Mbp GPU benchmark
python3 -c 'import sys; sys.path.insert(0, "src"); import clvdna_cross_fetch as c; from pathlib import Path; c.fetch_2bit_chrom_remote("https://hgdownload.soe.ucsc.edu/goldenPath/panTro6/bigZips/panTro6.2bit", "chr22", Path("/tmp/panTro6_chr22.2bit"))'
./bin/clvdna_cross_gpu genomes/hg38.2bit /tmp/panTro6_chr22.2bit
```

## Notes on Reproducibility & Fairness
- `clvdna_gpu` queries GPU compute capability dynamically (`cuDeviceGetAttribute`) and checks `cuMemGetInfo()` before allocating.
- `AGC v3.2.5` should be compared at matched thread counts (`-t 24`) on the same host for timing parity; note `T2T-CHM13v2.0` and `T2T-HG002v1.1` share the same HG002 `chrY` assembly.
