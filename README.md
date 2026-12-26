# clover-dna (`clvdna`)

**Interactive explorer:** [cloverframework.com/dna/](https://cloverframework.com/dna/) · **License:** MIT

Fast, lossless, zero-dependency **C11 + optional CUDA** reference/graph DNA compressor and benchmark suite — compressing **4 whole human genomes into `698.47 MiB`**, **45–74% smaller** and **2.5–3.9× faster** than `AGC v3.2.5` on a single `24 GB` consumer GPU (`RTX 3090`), with **`70 / 70` exact `SHA-256` lossless verification**.

> **Honest science first:** This repo credits existing production tools (`AGC`, `MBGC`, `NAF`, `HPRC`, `Minigraph-Cactus`, `Minimap2`) and documents **both** wins and honest limits — including where neural SNP coding hits a hard `< 30 KB` ceiling and where our benchmarks are single-chromosome prototypes.

---

## Headline Results (All `SHA-256` Verified Lossless)

| Benchmark | `AGC v3.2.5` | `clvdna` GPU (`zstd -19`) | Size vs `AGC` | Warm / Cold Time |
| :--- | ---: | ---: | ---: | ---: |
| **`T2T-CHM13v2.0` (`hs1`) vs `GRCh38`** (`24` chr, `3.12 Gbp`) | `38.77 MiB` (`19.17×`) | **`21.39 MiB`** (**`34.75×`**, `0.0575 bpb`) | **`−44.8%`** | **`8.67 s` / `9.39 s`** (`zstd -6`: `22.91 MiB` in **`7.08 s`**) |
| **`T2T-HG002v1.1` maternal vs `hs1`** (`23` chr) | `30.76 MiB` (`23.65×`) | **`12.96 MiB`** (**`56.14×`**, `0.0356 bpb`) | **`−57.9%`** | **`6.42 s` / `7.18 s`** |
| **`T2T-HG002v1.1` paternal vs `hs1`** (`23Y`, gapless `chrY`)* | `50.44 MiB` (`17.81 s`) | **`12.90 MiB`** (**`54.48×`**, `0.0366 bpb`) | **`−74.4%` (`3.91×`)** | **`7.04 s` / `7.78 s`** (`2.53×` faster) |
| **Multi-genome bundle (`clvdna_bundle.py`)** | `701.44 MiB` (**`2`** genomes) | **`698.47 MiB`** (**`4`** genomes!) | **4 < 2 genomes** | `4/4` `0/1/2`-hop `SHA-256` OK |

*\*Honest disclosure: `T2T-CHM13v2.0` and `T2T-HG002v1.1` share the same HG002 Y-chromosome assembly (`~3 KB` / `0.0004 bpb` `chrY` delta). Excluding `chrY`, the 22 independent autosomes compress to `12.90 MiB` (`0.0374 bpb`, `53.4×`). Speedups (`2.5–3.9×`) compare against **same-host** `AGC v3.2.5 -t 24` (`hg002_pat`: `17.81 s` vs `7.04 s`; `hs1` incr.: `27.64 s` vs `7.08 s` `zstd -6`); on a separate dedicated 32-thread CPU host, `AGC` incremental add ran in `6.8–9.4 s` (`1.33×` slower than `7.08 s`).*

---

## Three Concrete Findings for the Genomics Community

1. **Checking `Ti/Tv` caught a tile-edge frame-shift leak — and unlocked `15–19%` extra compression:**
   Fixed `64 bp` tiles absorbed `1–5 bp` indel overhangs as fake mismatches (`0–7 bp` edges had `Ti/Tv = 0.676` vs `ULTRA_CLEAN` interior **`2.108`**). Adding a lossless **MDL edge-trim + exact-base bidirectional indel snap** (`src/clvdna_gpu.c`, zero extra GPU time) deleted **`994,119` fake SNPs**, raised pooled `Ti/Tv` from **`1.17 → 1.53`** (`chrX = 1.72`, `CpG Ti/Tv = 3.52`), and slashed archive size from `25.24 → 21.39 MiB` (`hs1`) and `16.08 → 12.96 MiB` (`hg002_mat`).
2. **Don't waste neural networks on human SNP differences (`< 0.1%` ceiling):**
   Leave-half-out `1 Mbp` spatial cross-validation (`src/clvdna_context_cv.py`) proves a full `192`-context trinucleotide + `CpG` model saves only **`0.064 bits/diff`** (`3.6 KB` on `chr1`, `< 30 KB` genome-wide) over `H0`/`zstd -19`. By contrast, leftover literals still compress to **`0.125 bpb` (`chrY`)**, **`0.455 bpb` (`chr9`)**, and **`0.917 bpb` (`chr22`)** — repeat/HOR coding is where megabytes remain.
3. **Adaptive `SUB → XOR` crossover scales cleanly to `33.7 Mbp` human–chimp `chr22`:**
   On `GRCh38 chr22 ↔ panTro6 chr22` (`src/clvdna_cross_gpu.c`, `13.2 ms` build + `1.6 ms` align, **`97.66%` cov**): sparse `SUB` wins at `0–10%` divergence, breaks even at `10–20%`, and table-free **`Z₂²` XOR** crushes both at `20–35%` (**`1.438`** vs `2.215 bpb` `SUB` / `2.00` raw). `GC/CpG`-rich promoter-proxy windows (`n = 24,260`) show `+0.00380` higher match (`z = +3.449`, `p = 0.00050`, `2,000` circular shifts; sequence-defined proxy caveat applies).

**Bonus — Pure-C11 `2-bit` repeat/RC/fuzzy literal coder (`src/clvdna_rep2bit.c`, `make rep2bit`):**
Standalone prototype targeting the leftover repeat/HOR literal bottleneck flagged above (`zero compile-time deps`, loads `libzstd.so.1` at runtime via `dlopen`; `ACGT`-only — strips headers, case, `N`, and IUPAC). Verified **`39/39` exact round-trips** across `13` real `T2T-CHM13v2.0` + phage/viral sequences plus **`ASan + UBSan` `selftest`** (`3/3` round-trips + `9/9` malformed-input rejects + empty). Beats raw byte-aligned `zstd -19` on: `hs1_chrY_hsat_dark_40M` (**`−16.6%`**, `16,396` vs `19,666 B`, `51 ms` vs `195 ms` enc), `MN908685.1` (`ex`: **`−7.4%`**, `ex+rc+fz`: **`−7.2%`**, `176 KB` DTR), `hs1_chr22_p_arm_dark_4M` (**`−6.7%`**), `hs1_chrX_euchromatin_50M` (**`−6.4%`**), and `hs1_chrY_euchromatin_10M` (**`−3.7%`**). *Honest trade-offs:* `ex+rc+fz` encodes **`2–9.3×` slower** on euchromatin/phage (e.g., `pelagi` `397 ms` vs `42.6 ms`, `chrX_eu` `238 ms` vs `26.9 ms`), decodes in `0–3 ms` vs `zstd-19` `0.0–0.6 ms`, and trails `zstd -19` on non-repeat coding DNA (`ex`: `+0.4–3.1%`; `ex+rc+fz`: `+0.7–4.9%`). Planned next step (not yet implemented in code): wire a `1-bit` `min(zstd, rep2bit)` MDL fallback into `clvdna_cpu`/`clvdna_gpu`. Full table: [`results/rep2bit/rep2bit_t2t_heldout.json`](results/rep2bit/rep2bit_t2t_heldout.json).

**Bonus GPU throughput check (`src/clvdna_readmap_gpu.c`):** Single-chromosome `chr22` `150 bp` noisy read mapping (`100K` real + `10K` random decoys) runs at **`54.3–58.3M reads/s` kernel** (`44.0–46.4M` e2e), **`97.8%` recall** (`92.5%` exact pos) at `1.0%` error, **`0 / 10,000` decoy FPs (`100.00%` precision)**. *(Single-chrom ungapped benchmark, not a full-genome CIGAR aligner.)*

---

## Quickstart (3 Commands on Linux)

Zero external build libraries required — binaries load `libzstd.so.1`, `libcuda.so.1`, and `libnvrtc.so.12` dynamically at runtime via `dlopen`.

```bash
make test          # Run 0B verification + result SHA-256 manifest + leak check (no genomes needed!)
make cpu           # Build bin/clvdna_cpu (pure C11 + OpenMP + libzstd)
make rep2bit       # Build bin/clvdna_rep2bit (pure C11 2-bit repeat+RC+fuzzy literal coder)
make gpu           # Build bin/clvdna_gpu, bin/clvdna_readmap_gpu, bin/clvdna_cross_gpu (needs NVIDIA GPU)
```

Full reproduction against `GRCh38`, `T2T-CHM13v2.0`, `T2T-HG002v1.1`, `panTro6 chr22`, and `AGC v3.2.5`: see [BENCHMARK_REPRO.md](BENCHMARK_REPRO.md).

---

## Repository Layout

```text
clover-dna/
├── src/
│   ├── clvdna_cpu.c           # Pure-C11 CPU compressor & random-access extractor (OpenMP + libzstd)
│   ├── clvdna_gpu.c           # 24 GB GPU compressor (64 bp tiles + sticky diag + MDL trim + indel snap)
│   ├── clvdna_rep2bit.c       # Pure-C11 2-bit repeat + RC + fuzzy 1-bp SNP literal coder (CLV2R1)
│   ├── clvdna_bundle.py       # Self-contained multi-genome bundle with 0/1/2-hop SHA-256 extract
│   ├── clvdna_vcf_audit.py    # VCF v4.2 exporter + Ti/Tv + CpG + residual entropy audit
│   ├── clvdna_readmap_gpu.c   # chr22 150 bp noisy read-mapping GPU benchmark
│   ├── clvdna_context_cv.py   # Leave-half-out 1 Mbp spatial CV trinucleotide/CpG ceiling audit
│   ├── clvdna_cross_fetch.py  # HTTP Range single-chrom .2bit fetcher & cross-species window analysis
│   └── clvdna_cross_gpu.c     # Full 33.7 Mbp GRCh38 chr22 <-> panTro6 chr22 RTX 3090 benchmark
├── tests/verify_bundle.py     # Zero-download self-test & SHA-256 integrity suite
├── results/                   # Verified JSON outputs + .sha256 manifests
├── docs/index.html            # Self-contained offline interactive benchmark explorer (GitHub Pages ready)
├── COMMUNITY_LEARNINGS.md     # Full technical findings, ablations & fairness disclosures
├── BENCHMARK_REPRO.md         # Step-by-step reproduction guide
├── OUTREACH.md                # Draft posts for AGC Discussion, Reddit, HN, X/Bluesky
├── CITATION.cff               # Citation metadata
└── LICENSE                    # MIT
```

> **Note on wire-format magic bytes:** Binary archive headers retain `"F3C2"` / `"F3M1"` magic tags internally for exact byte-level reproducibility with the published benchmark results.

## License
MIT — see [LICENSE](LICENSE). All benchmark sequences are public assemblies (`GRCh38`, `T2T-CHM13v2.0`, `T2T-HG002v1.1`, `panTro6`).
