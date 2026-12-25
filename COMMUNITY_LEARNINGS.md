# What This Experiment Measured — Honest Findings for the Genomics Community

**Scope:** Standalone, zero-dependency C11 + Python experiments measuring lossless reference/graph DNA compression, repeat-unmasked (`maskBlocks`-ignored) dark regions, and `0B` deterministic copy vs small neural sequence models across `GRCh38`, `T2T-CHM13v2.0` (`hs1`), `T2T-HG002v1.1` maternal, human mtDNA (`N = 10`), and unseen cross-species mammalian/primate mtDNA (`N = 10`).

---

## 1. Credit First — What Already Exists
This project does **not** claim to replace production genomics tools:
- **Pangenome variation graphs:** `HPRC`, `Minigraph-Cactus`, `PGGB`, `vg` / `GBZ`.
- **Production multi-sample FASTA archives:** `AGC`, `MBGC`, `NAF`, `Spring`, `CRAM`.
- **Spaced seeds (including codon wobble masks):** `PatternHunter (2002)`, `BLAST`, `LAST`, `Minimap2`.
- **2-bit packed DNA:** UCSC `.2bit`.

---

## 2. Five Concrete, Reproducible Learnings the Community Can Use

### Learning 1 — `F3C1-v2` Structural Decomposition + Off-the-Shelf Entropy Coding Beats `AGC v3.2.5` by `26–29%` on `GRCh38 → T2T-CHM13v2.0` (`24/24` SHA-256 Lossless)
Measured directly on the exact same `3,117,275,501 bp` (`chr1..chr22, chrX, chrY`) extracted from `.2bit`:

| Method | Size | Bits/bp | Ratio vs `.2bit` | Wall Time | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Raw UCSC `.2bit` (`hs1` alone) | `743.22 MiB` | `2.0000` | `1.00×` | — | Uncompressed 2-bit baseline |
| `zstd -3` (`hs1.fa`, no-ref) | `869.48 MiB` | `2.3398` | `0.85×` | `1.81 s` | ASCII `ACGTN`, not packed 2-bit |
| `zstd -19` (`hs1.fa`, no-ref) | `702.42 MiB` | `1.8902` | `1.06×` | `323.16 s` | ASCII `ACGTN`, not packed 2-bit |
| `AGC v3.2.5` (`create -t 8`, default `-k 31 -l 20`) | `38.77 MiB` | `0.1043` | `19.17×` | `66.29 s` | `hs1` marginal over `hg38`; `24/24` SHA-256 OK |
| `AGC v3.2.5 -a` (adaptive mode, `-t 8`) | `38.77 MiB` | `0.1043` | `19.17×` | `69.70 s` | Identical marginal size |
| `AGC v3.2.5 -k 17` (min k-mer, `-t 8`) | `42.54 MiB` | `0.1145` | `17.47×` | `65.84 s` | More sensitive k-mer did not beat default |
| `F3C1-v2` raw (Cycle 12, byte-aligned varints) | `55.20 MiB` | `0.1485` | `13.46×` | `317.45 s` | `+42.4%` larger than `AGC` before entropy coding |
| **`F3C1-v2 + zstd -19`** | **`28.61 MiB`** | **`0.0770`** | **`25.98×`** | `~323 s` | **`-26.2%` vs `AGC`**; `SHA-256` exact |
| **`F3C1-v2 + xz -6`** | **`27.71 MiB`** | **`0.0746`** | **`26.82×`** | `~323 s` | **`-28.5%` vs `AGC`**; `SHA-256` exact |

**Mandatory fairness disclosures:**
- `AGC v3.2.5` is a **multi-sample random-access archive** storing contig names and block indexes, and ran **`4.8×` faster total** (`66.29 s` vs `317.45 s`, `~39×` faster incremental `hs1` addition!).
- `F3C1-v2 + zstd -19 / xz -6` compresses one **concatenated solid 24-chrom stream** without per-chrom index or contig names.
- Raw `F3C1-v2` (`55.20 MiB`) lost to `AGC` by `42.4%`. The actionable lesson: **structural coverage (`99.07%`: `94.35%` fwd + `3.57%` RC + `1.15%` novel self-masters) matters enormously once paired with entropy coding**, and putting `AGC`'s fast indexing/random access on top of `F3C1-v2`'s RC + self-master decomposition is a clear win for future compressors.

### Learning 2 — Tiny MDL-Gated `fwd+rc` Multi-Length Self-Masters (`171 / 256 / 340 bp`) Cut `chrY` Literals by `81.4%`
Upgrading `F3C1` from `K_self = 8` fixed-`256 bp` forward-only self-masters (`57.86 MiB`, `13.27 MiB` lit) to `K_self = 32` **`fwd+rc` canonical `12`-mer multi-length (`171/256/340 bp`) self-masters with per-master exact MDL pruning** improved **every single chromosome (`24/24` strictly smaller!)**:
- Total: `57.86 MiB → 55.20 MiB` (`-2.66 MiB`, `lit: 13.27 → 7.80 MiB`, `-41.2%`).
- **`chrY`:** `6.43 → 4.80 MiB` (`-1.64 MiB`), `self_cov: 0.21% → 17.46%` (`83×` higher!), `lit: 3.38 MiB → 628 KB` (`-81.4%`).
- **`chrX`:** MDL gate kept `0` self-masters automatically (zero bloat, fixing Cycle 10's `chr15 +14.3 KB` bloat).

### Learning 3 — Clean Divergence Phase Transition: Sparse Diff (`<= 11%`) → Table-Free `Z₂²` XOR (`14–35%`)
Across unseen mammalian/primate mtDNA (`N = 10`, `41,168 B` raw `2`-bit, `10/10` exact `SHA-256`):
- Cycle 10 exact `12`-mer (`CGM1`): `34,731 B` (`xz6 = 31,196 B`) — *Bos taurus* `5.9%`, *Mus musculus* `3.8%`.
- Cycle 11a additive `4×` spaced `12`-of-`18` seeds + `MAX_BAD = 2`: lifted **raw homology** on *Bos taurus* to **`81.4%`** (`dr = 22.6%`, `Z₂² H = 1.103 bpb`, transitions `51.0%`) and *Mus musculus* to **`76.9%`** (`dr = 24.3%`, `Z₂² H = 1.169 bpb`, transitions `46.7%`). Yet `CGM1` varint `COPY_SUB` hit its exact analytical `~22–25%` breakeven (`33.3%` wobble costs `2.67 bpb > 2.00 bpb` raw!).
- Cycle 11b **`CGM2` `OP_COPY_XOR`** (single table-free prefix code on `d = p ^ c`: `0` = match, `10` = transition, `110`/`111` = transversions): dropped cohort to **`29,688 B` (`1.4424 bpb`, `xz6 = 25,120 B`, `-6,076 B` vs Cycle 10!)**, and synthetic `33.3%` codon wobble from `2,503 B` (`2.00 bpb`) to **`1,741 B` (`1.393 bpb`, `100.0%` XOR coverage)**.
- Sharp automatic crossover: `0–4%` XOR for `Pan`/`Homo`/`Gorilla` vs **`59–80%` XOR** for `Pongo`/`Hylobates`/`Macaca`/`Bos`/`Mus`.

### Learning 4 — Strict MDL Pruning Exposes When Clades *Help* vs *Bloat* a Graph
- On closely related human mtDNA (`humans_10`, `7,038 B` flat): two `-2/-3 B` Steiner-bridge nodes unlocked profitable clade splits down to **`5,493 B` (`7.542×`)**.
- On diverged cross-species mtDNA (`unseen_mt10`): `6` forced textbook clades bloated **`+410 B`**, and exact MDL pruning collapsed them cleanly back to `0`.
- On **3 real humans (`GRCh38 + T2T-CHM13v2.0 + T2T-HG002v1.1_mat`, `6` diverse chroms: `chr1, chr9, chr13, chr15, chr22, chrX`)**: **`1,123,980` (`44.8%`)** of comparable `hs1` diffs vs `GRCh38` were **shared identical alt bases** with `HG002_mat`!
  - `Star`: **`42.64 MiB`**
  - `Split_Root` (`GRCh38 → Anc(shared SNPs)` → `{hs1, hg002_mat}`): **`41.69 MiB`** (`-2.2%`, beat `Star` on `6/6` chroms!)
  - `Chain_hs1_hub`: **`35.10 MiB`** (`-17.7%` vs `Star`)
  - **`Chain_hg002_hub`**: **`33.28 MiB`** (**`-22.0%` vs `Star`**, won **`6/6`** chroms — **`-33.0%` on `chr13`**, **`-32.6%` on `chr15`**, **`-32.0%` on `chr22`**, `chrX = 38.37×`!)
  - *Honest note on why `Chain_hg002_hub` edged `Chain_hs1_hub` on acrocentrics:* `HG002 v1.1` maternal carries `3.4–5.9 Mbp` `N`-gaps on the 5 acrocentric rDNA arrays whereas `hs1` carries the full sequence, so encoding `hg38 → hg002_mat` stores those `N` runs in bytes and only `hs1` pays for its unique rDNA once. Promoting a complete T2T hub beats incomplete `GRCh38` decisively regardless (`-17.7%` to `-22.0%`).

### Learning 5 — Where Small Neural Sequence Models Lose (and Honest Nulls)
- On repeat-unmasked centromeric `cen_hs1` (`Step 6b`), pure `0B` deterministic `FuzzyCopy-4096` (`0.276 bpb`) crushed `LongConv` (`1.950 bpb`) and `InductionTx` (`1.953 bpb`). Neural models belong on **diverged/non-copy residuals**, not exact/near-exact tandem repeats.
- Intrinsic sequence symmetry (`Step 2b–6b`, `p_holm = 0.214`) **and** within-human `hg38 ↔ hs1` comparative conservation (`Cycle 14`, `k = 3` powered replication loci: `exact_match_frac` `z = +0.51`, `p_holm = 1.0`) both gave **honest nulls** for `nonrep_regulatory` vs flanking non-repeat DNA at `500 bp` window resolution — purifying selection on regulatory enhancers requires **deeper cross-species divergence**, not two human haplotypes.

### Learning 6 — Apples-to-Apples `F3C2-RA` vs `AGC v3.2.5` (Same `-t 8` Threads, Per-Chrom Random Access & Metadata!)
To remove **every** Cycle 15 fairness caveat, Cycle 16 built `src/f3c2_archive.py` (`F3C2-RA`): independent per-chromosome compressed blocks (`zstd -19` / `xz -6`), stored contig names + `SHA-256` + byte-offset index (`1,677 B`), true byte-range seek extraction of any single chromosome verified in C11, and `8`-worker parallelism matching `agc create -t 8`:

| Comparison (exact same genomes & `-t 8`) | `AGC v3.2.5` | `F3C2-RA` (`zstd -19`) | `F3C2-RA` (`xz -6`) | Difference |
| :--- | ---: | ---: | ---: | :--- |
| **`hs1` vs `hg38` (`24` chr marginal)** | `38.77 MiB` (`0.1043 bpb`, `19.17×`) | **`28.94 MiB`** (`0.0779 bpb`, **`25.68×`**) | **`28.04 MiB`** (`0.0755 bpb`, **`26.50×`**) | **`-25.4%` / `-27.7%` smaller** |
| **`hg002_mat` vs `hs1` (`23` chr marginal)** | `30.76 MiB` (`0.0846 bpb`, `23.65×`) | **`21.80 MiB`** (`0.0599 bpb`, **`33.37×`**) | — | **`-29.1%` smaller** |
| **Full self-contained bundle (`hg38 + hs1`)** | `701.44 MiB` | **`642.63 MiB`** (`613.69` + `28.94`) | **`641.73 MiB`** | **`-58.8 to -59.7 MiB` (`-8.5%`)** |
| **Incremental add time (`hs1` / `hg002`)** | **`8.21 s` / `6.77 s`** | `61.42 s` / `57.58 s` | `61.37 s` | **`AGC` `~7.5–8.5×` faster incr.** |
| **Single-chrom extract (`chr22` / `chrY`)** | **`0.555 s` / `0.639 s`** | `1.03 s` / `1.19 s` *(incl. SHA-256)* | `1.10 s` / `1.21 s` | **`AGC` `~1.9×` faster** |
| **Full bundle encode wall time (`hg38+hs1`)** | **`66.29 s`** | `91.07 s` (`29.65` + `61.42`) | `~91 s` | **`AGC` `1.37×` faster** |

**Exact takeaway for the community:** **`F3C2-RA` wins decisively on storage size (`-25%` to `-29%` smaller per genome, `-8.5%` smaller full bundle) while keeping random access, contig names, and `SHA-256` verification.** **`AGC` wins decisively on speed when appending thousands of haplotypes (`6.8–8.2 s` incremental add vs `58–61 s`).** Combining `AGC`'s fast k-mer-splitter indexing with `F3C1-v2`'s `fwd+rc` + MDL-gated `171/256/340 bp` self-masters is the obvious next step.

### Learning 7 — Pure-C11 `F3C3-Turbo` (`t = 24`) Wins `5/6` Metrics & GPU Breaks the Single-Chrom Amdahl Wall
- Pure C11 + `dlopen("libzstd.so.1")` + dynamic `h_bits` (`<= 44.4%` load) + OpenMP (`src/f3c3_turbo.c`) beat `AGC v3.2.5 -t 24` on **size (`-25.4%` `hs1`, `-29.1%` `hg002_mat`), full bundle size (`675.21` vs `701.44 MiB`), full bundle encode speed (`31.17 s` vs `51.31 s`, `1.65×` faster!), and single-chrom extract (`chr22 0.062 s / 0.207 s SHA` vs `0.555 s`, `chrY 0.077 s / 0.256 s` vs `0.639 s`)**.
- Scaling `t=24 → 32` plateaued at `30.5 s` (`24.8 s` at `stride=8`) because `chr1`/`chr15` each run on 1 CPU core (Amdahl wall) — `AGC` stayed faster on incremental 1-genome add (`9.39 s` vs `24.8–30.6 s`).
- A real **RTX 3090 NVRTC CUDA kernel** (`src/gpu_chr22_bench.c`, `~293 MiB` VRAM, exact `PARITY_OK=1`) executed the `chr22` `16`-mer hash-build + dual-strand seed lookup stage in **`23.74 ms` end-to-end (`19.95 ms` kernel)** vs `11,673.3 ms` (`CPU 1T`, **`491.7×`**) and `4,700.3 ms` (`CPU 8T`, **`198.0×`**) — showing exactly where GPUs break the CPU per-chromosome wall *(stage-only benchmark; does not include DP chaining, self-master mining, `zstd`, or `SHA-256`)*.

### Learning 8 — Full-24 GB RTX 3090 `F3C4-GPU v3`: `20.5 Gbp/s`, `45.24×` Compression, & `6 / 6` Sweep!
Keeping all `24` `GRCh38` (or `23` `hs1`) chromosome `16`-mer hash tables resident in `19.33 / 24.37 GiB` RTX 3090 VRAM with `64 bp` coprime-probed tiles + bidirectional sticky-diagonal coalescing (`src/f3c4_gpu_v3.c`, exact `F3C2` random-access archive, `24/24` + `23/23` exact `SHA-256`) shattered **every** prior result:
- **GPU reference hash build (all `24` chr, `3.09 Gbp`):** **`266.2 ms`**.
- **GPU dual-strand tile align (all `24` chr, `3.12 Gbp`):** **`152.3 ms` (`20.5 Gbp/s`)**.
- **`hs1` vs `hg38` (`zstd -6`):** **`26.69 MiB`** (`0.0718 bpb`, **`27.85×`**, **`-31.2%` vs `AGC` `38.77 MiB`**) in **`7.12 s` warm / `8.17 s` cold** (`3.9×` faster than same-host `AGC -t 24` incr. `27.64 s`, `16.4×` faster than same-host `F3C3-Turbo` `116.54 s`).
- **`hs1` vs `hg38` (`zstd -19`):** **`25.17 MiB`** (`0.0677 bpb`, **`29.53×`**, **`-35.1%` vs `AGC`**) in **`9.99 s` warm / `11.09 s` cold**.
- **`hg002_mat` vs `hs1` (`23` chr, `zstd -19`):** **`16.08 MiB`** (`0.0442 bpb`, **`45.24×`**, **`-47.7%` vs `AGC` `30.76 MiB`**) in **`7.81 s` warm / `8.90 s` cold** (`98.81%` cov).
- *(Honest insight from `v1 → v2 → v3`: naive `64 bp` tiles bloated `45.57 → 63.39 MiB` from repeat-tile diagonal thrashing; adding bidirectional sticky-diagonal coalescing collapsed `63.39 → 25.17 MiB` in one pass with zero extra GPU time! Also note `AGC` degraded at high thread counts on this host: `27.64 s` @ `t=24` → `34.64 s` @ `t=64` → `47.61 s` @ `t=128`; on the dedicated 32-thread host `AGC -t 24` took `9.39 s` incr. / `hg002 6.77 s`.)*

### Learning 9 — Golden-Rule `Ti/Tv` Catch → `F3C4-GPU v5` (`-44.8%` to `-74.4%` vs `AGC`, `4` Genomes Smaller Than `AGC`'s `2`!)
Running a biological sanity check (`VCF v4.2` `Ti/Tv` ratio) on `F3C4-GPU v4`'s aligned SNPs exposed a glaring clue: pooled `Ti/Tv` was **`1.1715`** (`hs1`) and **`1.0604`** (`hg002_mat`) instead of human truth `~2.0–2.1` — even though **`CpG Ti/Tv = 2.79–3.12`**. Stratifying by distance from `COPY` op boundaries caught the exact root cause:
- **`0–7 bp` from op edge:** `362,807` diffs, **`Ti/Tv = 0.6760`** (frame-shifted `1–5 bp` indel overhangs eaten by `64 bp` tiles with `TILE_MAX_DIFFS = 11`!).
- **`1–2 bp` clustered:** `542,605` diffs, **`Ti/Tv = 0.7306`**.
- **`ULTRA_CLEAN` (`len >= 1024, dr < 0.5%, edge >= 64, nn > 32`):** `369,725` diffs, **`Ti/Tv = 2.1082`** (`hg002_mat = 2.0524`).

Adding a **lossless MDL edge-trim + exact-base bidirectional indel snap** (`src/f3c4_gpu_v5.c`, `0` extra GPU time, **`70 / 70` exact `SHA-256` verified across all 3 archives!**):
- **Deleted `994,119` fake frame-shift SNPs** across the sampled chroms (`hs1`: `1,661,706 → 1,137,692`, `Ti/Tv 1.17 → 1.53`, `chrX 1.72`, `CpG Ti/Tv = 3.52`; `hg002_mat`: `1,573,272 → 1,103,167`, `Ti/Tv 1.06 → 1.31`).
- **`hs1` vs `hg38` (`24` chr, `zstd -19`):** **`21.39 MiB`** (`0.0575 bpb`, **`34.75×`**, **`-44.8%` vs `AGC` `38.77 MiB`!**) in **`8.67 s` warm / `9.39 s` cold** (`zstd -6`: `22.91 MiB` in **`7.08 s` warm / `7.88 s` cold**; `chr1 = 1.50 MiB / 0.0506 bpb`, `chrY = 0.61 MiB / 0.0823 bpb`).
- **`hg002_mat` vs `hs1` (`23` chr, `zstd -19`):** **`12.96 MiB`** (`0.0356 bpb`, **`56.14×`**, **`-57.9%` vs `AGC` `30.76 MiB`!**) in **`6.42 s` warm / `7.18 s` cold** (`chr1 = 0.97 MiB / 0.0333 bpb`).
- **`hg002_pat` vs `hs1` (`23Y`, gapless `chrY`, `zstd -19`):** **`12.90 MiB`** (`0.0366 bpb`, **`54.48×`**, **`-74.4%` / `3.91×` smaller than same-host `AGC` `50.44 MiB`!**) in **`7.04 s` warm / `7.78 s` cold** (`2.53×` faster than `AGC` `17.81 s`). *Honest disclosure: `T2T-CHM13v2.0` and `T2T-HG002v1.1` share the same HG002 Y chromosome assembly, explaining the `~3 KB` (`0.0004 bpb`) `chrY` delta; excluding `chrY`, `22` independent autosomes compress to `12.90 MiB` (`0.0374 bpb`, `53.4×`).*
- **Unified `F3M1` 4-genome random-access archive (`src/f3m1_archive.py`):** **`698.47 MiB`** (`hg38.2bit.zst19` `651.22` + `hs1` `21.39` + `hg002_mat` `12.96` + `hg002_pat` `12.90`) — **4 whole human genomes in less space than `AGC`'s 2 (`701.44 MiB`)!** Self-contained `0/1/2`-hop `SHA-256`-verified extraction passed `4/4` (`~5.1–6.3 s` in Python due to whole-root `.2bit.zst` decode; per-chrom compressed root is the straightforward next speed fix).
- **Single-chrom `150 bp` noisy read-mapping benchmark (`src/cycle20_read_map_gpu.c`, RTX 3090, `GRCh38 chr22`, `100K` real + `10K` random decoys):** **`54.3–58.3M reads/s` kernel (`44.0–46.4M reads/s` e2e)**, **`97.8%` recall (`92.5%` exact pos)** at `1.0%` error, **`0 / 10,000` decoy false positives (`100.00%` precision)**. *(Honest scope: single-chrom ungapped benchmark, not a full-genome CIGAR aligner; `stride = 2` dropped to `54.5%` recall because all 9 seed offsets were even — confirming `stride = 1` or mixed-parity seeds is required.)*

### Learning 10 — Exact Neural-Coder Ceiling (`< 0.1%` on SNPs vs `0.125 bpb` on `chrY` Repeats) & Full `33.7 Mbp` Human–Chimp `CGM2-XOR`
- **Cycle 21 (leave-half-out `1 Mbp` spatial CV, `src/cycle21_context_bench.py`):** A full `192`-context trinucleotide + `CpG` substitution model saves only **`0.064 bits/diff` (`3.6 KB` total on `chr1`!)** over Order-0 `H0` (`zstd -19` achieves `1.468 bits/diff` vs `1.400` 3-mer). **Whole-genome SNP neural ceiling `< ~30 KB` out of `21.9 MB` (`~0.1%`).** In stark contrast, residual **literals** still compress to **`0.125 bpb` on `chrY`**, **`0.455 bpb` on `chr9`**, and **`0.917 bpb` on `chr22`** under `zstd -19` — proving repeat/HOR modeling (not SNP transition prediction) is where megabytes live.
- **Cycle 22 (full `33.70 Mbp` `GRCh38 chr22 ↔ panTro6 chr22`, `stride = 1` RTX 3090, `13.2 ms` build + `1.6 ms` align):** **`97.66%` coverage** (`254,963 / 261,082` valid `128 bp` tiles; `219,040 fwd + 35,923 rc`). Replicated the exact **`CGM2-XOR`** crossover at nuclear scale: `SUB` wins `0–10%`, dead-even at `10–20%` (`1.208` vs `1.221 bpb`), **`XOR` crushes both at `20–35%` (`1.438` vs `2.215 bpb` `SUB` / `2.00` raw!)**. `CpG Ti/Tv = 3.28` across `82,561` sites. Sequence-defined GC/CpG-rich promoter-proxy windows (`n = 24,260`) showed **`+0.00380` higher match (`0.95682` vs `0.95302`, `z = +3.449`, `p = 0.00050`, `2,000` circular shifts)** — resolving Cycle 14's within-human power limit *(caveat: sequence-defined proxy, not ChIP-seq enhancer labels; GC-biased gene conversion can also elevate divergence/conservation patterns)*.
