# Community Outreach Drafts (Ready to Edit & Post)

Keep tone concise, humble, reproducible, and generous with credit to existing tools (`AGC`, `MBGC`, `NAF`, `Minimap2`).

---

## 1. GitHub Discussion on `refresh-bio/agc` (Highest Signal)
**Title:** Reproducible benchmark notes: indel-snapped `64 bp` tiles + `fwd+rc` delta coding vs `AGC v3.2.5` on `GRCh38`/`CHM13`/`HG002`

> Hi team — huge thanks for `AGC`, it has been our reference standard throughout these experiments.
>
> We built a small zero-dependency C11 + optional CUDA prototype (`clover-dna`, MIT: `https://github.com/santhoshsathish94/clover-dna`) to test how much extra compression sits in (a) reverse-complement + self-master repeat decomposition, and (b) trimming `64 bp` tile-edge frame-shift overhangs right at indel boundaries.
>
> On identical canonical `.2bit`-derived sequences (`SHA-256` verified on `70/70` chromosomes):
> - **`hs1` vs `GRCh38`:** `21.39 MiB` (`zstd -19`, `8.67 s` warm on RTX 3090) vs `AGC v3.2.5` `38.77 MiB` (`−44.8%`)
> - **`HG002_mat` vs `hs1`:** `12.96 MiB` (`6.42 s`) vs `AGC` `30.76 MiB` (`−57.9%`)
> - **`HG002_pat` vs `hs1` (`23Y`, noting `hs1` and `HG002` share the same Y assembly):** `12.90 MiB` (`7.04 s`) vs same-host `AGC` `50.44 MiB` (`17.81 s`, `−74.4%`)
> - **`AGC` remains our preferred design for fast multi-sample CPU indexing/appending** (our pure-C11 CPU mode is `28.94 MiB` vs `38.77 MiB`, slower on incremental 1-genome add).
>
> One practical insight that may be useful in `AGC`: checking `Ti/Tv` caught `994K` fake edge-overhang SNPs (`0–7 bp` edges had `Ti/Tv = 0.676` vs `2.108` interior); snapping to the exact indel boundary cut archive size another `15–19%` with zero extra GPU time. Also, leave-half-out 3-mer/`CpG` CV showed `< 30 KB` remaining headroom in human SNP transitions, whereas `chrY`/`chr9` residual literals still compress to `0.125–0.455 bpb`. Happy to share reproducible scripts or discuss!

---

## 2. `r/bioinformatics` / BioStars
**Title:** We ran a single `24 GB` consumer GPU (`C11 + NVRTC`) vs `AGC v3.2.5` on `GRCh38`/`CHM13`/`HG002` — and checking `Ti/Tv` cut file size another `19%`

> Sharing a small, reproducible, MIT-licensed benchmark (`https://github.com/santhoshsathish94/clover-dna`) comparing lossless strand-aware delta compression against `AGC v3.2.5`:
> - **4 whole human genomes in `698.47 MiB`** (`hg38 + hs1 + hg002_mat + hg002_pat`) — slightly smaller than `AGC`'s 2-genome bundle (`701.44 MiB`), all `70/70` chromosomes `SHA-256` verified.
> - **The fun bug we caught:** our `v4` compressor looked great by size (`25.2 MiB`), until a `VCF` `Ti/Tv` sanity check printed **`1.17`** instead of **`~2.0`**. Turns out `64 bp` tiles ate `1–5 bp` indel edges as frame-shifted mismatches (`0.676 Ti/Tv`). Snapping cleanly to exact indel bases removed **`994,119`** fake SNPs, pushed `Ti/Tv` up to **`1.53`** (`chrX = 1.72`, clean interior **`2.11`**), and dropped sizes to **`21.39 MiB` (`hs1`) / `12.96 MiB` (`HG002_mat`) / `12.90 MiB` (`HG002_pat`)** in `6.4–8.7 s` on an RTX 3090.
> - **Honest caveat:** `T2T-CHM13v2.0` and `T2T-HG002v1.1` share the same HG002 `chrY` assembly (~`3 KB` Y delta), and our `54–58M reads/s` `150 bp` read-mapping test is single-chromosome (`chr22`) ungapped only.
> - **Negative result worth sharing:** a full 192-context trinucleotide/`CpG` model only saves **`< 30 KB` genome-wide** over `zstd -19` on SNPs — don't bother throwing big neural nets at SNP transitions; `chrY` (`0.125 bpb`) and `chr9` (`0.455 bpb`) repeats are where the megabytes live.

---

## 3. Hacker News (`Show HN`)
**Title:** `Show HN: clover-dna – 4 whole human genomes in 698 MiB (pure C11 + runtime CUDA, ~8s/genome)`

> We built a zero-dependency C11 + `dlopen("libcuda/libnvrtc/libzstd")` genome compressor and reproducible benchmark suite (`https://github.com/santhoshsathish94/clover-dna`) comparing against `AGC v3.2.5`:
> - `GRCh38 + CHM13v2.0 + HG002_mat + HG002_pat` -> **`698.47 MiB`** (`70/70` `SHA-256` exact)
> - `6.4–8.7 s` per `3.1 Gbp` human genome on one `24 GB` RTX 3090 (`20.5 Gbp/s` align kernel)
> - `54–58M reads/s` on single-chrom `chr22` `150 bp` noisy read mapping (`0/10K` decoy FPs)
> - Checking biological `Ti/Tv` caught nearly `1M` fake indel-edge mismatches and unlocked an extra `15–19%` compression for free.
>
> All negative results, fairness caveats (shared `HG002 chrY`, single-chrom read-map scope, `< 30 KB` neural SNP ceiling), and `SHA-256`-verified JSON outputs are in the repo. MIT licensed.

---

## 4. X / Bluesky Thread Starter
> Can one `24 GB` consumer GPU compress **4 whole human genomes into `698 MiB`** (less than `AGC v3.2.5` uses for 2)?
>
> Yes — **`21.39 MiB`** (`hs1`), **`12.96 MiB`** (`HG002_mat`), **`12.90 MiB`** (`HG002_pat`), `6.4–8.7 s` each, `70/70` `SHA-256` lossless.
>
> Best lesson: checking `Ti/Tv` (`1.17` -> `1.53`, clean interior `2.11`) caught `994K` fake indel-edge SNPs and cut sizes another `15–19%` for free. And a 192-context neural SNP coder has `< 30 KB` headroom genome-wide — repeats (`chrY 0.125 bpb`) are where the megabytes live.
>
> Open-source MIT + full repro: `https://github.com/santhoshsathish94/clover-dna` #bioinformatics #pangenomics #T2T
