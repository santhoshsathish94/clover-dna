# Growth Log — Attempted / Worked / Did Not Work

Condensed public summary of the key empirical cycles that produced `clover-dna`. Full JSON evidence and `SHA-256` manifests live in `results/`.

## 1. Strand-Delta + Self-Masters + `AGC v3.2.5` Benchmarks
- **Attempted:** Build a pure-C11 lossless `fwd+rc` strand-delta compressor with `K_self = 32` multi-length (`171/256/340 bp`) MDL-gated self-masters and compare apples-to-apples against `AGC v3.2.5`.
- **Worked:** `clvdna_cpu.c` beat `AGC v3.2.5` at `-t 24` on `hs1` (`28.94` vs `38.77 MiB`, `−25.4%`), `hg002_mat` (`21.80` vs `30.76 MiB`, `−29.1%`), full bundle speed (`31.17` vs `51.31 s`), and single-chrom extract (`chr22` `0.062 s` no-SHA / `0.207 s` SHA vs `0.555 s`).
- **Did not work:** Single-core per-chromosome work hit an Amdahl wall past `t = 24`; `AGC` remained faster on CPU incremental 1-genome addition (`9.39 s` vs `24.8–30.6 s`).

## 2. Full `24 GB` GPU (`clvdna_gpu.c`) & Golden-Rule `Ti/Tv` Catch
- **Attempted:** Keep all 24 `GRCh38` (or 23 `hs1`) chromosome `16`-mer hash tables resident in `24 GB` VRAM, then verify biological alignment quality via `VCF v4.2` `Ti/Tv` ratio.
- **Worked:** Sticky-diagonal `64 bp` tiles collapsed `63.39 → 25.17 MiB`; inspecting `Ti/Tv` (`1.17`, `0–7 bp` edges `0.676`, `ULTRA_CLEAN` interior `2.108`) revealed frame-shifted indel overhangs. Lossless MDL edge-trim + exact-base bidirectional indel snap removed `994,119` fake SNPs (`Ti/Tv 1.17 → 1.53`, `chrX = 1.72`, `CpG = 3.52`), passed **`70/70` exact `SHA-256`**, and reached **`21.39 MiB` (`hs1`, `−44.8%`)**, **`12.96 MiB` (`hg002_mat`, `−57.9%`)**, and **`12.90 MiB` (`hg002_pat`, `−74.4%` vs `AGC 50.44 MiB`)** in **`6.4–8.7 s` warm**.
- **Did not work:** Naive `64 bp` tiles without sticky diagonals thrashed on repeats (`63.39 MiB`). `hs1` and `HG002` share the same `chrY` assembly (~`3 KB` Y delta, explicitly disclosed). `clvdna_bundle.py` whole-root `zstd` decode takes `5.1–6.3 s` (per-chrom root framing next).

## 3. Residual Neural Ceiling & Cross-Species `panTro6 chr22`
- **Attempted:** Measure leave-half-out `1 Mbp` spatial CV for a 192-context trinucleotide + `CpG` model vs `zstd -19`, and test `Z₂²` `XOR` switching on full `33.70 Mbp` `GRCh38 chr22 ↔ panTro6 chr22`.
- **Worked:** Proved SNP transition modeling has only `0.064 bits/diff` (`3.6 KB` on `chr1`, `< 30 KB` genome-wide) headroom while `chrY` literals compress to `0.125 bpb`. On `panTro6 chr22` (`13.2 ms` build + `1.6 ms` align, `97.66%` cov), `XOR` beat `SUB` at `20–35%` divergence (`1.438` vs `2.215 bpb` / `2.00` raw), and GC/CpG promoter-proxy conservation reached `z = +3.449, p = 0.00050` (`2,000` shifts).
- **Did not work:** `readmap_gpu` `stride = 2` dropped to `54.5%` recall because all 9 seed offsets were even. Coarse `stride = 32` Python pass missed `95.75%` of `panTro6 chr22` (resolved by `stride = 1` GPU kernel). Proxy conservation is sequence-defined, not ChIP-seq enhancer labels.
