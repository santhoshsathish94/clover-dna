# Public Roadmap (`clover-dna`)

- [x] Pure-C11 CPU compressor + random-access extractor (`src/clvdna_cpu.c`, OpenMP + `dlopen("libzstd.so.1")`)
- [x] `24 GB` GPU compressor with MDL edge-trim + exact-base indel snap (`src/clvdna_gpu.c`, `70/70` `SHA-256` verified)
- [x] Unified multi-genome archive with self-contained `0/1/2`-hop extraction (`src/clvdna_bundle.py`)
- [x] `VCF v4.2` / `Ti/Tv` / `CpG` audit & leave-half-out 3-mer entropy ceiling (`src/clvdna_vcf_audit.py`, `src/clvdna_context_cv.py`)
- [x] Single-chrom `150 bp` noisy read-map GPU bench (`src/clvdna_readmap_gpu.c`, `54–58M reads/s`)
- [x] Full `33.7 Mbp` `GRCh38 chr22 ↔ panTro6 chr22` GPU cross-species `XOR` crossover (`src/clvdna_cross_gpu.c`)
- [x] Offline interactive benchmark explorer (`docs/index.html`)
- [ ] **Per-chromosome compressed root framing** in `clvdna_bundle.py` (cuts 2-hop extract from `~5–6 s` Python whole-root decode to `< 0.4 s`!)
- [ ] **Optional `K_self = 32` `fwd+rc` HOR self-masters** inside `clvdna_gpu.c` (targets `chrY 0.125 bpb` & `chr9 0.455 bpb` dark repeats)
- [ ] **Integrate adaptive `SUB`/`XOR` switching** directly into `clvdna_gpu.c` for cross-species archives
- [ ] **Gapped / multi-chrom read mapping** + mixed-parity seeding (fixes `stride = 2` parity drop)
- [ ] **GitHub Release `v1.0`**, Zenodo DOI, and community outreach (`OUTREACH.md`)
