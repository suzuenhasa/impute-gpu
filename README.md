> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# impute-gpu

**Zero-dependency CUDA C++17 haplotype phasing and genotype imputation engine** implementing Durbin's bidirectional PBWT, FP32 haploid Li–Stephens Forward–Backward (`Minimac4`/`Beagle5` mode), and exact $O(K^2)$ symmetric diploid Li–Stephens Forward–Backward (`GLIMPSE2` mode for unphased arrays and 1× low-coverage WGS / ancient DNA).

Built with raw CUDA (`nvcc` + `zlib` + `pthread` only — zero PyTorch, zero Python runtime dependencies).

![impute-gpu 1000 Genomes Phase 3 chr22 Benchmark](results/impute_gpu_1kg_chr22_benchmark.png)

---

## Architecture & Key Algorithms

1. **Bit-Packed Reference Panel (`.igref`):** Stores phased reference panels at 1 bit per allele (`[M_ref × ceil(H/32)]` `uint32_t` words) for sub-second I/O and shared-memory streaming.
2. **Bidirectional Durbin (2014) PBWT FM-Index (`src/pbwt.cpp`):** Builds forward and reverse prefix arrays with compact bitvector rank tables to select exact longest-matching left/right reference haplotypes per window in $O(T)$ per target haplotype.
3. **GPU Haploid Li–Stephens Engine (`Minimac4`/`Beagle5` mode):**
   - 1 CUDA block (`256` threads) per target haplotype in overlapping genetic windows.
   - Supports both PBWT top-$K$ (`K = 256/512`) and exact full-panel (`K = H = 4,608`) in dynamic shared memory.
   - Shared-memory bit-packed dosage projection loads each site's reference bitvector once per block (`576 B` for 1000G) and projects across all batch haplotypes via warp-shuffle reductions.
4. **GPU Exact $O(K^2)$ Symmetric Diploid Engine (Unphased Array & 1× lcWGS `GLIMPSE2` mode):**
   - Exact $64 \times 64 = 4,096$ diploid state-pair Li–Stephens Forward–Backward HMM in `16 KB` shared memory per block using the $O(K^2)$ rank-1 symmetric transition update $s^2 A_{a,b} + s u (R_a + R_b) + u^2$.
   - Packed `BF16` forward-pass checkpoint buffer (`uint32_t` pairs) halves VRAM and global memory bandwidth while preserving full FP32 exponent range ($10^{-38}$–$10^{38}$, zero underflow).
   - 2-pass PBWT-guided diploid refinement and Rao–Blackwellized conditional-posterior phasing with overlap window stitching for unphased arrays.

---

## Real 1000 Genomes Phase 3 chr22 Validation

Evaluated on real phased **1000 Genomes Phase 3 chr22** (`2,504` individuals split deterministically into `2,304` reference genomes = `4,608` phased haplotypes and `200` held-out multi-ancestry targets: `40` each of `EUR`, `AFR`, `EAS`, `SAS`, `AMR`; `218,191` biallelic SNPs with $\text{MAF} \ge 0.5\%$). For array benchmarks, targets are restricted to `7,623` real array SNP positions (`96.5%` of variants masked; accuracy evaluated strictly on the `210,568` unseen masked sites). Hardware: **NVIDIA RTX 2070 (8 GB, `sm_75`)** vs. pure-CPU C++17 oracle (`-O3 -march=native`, 8-core host).

### Accuracy & Speedup Summary

| Mode | Evaluated Sites | Overall Agg $R^2$ | Mean Site $R^2$ | Rare 0.5–1% $R^2$ | Concordance | GPU Core Time | vs. 1T CPU | vs. 8T CPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phased Array (PBWT $K=512$)** | 210,568 | **0.9174** | 0.7739 | 0.8165 | 96.63% | **0.49 s** (`88.9M geno/s`) | **237.6×** (`116.7 s`) | **43.9×** (`21.5 s`) |
| **Phased Array (Full $K=4608$)** | 210,568 | **0.9151** | 0.7686 | 0.8121 | 96.56% | **4.25 s** | **254.7×** (`1082.2 s`) | **45.8×** (`194.4 s`) |
| **Unphased Array (2-Pass $64\times64$)** | 210,568 | **0.8880** | 0.6930 | 0.7320 | 95.65% | **1.08 s** (`SER = 6.61%`) | **77.7×** (`84.2 s`) | **16.2×** (`17.5 s`) |
| **Raw 1× lcWGS (No Imputation)** | 217,680 | 0.7198 | 0.3489 | 0.6247 | 87.63% | — | — | — |
| **1× lcWGS (`GLIMPSE2` $64\times64$ GL)** | 217,680 | **0.9743** | **0.9041** | **0.8902** | **98.88%** | **20.37 s** (`102 ms/sample`) | **55.7×** (`1134.5 s`) | **11.1×** (`226.6 s`) |

### Multi-Ancestry Generalization (Aggregate $R^2$, 40 Held-Out Samples Each)

| Mode | EUR | AMR | EAS | SAS | AFR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1× lcWGS GPU ($64\times64$ GL)** | 0.9762 | 0.9763 | 0.9759 | 0.9726 | 0.9708 |
| **Phased Array GPU (PBWT $K=512$)** | 0.9241 | 0.9266 | 0.9196 | 0.9119 | 0.9057 |
| **Unphased Array GPU (2-Pass $64\times64$)** | 0.8969 | 0.9004 | 0.8998 | 0.8836 | 0.8615 |
| **Raw 1× lcWGS (No Imputation)** | 0.7233 | 0.7245 | 0.7496 | 0.7326 | 0.6752 |

### Numerical Oracle Verification (`./impute-gpu selftest`)
- **Haploid PBWT ($K=512$, FP32):** `max|diff| = 2.015e-05`, `MAE = 1.954e-07` vs. pure-CPU oracle.
- **Diploid Exact ($64\times64$, BF16 forward buffer):** `max|diff| = 1.602e-03`, `MAE = 9.666e-06` vs. pure-CPU FP32 oracle.

---

## Build & Reproducible Usage

```bash
# 1. Build (auto-detects GPU SM via nvidia-smi; override with SM=89, SM=120, etc.)
make -j4

# 2. Download public 1000 Genomes Phase 3 chr22 VCF & panel file
mkdir -p data
curl -L -o data/chr22_1kg_phase3.vcf.gz \
  "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
curl -sL -o data/integrated_call_samples_v3.panel \
  "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel"

# 3. Prepare binary benchmark panels (.igref / .igtgt)
./impute-gpu prepare-bench \
  --vcf data/chr22_1kg_phase3.vcf.gz \
  --panel data/integrated_call_samples_v3.panel \
  --gmap data/chr22_b37.gmap \
  --array-snp <array_sites.snp> \
  --out-dir data

# 4. Run exact GPU vs. CPU oracle selftest
./impute-gpu selftest --data-dir data

# 5. Run full 5-mode benchmark suite
./impute-gpu bench-all --data-dir data --out-dir results

# 6. Individual imputation runs (with optional imputed VCF.gz output)
./impute-gpu impute-phased --ref data/chr22_ref.igref --target data/chr22_array_phased.igtgt \
  --K 512 --truth data/chr22_truth.igtgt --out-vcf results/imputed_phased.vcf.gz

./impute-gpu impute-diploid --ref data/chr22_ref.igref --target data/chr22_lcwgs_1x.igtgt \
  --truth data/chr22_truth.igtgt --out-vcf results/imputed_lcwgs_1x.vcf.gz
```

---

## Known Limitations & Scope

- **CPU-side template selection & PBWT indexing:** In `bench-all`, GPU core timings report the CUDA Forward–Backward HMM + dosage projection kernels (`0.49 s` phased PBWT, `1.08 s` unphased diploid, `20.37 s` 1× lcWGS). Host-side PBWT build/selection (`~0.46 s` for phased arrays) and diploid complementary template scoring (`~10.1 s` for 200 × 218K-site lcWGS genomes) currently run on multi-threaded CPU and are included in `gpu_total_ms` (`1.52 s`, `2.86 s`, `31.07 s`).
- **Unphased array switch error rate (`SER = 6.61%`):** The 2-pass `64×64` diploid HMM phases unphased target arrays without cohort-level inter-target Gibbs MCMC (`SHAPEIT5`/`Beagle5` achieve ~1–2% SER by iterating haplotype updates across thousands of target individuals simultaneously). For biobank pipelines where arrays are pre-phased, `impute-phased` achieves the full `R² = 0.9174` ceiling at `88.9M genotypes/s`.
- **Single-chromosome & biallelic SNP scope:** Current validation covers biallelic SNPs on GRCh37 chr22 (`MAF ≥ 0.5%`, `H ≤ 65,535` reference haplotypes per `uint16_t` index). Multiallelic/indel sites and `H > 65,535` biobank panels (`TOPMed`/`UKB`, requiring `uint32_t` template indices and streaming chromosome chunks) are straightforward extensions.

---

## License

MIT License — see [LICENSE](LICENSE).
