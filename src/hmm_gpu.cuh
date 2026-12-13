#pragma once

#include "panel_io.hpp"
#include "pbwt.hpp"
#include <cstdint>
#include <vector>

namespace imp {

struct ImputeParams {
    double Ne = 20000.0;        // Effective population size (standard Li-Stephens / Minimac4 / Beagle5)
    double err = 0.001;         // Allele genotyping / mutation error rate
    int K = 512;                // Number of conditioning templates (haploid: 256/512/H; diploid: 64)
    int win_core = 1024;        // Core typed markers per window
    int win_pad = 128;          // Flanking overlap markers per side
    int batch_size = 32;        // Samples (diploid) or haplotypes (haploid) per GPU batch
    int refine_iters = 1;       // Diploid PBWT refinement iterations (2 = Pass1 diploid -> PBWT -> Pass2 diploid)
    bool do_phase = true;       // Output phased haplotypes in diploid mode
};

struct ImputeResult {
    int n_samples = 0;
    int n_sites = 0;
    // Diploid ALT dosages [n_samples * n_sites] in [0, 2]
    std::vector<float> dosages;
    // Per-site Minimac-style estimated imputation R^2 (INFO) [n_sites]
    std::vector<float> info_r2;
    // Optional phased haplotypes at typed sites [2 * n_samples * n_typed] (populated in diploid mode)
    std::vector<uint8_t> phased_typed;
    // Timing breakdown in milliseconds
    double ms_select = 0.0;
    double ms_hmm = 0.0;
    double ms_project = 0.0;
    double ms_total = 0.0;
};

// GPU Haploid Phased Array Imputation (Minimac4 / Beagle5 mode)
// Supports both PBWT top-K (K=256/512) and exact full-panel (K=ref.n_haps)!
ImputeResult run_haploid_gpu(const RefPanel& ref,
                             const TargetCohort& tgt,
                             const ImputeParams& params);

// GPU Exact O(K^2) Symmetric Diploid Imputation & Phasing (Unphased Array & 1x lcWGS GLIMPSE2 mode)
// Uses K=64 exact diploid Li-Stephens Forward-Backward HMM in 16 KB shared memory!
ImputeResult run_diploid_gpu(const RefPanel& ref,
                             const TargetCohort& tgt,
                             const ImputeParams& params);

// Pure-CPU Reference Oracles (single-threaded / multi-threaded) for exact numerical verification
// and honest GPU vs. CPU wall-clock speedup benchmarking!
ImputeResult run_haploid_cpu_oracle(const RefPanel& ref,
                                    const TargetCohort& tgt,
                                    const std::vector<MarkerWindow>& windows,
                                    const std::vector<uint16_t>& sel,
                                    const ImputeParams& params,
                                    int max_samples = -1,
                                    int n_threads = 1);

ImputeResult run_diploid_cpu_oracle(const RefPanel& ref,
                                    const TargetCohort& tgt,
                                    const std::vector<MarkerWindow>& windows,
                                    const std::vector<uint16_t>& sel,
                                    const ImputeParams& params,
                                    int max_samples = -1,
                                    int n_threads = 1);

// Compute Minimac4-style estimated R^2 (INFO) per site from dosages
std::vector<float> compute_info_r2(const std::vector<float>& dosages, int n_samples, int n_sites);

} // namespace imp
