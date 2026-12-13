#pragma once

#include "panel_io.hpp"
#include <cstdint>
#include <vector>

namespace imp {

// Overlapping window partitioning over typed markers [0, n_typed)
struct MarkerWindow {
    int win_id = 0;
    int core_start = 0; // inclusive core typed marker index
    int core_end = 0;   // exclusive core typed marker index
    int ext_start = 0;  // inclusive extended (flanked) typed marker index
    int ext_end = 0;    // exclusive extended (flanked) typed marker index
};

std::vector<MarkerWindow> build_marker_windows(int n_typed, int core_size = 1024, int pad = 128);

// Bidirectional Durbin (2014) PBWT FM-index over the reference panel at typed sites.
// Stores prefix array a[t][H] and compact bitvector rank tables so any target haplotype
// can be queried in O(T) time for exact longest-matching prefix & suffix neighbors.
struct BidirectionalPBWT {
    int n_typed = 0;
    int n_haps = 0;
    int words_per_site = 0;

    // Forward PBWT (t = 0 .. n_typed-1): a_fwd[t] is prefix ordering BEFORE site t
    std::vector<uint16_t> a_fwd;        // [n_typed * n_haps]
    std::vector<uint32_t> bwt_fwd_bits; // [n_typed * words_per_site] sorted allele at t
    std::vector<uint16_t> occ1_fwd;     // [n_typed * (words_per_site + 1)] prefix popcount of 1s
    std::vector<int> c0_fwd;            // [n_typed] total zeros at site t

    // Reverse PBWT (step s = 0 .. n_typed-1 corresponds to site t = n_typed - 1 - s)
    std::vector<uint16_t> a_rev;        // [n_typed * n_haps]
    std::vector<uint32_t> bwt_rev_bits; // [n_typed * words_per_site]
    std::vector<uint16_t> occ1_rev;     // [n_typed * (words_per_site + 1)]
    std::vector<int> c0_rev;            // [n_typed]

    void build(const RefPanel& ref, const std::vector<int>& typed_to_ref);
};

// Select top-K reference haplotype indices per (target_hap, window) using bidirectional PBWT.
// Output layout: sel[((h * n_win) + w) * K + k] in [0, ref.n_haps)
std::vector<uint16_t> select_pbwt_haploid(const RefPanel& ref,
                                          const TargetCohort& tgt,
                                          const std::vector<MarkerWindow>& windows,
                                          const BidirectionalPBWT& pbwt,
                                          int K,
                                          int n_threads = 0);

// Select top-K complementary reference haplotype indices per (diploid_sample, window)
// without assuming phase (works identically for unphased 0/1/2 arrays AND 1x lcWGS GLs!).
// Uses 2-stage sub-windowed single-hap + complementary diploid pair scoring so both parental
// haplotypes (including admixed lineages) are represented in the K templates.
// Output layout: sel[((s * n_win) + w) * K + k] in [0, ref.n_haps)
std::vector<uint16_t> select_diploid_templates(const RefPanel& ref,
                                               const TargetCohort& tgt,
                                               const std::vector<MarkerWindow>& windows,
                                               int K,
                                               int n_threads = 0);

// Select top-K templates for diploid refinement from provisional phased haplotypes
// (picks K/2 bidirectional PBWT matches for hap0 + K/2 distinct matches for hap1 per window).
std::vector<uint16_t> select_pbwt_diploid_from_phased(const RefPanel& ref,
                                                      const std::vector<uint8_t>& phased_typed,
                                                      int n_samples,
                                                      int n_typed,
                                                      const std::vector<MarkerWindow>& windows,
                                                      const BidirectionalPBWT& pbwt,
                                                      int K,
                                                      int n_threads = 0);

} // namespace imp
