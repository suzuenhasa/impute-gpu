#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace imp {

struct VariantInfo {
    int chrom = 22;
    int64_t pos = 0;
    std::string id;
    char ref = 'N';
    char alt = 'N';
    double gpos_cm = 0.0; // genetic position in centiMorgans
    float af = 0.0f;      // ALT allele frequency in reference panel
};

// Ultra-compact 1-bit-per-allele phased reference panel:
//   bits[m * words_per_site + (h >> 5)] bit (h & 31) = ALT allele (0 or 1) for ref haplotype h at site m!
struct RefPanel {
    int n_haps = 0;         // H = 2 * n_ref_samples
    int n_sites = 0;        // M_ref
    int words_per_site = 0; // (H + 31) / 32
    std::vector<std::string> sample_ids;
    std::vector<VariantInfo> sites;
    std::vector<uint32_t> bits; // [M_ref * words_per_site]

    inline uint8_t get_allele(int m, int h) const {
        return static_cast<uint8_t>((bits[static_cast<size_t>(m) * words_per_site + (h >> 5)] >> (h & 31)) & 1u);
    }
    inline void set_allele(int m, int h, uint8_t a) {
        if (a) bits[static_cast<size_t>(m) * words_per_site + (h >> 5)] |= (1u << (h & 31));
    }
};

// Target cohort aligned to a subset (or all) of RefPanel sites
struct TargetCohort {
    int n_samples = 0;
    int n_typed = 0;                // number of sites present in target
    bool is_phased = false;
    bool has_gl = false;            // true for low-coverage WGS / ancient DNA with GL/PL likelihoods
    std::vector<std::string> sample_ids;
    std::vector<std::string> superpops; // optional (EUR/AFR/EAS/SAS/AMR for eval)
    std::vector<int> typed_to_ref;  // [n_typed] index into RefPanel::sites (strictly increasing!)

    // If is_phased: hap_alleles[h * n_typed + t] in {0, 1, 255=missing}, h = 0 .. 2*n_samples-1
    std::vector<uint8_t> hap_alleles;
    // If unphased array: geno[s * n_typed + t] in {0, 1, 2, 255=missing}
    std::vector<uint8_t> geno;
    // If has_gl: gl[ (s * n_typed + t) * 3 + {0,1,2} ] normalized linear genotype likelihoods (max = 1.0)
    std::vector<float> gl;
};

// Genetic map: sorted (pos_bp, gpos_cm) pairs for piecewise-linear interpolation
struct GeneticMap {
    std::vector<int64_t> pos;
    std::vector<double> cm;
    void load(const std::string& path);
    double interp_cm(int64_t bp) const;
};

// Save / load compact binary reference panel (.igref) in < 0.1 s!
void save_ref_panel_bin(const RefPanel& ref, const std::string& path);
RefPanel load_ref_panel_bin(const std::string& path);

// Save / load binary target cohort (.igtgt)
void save_target_bin(const TargetCohort& tgt, const std::string& path);
TargetCohort load_target_bin(const std::string& path);

// Build real 1000 Genomes multi-ancestry benchmark directly from chr22_1kg_phase3.vcf.gz:
//   - Holds out `n_test` individuals balanced across EUR/AFR/EAS/SAS/AMR (default 200 = 40 each)
//   - Keeps remaining ~2,304 individuals (4,608 phased haplotypes) as the reference panel (.igref)
//   - Creates:
//       1) Phased Array target (only real array SNP positions, ~95% masked!)
//       2) Unphased Diploid Array target (same typed sites, unphased 0/1/2)
//       3) 1x Low-Coverage WGS / Ancient DNA target (exact Poisson 1.0x reads + 0.5% error -> GLs)
//       4) Exact Ground-Truth phased haplotypes for all 200 held-out targets across all M_ref sites!
void prepare_1kg_benchmark(const std::string& vcf_gz_path,
                           const std::string& panel_pop_path,
                           const std::string& gmap_path,
                           const std::string& array_sites_snp_path, // e.g. AADR .snp (real array sites!)
                           const std::string& out_dir,
                           int n_test_per_superpop = 40,
                           double min_maf = 0.005,
                           double lc_depth = 1.0,
                           uint64_t seed = 42);

// Write imputed dosages & genotype probabilities to VCF.gz
void write_imputed_vcf_gz(const RefPanel& ref,
                          const std::vector<std::string>& sample_ids,
                          const std::vector<float>& dosages, // [n_samples * M_ref] in [0, 2]
                          const std::vector<float>& info_r2, // [M_ref]
                          const std::string& out_vcf_gz);

} // namespace imp
