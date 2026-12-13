#include "panel_io.hpp"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <zlib.h>

namespace imp {

namespace {

inline uint64_t splitmix64(uint64_t& st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double rand_u01(uint64_t& st) {
    return static_cast<double>(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
}

inline int rand_poisson(double lam, uint64_t& st) {
    const double L = std::exp(-lam);
    int k = 0;
    double p = 1.0;
    do {
        ++k;
        p *= rand_u01(st);
    } while (p > L);
    return k - 1;
}

template <typename T>
void write_pod(FILE* fp, const T& v) {
    if (std::fwrite(&v, sizeof(T), 1, fp) != 1) throw std::runtime_error("Binary write failed");
}
template <typename T>
void read_pod(FILE* fp, T& v) {
    if (std::fread(&v, sizeof(T), 1, fp) != 1) throw std::runtime_error("Binary read failed");
}
void write_str(FILE* fp, const std::string& s) {
    uint32_t n = static_cast<uint32_t>(s.size());
    write_pod(fp, n);
    if (n) std::fwrite(s.data(), 1, n, fp);
}
std::string read_str(FILE* fp) {
    uint32_t n = 0;
    read_pod(fp, n);
    std::string s(n, '\0');
    if (n && std::fread(&s[0], 1, n, fp) != n) throw std::runtime_error("Binary string read failed");
    return s;
}

} // namespace

void GeneticMap::load(const std::string& path) {
    pos.clear();
    cm.clear();
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open genetic map: " + path);
    int64_t bp = 0;
    double c = 0.0;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        if (iss >> bp >> c) {
            if (!pos.empty() && bp <= pos.back()) continue;
            if (!cm.empty() && c < cm.back()) c = cm.back();
            pos.push_back(bp);
            cm.push_back(c);
        }
    }
    if (pos.empty()) throw std::runtime_error("Genetic map is empty: " + path);
}

double GeneticMap::interp_cm(int64_t bp) const {
    if (pos.empty()) return static_cast<double>(bp) * 1e-6; // 1 cM / Mb fallback
    if (bp <= pos.front()) {
        return std::max(0.0, cm.front() - static_cast<double>(pos.front() - bp) * 1e-6);
    }
    if (bp >= pos.back()) {
        return cm.back() + static_cast<double>(bp - pos.back()) * 1e-6;
    }
    auto it = std::lower_bound(pos.begin(), pos.end(), bp);
    size_t idx = static_cast<size_t>(it - pos.begin());
    if (pos[idx] == bp) return cm[idx];
    size_t i0 = idx - 1;
    double frac = static_cast<double>(bp - pos[i0]) / static_cast<double>(pos[idx] - pos[i0]);
    return cm[i0] + frac * (cm[idx] - cm[i0]);
}

void save_ref_panel_bin(const RefPanel& ref, const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot write .igref: " + path);
    const uint32_t magic = 0x49475231u; // "IGR1"
    write_pod(fp, magic);
    write_pod(fp, ref.n_haps);
    write_pod(fp, ref.n_sites);
    write_pod(fp, ref.words_per_site);
    uint32_t nsamp = static_cast<uint32_t>(ref.sample_ids.size());
    write_pod(fp, nsamp);
    for (const auto& s : ref.sample_ids) write_str(fp, s);
    for (const auto& v : ref.sites) {
        write_pod(fp, v.chrom);
        write_pod(fp, v.pos);
        write_str(fp, v.id);
        write_pod(fp, v.ref);
        write_pod(fp, v.alt);
        write_pod(fp, v.gpos_cm);
        write_pod(fp, v.af);
    }
    if (!ref.bits.empty()) {
        std::fwrite(ref.bits.data(), sizeof(uint32_t), ref.bits.size(), fp);
    }
    std::fclose(fp);
}

RefPanel load_ref_panel_bin(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open .igref: " + path);
    uint32_t magic = 0;
    read_pod(fp, magic);
    if (magic != 0x49475231u) {
        std::fclose(fp);
        throw std::runtime_error("Invalid .igref magic in " + path);
    }
    RefPanel ref;
    read_pod(fp, ref.n_haps);
    read_pod(fp, ref.n_sites);
    read_pod(fp, ref.words_per_site);
    uint32_t nsamp = 0;
    read_pod(fp, nsamp);
    ref.sample_ids.resize(nsamp);
    for (uint32_t i = 0; i < nsamp; ++i) ref.sample_ids[i] = read_str(fp);
    ref.sites.resize(ref.n_sites);
    for (int m = 0; m < ref.n_sites; ++m) {
        auto& v = ref.sites[m];
        read_pod(fp, v.chrom);
        read_pod(fp, v.pos);
        v.id = read_str(fp);
        read_pod(fp, v.ref);
        read_pod(fp, v.alt);
        read_pod(fp, v.gpos_cm);
        read_pod(fp, v.af);
    }
    ref.bits.resize(static_cast<size_t>(ref.n_sites) * ref.words_per_site);
    if (!ref.bits.empty() &&
        std::fread(ref.bits.data(), sizeof(uint32_t), ref.bits.size(), fp) != ref.bits.size()) {
        std::fclose(fp);
        throw std::runtime_error("Truncated .igref bit array in " + path);
    }
    std::fclose(fp);
    return ref;
}

void save_target_bin(const TargetCohort& tgt, const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot write .igtgt: " + path);
    const uint32_t magic = 0x49475431u; // "IGT1"
    write_pod(fp, magic);
    write_pod(fp, tgt.n_samples);
    write_pod(fp, tgt.n_typed);
    uint8_t fl = (tgt.is_phased ? 1u : 0u) | (tgt.has_gl ? 2u : 0u);
    write_pod(fp, fl);
    for (const auto& s : tgt.sample_ids) write_str(fp, s);
    uint32_t nsp = static_cast<uint32_t>(tgt.superpops.size());
    write_pod(fp, nsp);
    for (const auto& s : tgt.superpops) write_str(fp, s);
    if (!tgt.typed_to_ref.empty()) {
        std::fwrite(tgt.typed_to_ref.data(), sizeof(int), tgt.typed_to_ref.size(), fp);
    }
    uint64_t nh = tgt.hap_alleles.size(), ng = tgt.geno.size(), ngl = tgt.gl.size();
    write_pod(fp, nh); write_pod(fp, ng); write_pod(fp, ngl);
    if (nh) std::fwrite(tgt.hap_alleles.data(), 1, nh, fp);
    if (ng) std::fwrite(tgt.geno.data(), 1, ng, fp);
    if (ngl) std::fwrite(tgt.gl.data(), sizeof(float), ngl, fp);
    std::fclose(fp);
}

TargetCohort load_target_bin(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open .igtgt: " + path);
    uint32_t magic = 0;
    read_pod(fp, magic);
    if (magic != 0x49475431u) {
        std::fclose(fp);
        throw std::runtime_error("Invalid .igtgt magic in " + path);
    }
    TargetCohort tgt;
    read_pod(fp, tgt.n_samples);
    read_pod(fp, tgt.n_typed);
    uint8_t fl = 0;
    read_pod(fp, fl);
    tgt.is_phased = (fl & 1u) != 0;
    tgt.has_gl = (fl & 2u) != 0;
    tgt.sample_ids.resize(tgt.n_samples);
    for (int i = 0; i < tgt.n_samples; ++i) tgt.sample_ids[i] = read_str(fp);
    uint32_t nsp = 0;
    read_pod(fp, nsp);
    tgt.superpops.resize(nsp);
    for (uint32_t i = 0; i < nsp; ++i) tgt.superpops[i] = read_str(fp);
    tgt.typed_to_ref.resize(tgt.n_typed);
    if (tgt.n_typed > 0 && std::fread(tgt.typed_to_ref.data(), sizeof(int), tgt.n_typed, fp) != static_cast<size_t>(tgt.n_typed))
        throw std::runtime_error("Truncated .igtgt typed_to_ref");
    uint64_t nh = 0, ng = 0, ngl = 0;
    read_pod(fp, nh); read_pod(fp, ng); read_pod(fp, ngl);
    tgt.hap_alleles.resize(nh);
    tgt.geno.resize(ng);
    tgt.gl.resize(ngl);
    if (nh && std::fread(tgt.hap_alleles.data(), 1, nh, fp) != nh)
        throw std::runtime_error("Truncated .igtgt hap_alleles");
    if (ng && std::fread(tgt.geno.data(), 1, ng, fp) != ng)
        throw std::runtime_error("Truncated .igtgt geno");
    if (ngl && std::fread(tgt.gl.data(), sizeof(float), ngl, fp) != ngl)
        throw std::runtime_error("Truncated .igtgt gl");
    std::fclose(fp);
    return tgt;
}

void prepare_1kg_benchmark(const std::string& vcf_gz_path,
                           const std::string& panel_pop_path,
                           const std::string& gmap_path,
                           const std::string& array_sites_snp_path,
                           const std::string& out_dir,
                           int n_test_per_superpop,
                           double min_maf,
                           double lc_depth,
                           uint64_t seed) {
    Timer t_all;
    GeneticMap gmap;
    gmap.load(gmap_path);

    // Load 1000G superpopulation labels (EUR, AFR, EAS, SAS, AMR)
    std::unordered_map<std::string, std::string> id_to_sp;
    {
        std::ifstream pf(panel_pop_path);
        if (!pf) throw std::runtime_error("Cannot open 1000G panel file: " + panel_pop_path);
        std::string hdr, sid, pop, sp, sex;
        std::getline(pf, hdr);
        while (pf >> sid >> pop >> sp >> sex) id_to_sp[sid] = sp;
    }

    // Load real chr22 array SNP positions (from AADR Human Origins .snp)
    std::unordered_set<int64_t> array_pos;
    if (!array_sites_snp_path.empty()) {
        std::ifstream sf(array_sites_snp_path);
        if (!sf) throw std::runtime_error("Cannot open array .snp: " + array_sites_snp_path);
        std::string id, cstr, a1, a2;
        double gp = 0.0;
        int64_t pos = 0;
        while (sf >> id >> cstr >> gp >> pos >> a1 >> a2) {
            if (cstr == "22" || cstr == "chr22") array_pos.insert(pos);
        }
    }

    gzFile gz = gzopen(vcf_gz_path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open VCF.gz: " + vcf_gz_path);
    gzbuffer(gz, 1 << 22);

    std::vector<char> line_buf(1 << 20); // 1 MB max line
    std::vector<std::string> all_samples;
    std::vector<int> ref_cols, test_cols;
    std::vector<std::string> ref_ids, test_ids, test_sps;
    std::vector<int> col_to_ref_idx, col_to_test_idx;

    RefPanel ref;
    // Temp storage for truth haplotypes across all M_ref sites: site-major truth_h0/truth_h1
    std::vector<uint8_t> truth_h0, truth_h1; // [M_ref * n_test]
    std::vector<int> typed_sites;
    uint64_t rng = seed;
    int n_total_vcf = 0, n_kept = 0, n_test = 0, n_ref = 0;

    while (gzgets(gz, line_buf.data(), static_cast<int>(line_buf.size()))) {
        char* p = line_buf.data();
        if (p[0] == '#') {
            if (std::strncmp(p, "#CHROM", 6) == 0) {
                int col = 0;
                char* cur = p;
                while (*cur && *cur != '\n' && *cur != '\r') {
                    char* tok = cur;
                    while (*cur && *cur != '\t' && *cur != '\n' && *cur != '\r') ++cur;
                    char saved = *cur;
                    *cur = '\0';
                    if (col >= 9) all_samples.emplace_back(tok);
                    ++col;
                    if (saved == '\0' || saved == '\n' || saved == '\r') break;
                    ++cur;
                }
                // Deterministic balanced holdout across 5 superpopulations!
                std::unordered_map<std::string, std::vector<int>> by_sp;
                for (int i = 0; i < static_cast<int>(all_samples.size()); ++i) {
                    auto it = id_to_sp.find(all_samples[i]);
                    std::string sp = (it != id_to_sp.end()) ? it->second : "UNK";
                    by_sp[sp].push_back(i);
                }
                std::vector<uint8_t> is_test(all_samples.size(), 0);
                for (const char* sp : {"EUR", "AFR", "EAS", "SAS", "AMR"}) {
                    auto& vec = by_sp[sp];
                    // Deterministic shuffle
                    for (size_t i = vec.size(); i > 1; --i) {
                        size_t j = static_cast<size_t>(splitmix64(rng) % i);
                        std::swap(vec[i - 1], vec[j]);
                    }
                    int take = std::min<int>(n_test_per_superpop, static_cast<int>(vec.size()));
                    for (int k = 0; k < take; ++k) is_test[vec[k]] = 1;
                }
                col_to_ref_idx.assign(all_samples.size(), -1);
                col_to_test_idx.assign(all_samples.size(), -1);
                for (int i = 0; i < static_cast<int>(all_samples.size()); ++i) {
                    if (is_test[i]) {
                        col_to_test_idx[i] = static_cast<int>(test_cols.size());
                        test_cols.push_back(i);
                        test_ids.push_back(all_samples[i]);
                        test_sps.push_back(id_to_sp.count(all_samples[i]) ? id_to_sp[all_samples[i]] : "UNK");
                    } else {
                        col_to_ref_idx[i] = static_cast<int>(ref_cols.size());
                        ref_cols.push_back(i);
                        ref_ids.push_back(all_samples[i]);
                    }
                }
                n_ref = static_cast<int>(ref_cols.size());
                n_test = static_cast<int>(test_cols.size());
                ref.n_haps = n_ref * 2;
                ref.words_per_site = (ref.n_haps + 31) / 32;
                ref.sample_ids = ref_ids;
                std::printf("[prepare-bench] Split %zu 1000G samples -> %d ref (%d haps) + %d held-out test (multi-ancestry)\n",
                            all_samples.size(), n_ref, ref.n_haps, n_test);
            }
            continue;
        }
        ++n_total_vcf;
        // Parse first 9 fields quickly
        char* f[9];
        int fi = 0;
        char* cur = p;
        f[fi++] = cur;
        while (*cur && fi < 9) {
            if (*cur == '\t') { *cur = '\0'; f[fi++] = cur + 1; }
            ++cur;
        }
        if (fi < 9) continue;
        // Advance past FORMAT field to sample 0
        while (*cur && *cur != '\t' && *cur != '\n' && *cur != '\r') ++cur;
        if (*cur != '\t') continue;
        ++cur;

        // Keep strictly biallelic SNPs (1-char A/C/G/T REF & ALT)
        if (f[3][1] != '\0' || f[4][1] != '\0') continue;
        char rbase = f[3][0], abase = f[4][0];
        auto ok_b = [](char c) { return c == 'A' || c == 'C' || c == 'G' || c == 'T'; };
        if (!ok_b(rbase) || !ok_b(abase)) continue;
        int64_t pos = std::strtoll(f[1], nullptr, 10);

        // Parse phased alleles for all samples
        std::vector<uint32_t> site_bits(ref.words_per_site, 0u);
        std::vector<uint8_t> t0(n_test, 0), t1(n_test, 0);
        int ref_alt_cnt = 0;
        bool valid_site = true;
        int s_idx = 0;
        const int n_all = static_cast<int>(all_samples.size());
        while (s_idx < n_all && *cur) {
            if ((cur[0] != '0' && cur[0] != '1') || (cur[1] != '|' && cur[1] != '/') || (cur[2] != '0' && cur[2] != '1')) {
                valid_site = false;
                break;
            }
            uint8_t a0 = static_cast<uint8_t>(cur[0] - '0');
            uint8_t a1 = static_cast<uint8_t>(cur[2] - '0');
            int ri = col_to_ref_idx[s_idx];
            if (ri >= 0) {
                int h0 = ri * 2, h1 = ri * 2 + 1;
                if (a0) { site_bits[h0 >> 5] |= (1u << (h0 & 31)); ++ref_alt_cnt; }
                if (a1) { site_bits[h1 >> 5] |= (1u << (h1 & 31)); ++ref_alt_cnt; }
            } else {
                int ti = col_to_test_idx[s_idx];
                t0[ti] = a0;
                t1[ti] = a1;
            }
            ++s_idx;
            while (*cur && *cur != '\t' && *cur != '\n' && *cur != '\r') ++cur;
            if (*cur == '\t') ++cur;
        }
        if (!valid_site || s_idx != n_all) continue;

        double af = static_cast<double>(ref_alt_cnt) / static_cast<double>(ref.n_haps);
        double maf = std::min(af, 1.0 - af);
        const bool is_arr = array_pos.count(pos) > 0;
        if (maf < min_maf && !is_arr) continue;
        // Skip exact duplicate positions
        if (!ref.sites.empty() && pos <= ref.sites.back().pos) continue;

        VariantInfo vi;
        vi.chrom = 22;
        vi.pos = pos;
        vi.id = f[2];
        vi.ref = rbase;
        vi.alt = abase;
        vi.gpos_cm = gmap.interp_cm(pos);
        vi.af = static_cast<float>(af);
        ref.sites.push_back(std::move(vi));
        ref.bits.insert(ref.bits.end(), site_bits.begin(), site_bits.end());
        truth_h0.insert(truth_h0.end(), t0.begin(), t0.end());
        truth_h1.insert(truth_h1.end(), t1.begin(), t1.end());
        if (is_arr) typed_sites.push_back(n_kept);
        ++n_kept;
    }
    gzclose(gz);

    ref.n_sites = n_kept;
    std::printf("[prepare-bench] Parsed %d chr22 VCF lines -> kept %d biallelic SNPs (MAF>=%.4f), %zu real array typed sites (%.1f%% masked!)\n",
                n_total_vcf, n_kept, min_maf, typed_sites.size(),
                100.0 * (1.0 - static_cast<double>(typed_sites.size()) / std::max(1, n_kept)));

    save_ref_panel_bin(ref, out_dir + "/chr22_ref.igref");

    // 1. Save full ground-truth phased haplotypes for all 200 held-out targets across all M_ref sites
    {
        TargetCohort truth;
        truth.n_samples = n_test;
        truth.n_typed = n_kept;
        truth.is_phased = true;
        truth.sample_ids = test_ids;
        truth.superpops = test_sps;
        truth.typed_to_ref.resize(n_kept);
        for (int m = 0; m < n_kept; ++m) truth.typed_to_ref[m] = m;
        truth.hap_alleles.resize(static_cast<size_t>(2 * n_test) * n_kept);
        for (int s = 0; s < n_test; ++s) {
            for (int m = 0; m < n_kept; ++m) {
                truth.hap_alleles[static_cast<size_t>(2 * s) * n_kept + m]     = truth_h0[static_cast<size_t>(m) * n_test + s];
                truth.hap_alleles[static_cast<size_t>(2 * s + 1) * n_kept + m] = truth_h1[static_cast<size_t>(m) * n_test + s];
            }
        }
        save_target_bin(truth, out_dir + "/chr22_truth.igtgt");
    }

    // 2. Phased Array target (only real array SNP positions, ~95% masked!)
    {
        TargetCohort arr_ph;
        arr_ph.n_samples = n_test;
        arr_ph.n_typed = static_cast<int>(typed_sites.size());
        arr_ph.is_phased = true;
        arr_ph.sample_ids = test_ids;
        arr_ph.superpops = test_sps;
        arr_ph.typed_to_ref = typed_sites;
        arr_ph.hap_alleles.resize(static_cast<size_t>(2 * n_test) * typed_sites.size());
        for (int s = 0; s < n_test; ++s) {
            for (size_t t = 0; t < typed_sites.size(); ++t) {
                int m = typed_sites[t];
                arr_ph.hap_alleles[static_cast<size_t>(2 * s) * typed_sites.size() + t]     = truth_h0[static_cast<size_t>(m) * n_test + s];
                arr_ph.hap_alleles[static_cast<size_t>(2 * s + 1) * typed_sites.size() + t] = truth_h1[static_cast<size_t>(m) * n_test + s];
            }
        }
        save_target_bin(arr_ph, out_dir + "/chr22_array_phased.igtgt");
    }

    // 3. Unphased Diploid Array target (phase stripped -> 0/1/2 only!)
    {
        TargetCohort arr_un;
        arr_un.n_samples = n_test;
        arr_un.n_typed = static_cast<int>(typed_sites.size());
        arr_un.is_phased = false;
        arr_un.sample_ids = test_ids;
        arr_un.superpops = test_sps;
        arr_un.typed_to_ref = typed_sites;
        arr_un.geno.resize(static_cast<size_t>(n_test) * typed_sites.size());
        for (int s = 0; s < n_test; ++s) {
            for (size_t t = 0; t < typed_sites.size(); ++t) {
                int m = typed_sites[t];
                arr_un.geno[static_cast<size_t>(s) * typed_sites.size() + t] =
                    static_cast<uint8_t>(truth_h0[static_cast<size_t>(m) * n_test + s] +
                                         truth_h1[static_cast<size_t>(m) * n_test + s]);
            }
        }
        save_target_bin(arr_un, out_dir + "/chr22_array_unphased.igtgt");
    }

    // 4. Low-Coverage WGS / Ancient DNA target (1.0x Poisson read depth, 0.5% sequencing error -> GLs!)
    {
        TargetCohort lc;
        lc.n_samples = n_test;
        lc.n_typed = n_kept;
        lc.is_phased = false;
        lc.has_gl = true;
        lc.sample_ids = test_ids;
        lc.superpops = test_sps;
        lc.typed_to_ref.resize(n_kept);
        for (int m = 0; m < n_kept; ++m) lc.typed_to_ref[m] = m;
        lc.gl.resize(static_cast<size_t>(n_test) * n_kept * 3, 1.0f);
        const double eps = 0.005;
        for (int s = 0; s < n_test; ++s) {
            for (int m = 0; m < n_kept; ++m) {
                int dp = rand_poisson(lc_depth, rng);
                if (dp == 0) continue; // (1.0, 1.0, 1.0) = uninformative missing read!
                int g_true = truth_h0[static_cast<size_t>(m) * n_test + s] +
                             truth_h1[static_cast<size_t>(m) * n_test + s];
                double p_alt = (g_true == 0) ? eps : ((g_true == 2) ? (1.0 - eps) : 0.5);
                int n_alt = 0;
                for (int r = 0; r < dp; ++r) {
                    if (rand_u01(rng) < p_alt) ++n_alt;
                }
                int n_ref_r = dp - n_alt;
                // Exact binomial genotype likelihoods P(reads | G = 0, 1, 2), normalized by max
                double l0 = std::pow(1.0 - eps, n_ref_r) * std::pow(eps, n_alt);
                double l1 = std::pow(0.5, dp);
                double l2 = std::pow(eps, n_ref_r) * std::pow(1.0 - eps, n_alt);
                double mx = std::max({l0, l1, l2, 1e-30});
                size_t off = (static_cast<size_t>(s) * n_kept + m) * 3;
                lc.gl[off + 0] = static_cast<float>(l0 / mx);
                lc.gl[off + 1] = static_cast<float>(l1 / mx);
                lc.gl[off + 2] = static_cast<float>(l2 / mx);
            }
        }
        save_target_bin(lc, out_dir + "/chr22_lcwgs_1x.igtgt");
    }

    std::printf("[prepare-bench] All 1000G chr22 benchmark binaries saved to %s in %.1f s!\n",
                out_dir.c_str(), t_all.ms() * 1e-3);
}

void write_imputed_vcf_gz(const RefPanel& ref,
                          const std::vector<std::string>& sample_ids,
                          const std::vector<float>& dosages,
                          const std::vector<float>& info_r2,
                          const std::string& out_vcf_gz) {
    gzFile out = gzopen(out_vcf_gz.c_str(), "wb");
    if (!out) throw std::runtime_error("Cannot write imputed VCF.gz: " + out_vcf_gz);
    gzbuffer(out, 1 << 20);
    gzprintf(out, "##fileformat=VCFv4.2\n##source=impute-gpu\n");
    gzprintf(out, "##INFO=<ID=R2,Number=1,Type=Float,Description=\"Estimated Imputation Accuracy (Minimac R2)\">\n");
    gzprintf(out, "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Best-guess Genotype\">\n");
    gzprintf(out, "##FORMAT=<ID=DS,Number=1,Type=Float,Description=\"Estimated ALT Allele Dosage\">\n");
    gzprintf(out, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
    for (const auto& s : sample_ids) gzprintf(out, "\t%s", s.c_str());
    gzprintf(out, "\n");

    const int N = static_cast<int>(sample_ids.size());
    std::string line;
    line.reserve(static_cast<size_t>(N) * 12 + 128);
    char buf[128];
    for (int m = 0; m < ref.n_sites; ++m) {
        const auto& v = ref.sites[m];
        line.clear();
        std::snprintf(buf, sizeof(buf), "%d\t%lld\t%s\t%c\t%c\t.\tPASS\tR2=%.4f\tGT:DS",
                      v.chrom, static_cast<long long>(v.pos), v.id.c_str(), v.ref, v.alt, info_r2[m]);
        line += buf;
        for (int s = 0; s < N; ++s) {
            float ds = dosages[static_cast<size_t>(s) * ref.n_sites + m];
            const char* gt = (ds < 0.5f) ? "0/0" : ((ds < 1.5f) ? "0/1" : "1/1");
            std::snprintf(buf, sizeof(buf), "\t%s:%.3f", gt, ds);
            line += buf;
        }
        line.push_back('\n');
        gzwrite(out, line.data(), static_cast<unsigned>(line.size()));
    }
    gzclose(out);
}

} // namespace imp
