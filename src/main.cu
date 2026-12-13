#include "common.hpp"
#include "hmm_gpu.cuh"
#include "panel_io.hpp"
#include "pbwt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace imp;

namespace {

struct EvalSummary {
    struct BinRow {
        std::string label;
        double maf_lo = 0.0, maf_hi = 0.0;
        int n_sites = 0;
        double agg_r2 = 0.0;
        double mean_site_r2 = 0.0;
        double concordance = 0.0;
    };
    std::vector<BinRow> maf_bins;
    std::vector<std::pair<std::string, double>> sp_r2; // superpop -> aggregate R^2
    double overall_agg_r2 = 0.0;
    double overall_mean_site_r2 = 0.0;
    double overall_concordance = 0.0;
    double switch_error_rate = -1.0; // -1 if not evaluated
    int n_eval_sites = 0;
};

static double pearson_r2_from_sums(double n, double sx, double sy, double sxx, double syy, double sxy) {
    if (n <= 1.0) return 0.0;
    double vx = sxx - (sx * sx) / n;
    double vy = syy - (sy * sy) / n;
    if (vx <= 1e-12 || vy <= 1e-12) return 0.0;
    double cov = sxy - (sx * sy) / n;
    double r = cov / std::sqrt(vx * vy);
    return r * r;
}

static EvalSummary evaluate_imputation(const RefPanel& ref,
                                       const TargetCohort& truth,
                                       const std::vector<float>& dosages,
                                       const std::vector<uint8_t>* phased_typed,
                                       const TargetCohort* input_tgt,
                                       bool exclude_typed) {
    EvalSummary ev;
    const int N = truth.n_samples;
    const int M = ref.n_sites;

    std::vector<uint8_t> is_typed(M, 0);
    if (exclude_typed && input_tgt != nullptr) {
        for (int m : input_tgt->typed_to_ref) {
            if (m >= 0 && m < M) is_typed[m] = 1;
        }
    }

    const std::vector<std::pair<double, double>> bins = {
        {0.005, 0.01}, {0.01, 0.02}, {0.02, 0.05},
        {0.05, 0.10},  {0.10, 0.20}, {0.20, 0.5001}
    };
    const std::vector<std::string> bin_labels = {
        "0.5-1%", "1-2%", "2-5%", "5-10%", "10-20%", "20-50%"
    };

    const int NB = static_cast<int>(bins.size());
    std::vector<double> b_n(NB, 0), b_sx(NB, 0), b_sy(NB, 0), b_sxx(NB, 0), b_syy(NB, 0), b_sxy(NB, 0);
    std::vector<double> b_site_r2_sum(NB, 0);
    std::vector<int> b_site_r2_cnt(NB, 0), b_sites(NB, 0);
    std::vector<uint64_t> b_conc(NB, 0), b_tot(NB, 0);

    // Superpopulation accumulators
    const std::vector<std::string> sps = {"EUR", "AFR", "EAS", "SAS", "AMR"};
    std::unordered_map<std::string, int> sp_idx;
    for (int i = 0; i < static_cast<int>(sps.size()); ++i) sp_idx[sps[i]] = i;
    std::vector<int> sample_sp(N, -1);
    for (int s = 0; s < N; ++s) {
        if (s < static_cast<int>(truth.superpops.size())) {
            auto it = sp_idx.find(truth.superpops[s]);
            if (it != sp_idx.end()) sample_sp[s] = it->second;
        }
    }
    std::vector<double> sp_n(5, 0), sp_sx(5, 0), sp_sy(5, 0), sp_sxx(5, 0), sp_syy(5, 0), sp_sxy(5, 0);

    double all_n = 0, all_sx = 0, all_sy = 0, all_sxx = 0, all_syy = 0, all_sxy = 0;
    double all_site_r2_sum = 0;
    int all_site_r2_cnt = 0;
    uint64_t all_conc = 0, all_tot = 0;

    for (int m = 0; m < M; ++m) {
        if (exclude_typed && is_typed[m]) continue;
        double af = ref.sites[m].af;
        double maf = std::min(af, 1.0 - af);
        int bi = -1;
        for (int i = 0; i < NB; ++i) {
            if (maf >= bins[i].first && maf < bins[i].second) { bi = i; break; }
        }
        if (bi < 0) continue;

        ++ev.n_eval_sites;
        ++b_sites[bi];

        double sn = 0, ssx = 0, ssy = 0, ssxx = 0, ssyy = 0, ssxy = 0;
        for (int s = 0; s < N; ++s) {
            int g_true = static_cast<int>(truth.hap_alleles[static_cast<size_t>(2 * s) * M + m]) +
                         static_cast<int>(truth.hap_alleles[static_cast<size_t>(2 * s + 1) * M + m]);
            double x = static_cast<double>(g_true);
            double y = static_cast<double>(dosages[static_cast<size_t>(s) * M + m]);
            int g_pred = (y < 0.5) ? 0 : ((y < 1.5) ? 1 : 2);

            sn += 1.0; ssx += x; ssy += y; ssxx += x * x; ssyy += y * y; ssxy += x * y;
            if (g_pred == g_true) { ++b_conc[bi]; ++all_conc; }
            ++b_tot[bi]; ++all_tot;

            int si = sample_sp[s];
            if (si >= 0) {
                sp_n[si] += 1.0; sp_sx[si] += x; sp_sy[si] += y;
                sp_sxx[si] += x * x; sp_syy[si] += y * y; sp_sxy[si] += x * y;
            }
        }
        b_n[bi] += sn; b_sx[bi] += ssx; b_sy[bi] += ssy;
        b_sxx[bi] += ssxx; b_syy[bi] += ssyy; b_sxy[bi] += ssxy;
        all_n += sn; all_sx += ssx; all_sy += ssy;
        all_sxx += ssxx; all_syy += ssyy; all_sxy += ssxy;

        double vx = ssxx - (ssx * ssx) / sn;
        double vy = ssyy - (ssy * ssy) / sn;
        if (vx > 1e-12 && vy > 1e-12) {
            double r2_site = pearson_r2_from_sums(sn, ssx, ssy, ssxx, ssyy, ssxy);
            b_site_r2_sum[bi] += r2_site;
            ++b_site_r2_cnt[bi];
            all_site_r2_sum += r2_site;
            ++all_site_r2_cnt;
        }
    }

    ev.maf_bins.resize(NB);
    for (int i = 0; i < NB; ++i) {
        ev.maf_bins[i].label = bin_labels[i];
        ev.maf_bins[i].maf_lo = bins[i].first;
        ev.maf_bins[i].maf_hi = bins[i].second;
        ev.maf_bins[i].n_sites = b_sites[i];
        ev.maf_bins[i].agg_r2 = pearson_r2_from_sums(b_n[i], b_sx[i], b_sy[i], b_sxx[i], b_syy[i], b_sxy[i]);
        ev.maf_bins[i].mean_site_r2 = (b_site_r2_cnt[i] > 0) ? (b_site_r2_sum[i] / b_site_r2_cnt[i]) : 0.0;
        ev.maf_bins[i].concordance = (b_tot[i] > 0) ? (static_cast<double>(b_conc[i]) / b_tot[i]) : 0.0;
    }

    for (int i = 0; i < 5; ++i) {
        if (sp_n[i] > 0) {
            ev.sp_r2.emplace_back(sps[i], pearson_r2_from_sums(sp_n[i], sp_sx[i], sp_sy[i], sp_sxx[i], sp_syy[i], sp_sxy[i]));
        }
    }

    ev.overall_agg_r2 = pearson_r2_from_sums(all_n, all_sx, all_sy, all_sxx, all_syy, all_sxy);
    ev.overall_mean_site_r2 = (all_site_r2_cnt > 0) ? (all_site_r2_sum / all_site_r2_cnt) : 0.0;
    ev.overall_concordance = (all_tot > 0) ? (static_cast<double>(all_conc) / all_tot) : 0.0;

    // Phasing Switch Error Rate (SER) on heterozygous typed markers
    if (phased_typed != nullptr && !phased_typed->empty() && input_tgt != nullptr) {
        const int T = input_tgt->n_typed;
        uint64_t total_switches = 0, total_het_pairs = 0;
        for (int s = 0; s < N; ++s) {
            int prev_ori = -1;
            for (int t = 0; t < T; ++t) {
                int m = input_tgt->typed_to_ref[t];
                uint8_t g0 = truth.hap_alleles[static_cast<size_t>(2 * s) * M + m];
                uint8_t g1 = truth.hap_alleles[static_cast<size_t>(2 * s + 1) * M + m];
                if (g0 == g1) continue; // only true hets
                uint8_t p0 = (*phased_typed)[static_cast<size_t>(2 * s) * T + t];
                uint8_t p1 = (*phased_typed)[static_cast<size_t>(2 * s + 1) * T + t];
                if (p0 == p1) continue;
                int ori = (p0 == g0) ? 0 : 1;
                if (prev_ori >= 0) {
                    if (ori != prev_ori) ++total_switches;
                    ++total_het_pairs;
                }
                prev_ori = ori;
            }
        }
        ev.switch_error_rate = (total_het_pairs > 0)
                                   ? (static_cast<double>(total_switches) / static_cast<double>(total_het_pairs))
                                   : 0.0;
    }
    return ev;
}

static void print_eval_summary(const std::string& title, const EvalSummary& ev) {
    std::printf("\n=== %s (%d evaluated sites) ===\n", title.c_str(), ev.n_eval_sites);
    std::printf("  %-8s %8s %10s %12s %11s\n", "MAF Bin", "Sites", "Agg R^2", "Mean Site R^2", "Concordance");
    for (const auto& r : ev.maf_bins) {
        std::printf("  %-8s %8d %10.4f %12.4f %10.2f%%\n",
                    r.label.c_str(), r.n_sites, r.agg_r2, r.mean_site_r2, 100.0 * r.concordance);
    }
    std::printf("  %-8s %8d %10.4f %12.4f %10.2f%%\n",
                "ALL", ev.n_eval_sites, ev.overall_agg_r2, ev.overall_mean_site_r2, 100.0 * ev.overall_concordance);
    if (!ev.sp_r2.empty()) {
        std::printf("  Superpopulation Agg R^2:");
        for (const auto& kv : ev.sp_r2) {
            std::printf("  %s=%.4f", kv.first.c_str(), kv.second);
        }
        std::printf("\n");
    }
    if (ev.switch_error_rate >= 0.0) {
        std::printf("  Phasing Switch Error Rate (SER): %.3f%%\n", 100.0 * ev.switch_error_rate);
    }
}

// Compute Raw 1x lcWGS baseline dosages (HWE ref AF prior * GL, NO LD imputation!)
static std::vector<float> compute_raw_gl_dosages(const RefPanel& ref, const TargetCohort& lc) {
    const int N = lc.n_samples;
    const int M = ref.n_sites;
    std::vector<float> dos(static_cast<size_t>(N) * M, 0.0f);
    for (int m = 0; m < M; ++m) {
        float p = ref.sites[m].af;
        float q = 1.0f - p;
        float pr0 = q * q, pr1 = 2.0f * p * q, pr2 = p * p;
        for (int s = 0; s < N; ++s) {
            size_t off = (static_cast<size_t>(s) * M + m) * 3;
            float p0 = pr0 * lc.gl[off + 0];
            float p1 = pr1 * lc.gl[off + 1];
            float p2 = pr2 * lc.gl[off + 2];
            float z = p0 + p1 + p2 + 1e-30f;
            dos[static_cast<size_t>(s) * M + m] = (p1 + 2.0f * p2) / z;
        }
    }
    return dos;
}

static void print_gpu_info() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        std::printf("[gpu] %s (sm_%d%d, %.1f GB VRAM, %d SMs)\n",
                    prop.name, prop.major, prop.minor,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                    prop.multiProcessorCount);
    }
}

static void print_usage() {
    std::printf(
        "impute-gpu — Zero-Dependency CUDA Li-Stephens Phasing & Imputation Engine\n\n"
        "Commands:\n"
        "  prepare-bench   Build 1000 Genomes chr22 multi-ancestry benchmark binaries (.igref/.igtgt)\n"
        "                  --vcf <chr22.vcf.gz> --panel <samples.panel> --gmap <chr22.gmap>\n"
        "                  --array-snp <sites.snp> --out-dir <dir> [--n-per-sp 40] [--min-maf 0.005] [--depth 1.0]\n"
        "  impute-phased   GPU Haploid Phased Array Imputation (Minimac4/Beagle5 mode: PBWT or Full-Panel)\n"
        "                  --ref <ref.igref> --target <arr_phased.igtgt> [--K 512] [--Ne 20000] [--err 0.001]\n"
        "                  [--truth <truth.igtgt>] [--out-vcf <out.vcf.gz>]\n"
        "  impute-diploid  GPU Exact O(K^2) Diploid Imputation & Phasing (Unphased Array or 1x lcWGS GLIMPSE2 mode)\n"
        "                  --ref <ref.igref> --target <tgt.igtgt> [--Ne 20000] [--err 0.001]\n"
        "                  [--win-core N] [--win-pad N] [--truth <truth.igtgt>] [--out-vcf <out.vcf.gz>]\n"
        "  selftest        Verify GPU vs. exact Pure-CPU oracle (haploid & diploid) + measure speedup\n"
        "                  --data-dir <dir>\n"
        "  bench-all       Run full 1000G chr22 multi-ancestry benchmark suite & save results TSVs\n"
        "                  --data-dir <dir> --out-dir <results_dir>\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        CliArgs args = CliArgs::parse(argc, argv);
        if (args.cmd.empty() || args.cmd == "-h" || args.cmd == "--help") {
            print_usage();
            return 0;
        }

        if (args.cmd == "prepare-bench") {
            prepare_1kg_benchmark(
                args.get("vcf"),
                args.get("panel"),
                args.get("gmap"),
                args.get("array-snp"),
                args.get("out-dir", "data"),
                args.get_i("n-per-sp", 40),
                args.get_d("min-maf", 0.005),
                args.get_d("depth", 1.0),
                static_cast<uint64_t>(args.get_i("seed", 42)));
            return 0;
        }

        print_gpu_info();

        if (args.cmd == "impute-phased") {
            RefPanel ref = load_ref_panel_bin(args.get("ref"));
            TargetCohort tgt = load_target_bin(args.get("target"));
            ImputeParams p;
            p.K = args.get_i("K", 512);
            p.Ne = args.get_d("Ne", 20000.0);
            p.err = args.get_d("err", 0.001);
            p.win_core = args.get_i("win-core", 1024);
            p.win_pad = args.get_i("win-pad", 128);
            p.batch_size = args.get_i("batch", 32);

            auto res = run_haploid_gpu(ref, tgt, p);
            double n_imp = static_cast<double>(res.n_samples) * res.n_sites;
            std::printf("[impute-phased] K=%d | %d samples x %d sites (%.2fM genotypes) in %.1f ms "
                        "(select=%.1f ms, hmm=%.1f ms, proj=%.1f ms | %.2fM geno/s)\n",
                        std::min(p.K, ref.n_haps), res.n_samples, res.n_sites, n_imp * 1e-6,
                        res.ms_total, res.ms_select, res.ms_hmm, res.ms_project,
                        n_imp / (res.ms_total * 1e3));

            if (args.has("truth")) {
                TargetCohort truth = load_target_bin(args.get("truth"));
                auto ev = evaluate_imputation(ref, truth, res.dosages, nullptr, &tgt, true);
                print_eval_summary("Phased Array GPU Imputation (K=" + std::to_string(std::min(p.K, ref.n_haps)) + ")", ev);
            }
            if (args.has("out-vcf")) {
                Timer tw;
                write_imputed_vcf_gz(ref, tgt.sample_ids, res.dosages, res.info_r2, args.get("out-vcf"));
                std::printf("[io] Wrote %s in %.1f ms\n", args.get("out-vcf").c_str(), tw.ms());
            }
            return 0;
        }

        if (args.cmd == "impute-diploid") {
            RefPanel ref = load_ref_panel_bin(args.get("ref"));
            TargetCohort tgt = load_target_bin(args.get("target"));
            ImputeParams p;
            p.K = 64;
            p.Ne = args.get_d("Ne", 20000.0);
            p.err = args.get_d("err", 0.001);
            // Auto-scale window size for dense lcWGS (2-3 cM chunks) vs sparse array (~8 cM chunks)
            int def_core = tgt.has_gl ? 4096 : 1024;
            int def_pad = tgt.has_gl ? 1024 : 128;
            p.win_core = args.get_i("win-core", def_core);
            p.win_pad = args.get_i("win-pad", def_pad);
            p.batch_size = args.get_i("batch", tgt.has_gl ? 40 : 72);
            p.refine_iters = args.get_i("iters", tgt.has_gl ? 1 : 2);
            p.do_phase = (args.get_i("phase", 1) != 0);

            auto res = run_diploid_gpu(ref, tgt, p);
            double n_imp = static_cast<double>(res.n_samples) * res.n_sites;
            std::printf("[impute-diploid] %s | K=64 (4096 exact pairs) | %d samples x %d sites in %.1f ms "
                        "(select=%.1f ms, hmm=%.1f ms, proj=%.1f ms | %.2fM geno/s)\n",
                        tgt.has_gl ? "1x lcWGS GL" : "Unphased Array",
                        res.n_samples, res.n_sites, res.ms_total,
                        res.ms_select, res.ms_hmm, res.ms_project,
                        n_imp / (res.ms_total * 1e3));

            if (args.has("truth")) {
                TargetCohort truth = load_target_bin(args.get("truth"));
                auto ev = evaluate_imputation(ref, truth, res.dosages,
                                              p.do_phase ? &res.phased_typed : nullptr,
                                              &tgt, !tgt.has_gl);
                print_eval_summary(tgt.has_gl ? "1x lcWGS GPU Diploid Imputation (GLIMPSE2 mode)"
                                              : "Unphased Array GPU Diploid Imputation & Phasing",
                                   ev);
            }
            if (args.has("out-vcf")) {
                Timer tw;
                write_imputed_vcf_gz(ref, tgt.sample_ids, res.dosages, res.info_r2, args.get("out-vcf"));
                std::printf("[io] Wrote %s in %.1f ms\n", args.get("out-vcf").c_str(), tw.ms());
            }
            return 0;
        }

        if (args.cmd == "selftest") {
            std::string ddir = args.get("data-dir", "data");
            RefPanel ref = load_ref_panel_bin(ddir + "/chr22_ref.igref");
            TargetCohort arr_ph = load_target_bin(ddir + "/chr22_array_phased.igtgt");
            TargetCohort arr_un = load_target_bin(ddir + "/chr22_array_unphased.igtgt");

            const int N_CHK = std::min(8, arr_ph.n_samples);
            std::printf("\n=== Self-Test: GPU vs Pure-CPU Reference Oracle (N=%d samples, M=%d sites) ===\n",
                        N_CHK, ref.n_sites);

            // Slice first N_CHK samples for exact 1-to-1 oracle comparison
            auto slice_tgt = [&](const TargetCohort& src, int n) {
                TargetCohort dst = src;
                dst.n_samples = n;
                dst.sample_ids.resize(n);
                if (!dst.superpops.empty()) dst.superpops.resize(n);
                if (!dst.hap_alleles.empty()) dst.hap_alleles.resize(static_cast<size_t>(2 * n) * dst.n_typed);
                if (!dst.geno.empty()) dst.geno.resize(static_cast<size_t>(n) * dst.n_typed);
                if (!dst.gl.empty()) dst.gl.resize(static_cast<size_t>(n) * dst.n_typed * 3);
                return dst;
            };

            // 1. Haploid PBWT K=512 GPU vs CPU
            {
                TargetCohort sub = slice_tgt(arr_ph, N_CHK);
                ImputeParams p;
                p.K = 512; p.win_core = 1024; p.win_pad = 128; p.batch_size = 16;
                auto windows = build_marker_windows(sub.n_typed, p.win_core, p.win_pad);
                BidirectionalPBWT pbwt;
                pbwt.build(ref, sub.typed_to_ref);
                auto sel = select_pbwt_haploid(ref, sub, windows, pbwt, p.K);

                auto g_res = run_haploid_gpu(ref, sub, p);
                auto c_res = run_haploid_cpu_oracle(ref, sub, windows, sel, p, N_CHK, 1);

                double max_diff = 0.0, mae = 0.0;
                for (size_t i = 0; i < g_res.dosages.size(); ++i) {
                    double d = std::fabs(g_res.dosages[i] - c_res.dosages[i]);
                    if (d > max_diff) max_diff = d;
                    mae += d;
                }
                mae /= static_cast<double>(g_res.dosages.size());
                double gpu_core = g_res.ms_hmm + g_res.ms_project;
                std::printf("[selftest 1] Haploid PBWT K=512: max|diff|=%.3e, MAE=%.3e | GPU core=%.1f ms vs 1T-CPU=%.1f ms (%.1fx)\n",
                            max_diff, mae, gpu_core, c_res.ms_total, c_res.ms_total / std::max(0.1, gpu_core));
                if (max_diff > 1e-3) throw std::runtime_error("Haploid GPU vs CPU oracle mismatch!");
            }

            // 2. Diploid Exact O(K^2) K=64 GPU vs CPU
            {
                TargetCohort sub = slice_tgt(arr_un, N_CHK);
                ImputeParams p;
                p.K = 64; p.win_core = 1024; p.win_pad = 128; p.batch_size = 16; p.do_phase = false;
                auto windows = build_marker_windows(sub.n_typed, p.win_core, p.win_pad);
                auto sel = select_diploid_templates(ref, sub, windows, 64);

                auto g_res = run_diploid_gpu(ref, sub, p);
                auto c_res = run_diploid_cpu_oracle(ref, sub, windows, sel, p, N_CHK, 1);

                double max_diff = 0.0, mae = 0.0;
                for (size_t i = 0; i < g_res.dosages.size(); ++i) {
                    double d = std::fabs(g_res.dosages[i] - c_res.dosages[i]);
                    if (d > max_diff) max_diff = d;
                    mae += d;
                }
                mae /= static_cast<double>(g_res.dosages.size());
                double gpu_core = g_res.ms_hmm + g_res.ms_project;
                std::printf("[selftest 2] Diploid K=64 (4096 pairs, BF16 fwd): max|diff|=%.3e, MAE=%.3e | GPU core=%.1f ms vs 1T-CPU=%.1f ms (%.1fx)\n",
                            max_diff, mae, gpu_core, c_res.ms_total, c_res.ms_total / std::max(0.1, gpu_core));
                if (max_diff > 5e-3 || mae > 1e-4) throw std::runtime_error("Diploid GPU vs CPU oracle mismatch!");
            }
            std::printf("[selftest] ALL PASSED!\n");
            return 0;
        }

        if (args.cmd == "bench-all") {
            std::string ddir = args.get("data-dir", "data");
            std::string odir = args.get("out-dir", "results");

            RefPanel ref = load_ref_panel_bin(ddir + "/chr22_ref.igref");
            TargetCohort truth = load_target_bin(ddir + "/chr22_truth.igtgt");
            TargetCohort arr_ph = load_target_bin(ddir + "/chr22_array_phased.igtgt");
            TargetCohort arr_un = load_target_bin(ddir + "/chr22_array_unphased.igtgt");
            TargetCohort lcwgs = load_target_bin(ddir + "/chr22_lcwgs_1x.igtgt");

            // Warm up CUDA context so timing reflects steady-state GPU runtime
            cudaFree(nullptr);

            std::ofstream tsv_maf(odir + "/bench_maf_r2.tsv");
            std::ofstream tsv_sp(odir + "/bench_superpop_r2.tsv");
            std::ofstream tsv_spd(odir + "/bench_speed.tsv");
            tsv_maf << "mode\tmaf_bin\tn_sites\tagg_r2\tmean_site_r2\tconcordance\n";
            tsv_sp << "mode\tsuperpop\tagg_r2\n";
            tsv_spd << "mode\tn_samples\tn_sites\tgpu_select_ms\tgpu_hmm_ms\tgpu_proj_ms\tgpu_total_ms\tcpu_1t_est_ms\tcpu_8t_est_ms\tspeedup_1t\tspeedup_8t\tser_pct\n";

            auto write_ev = [&](const std::string& tag, const EvalSummary& ev) {
                for (const auto& r : ev.maf_bins) {
                    tsv_maf << tag << "\t" << r.label << "\t" << r.n_sites << "\t"
                            << r.agg_r2 << "\t" << r.mean_site_r2 << "\t" << r.concordance << "\n";
                }
                tsv_maf << tag << "\tALL\t" << ev.n_eval_sites << "\t"
                        << ev.overall_agg_r2 << "\t" << ev.overall_mean_site_r2 << "\t" << ev.overall_concordance << "\n";
                for (const auto& kv : ev.sp_r2) {
                    tsv_sp << tag << "\t" << kv.first << "\t" << kv.second << "\n";
                }
            };

            const int N = truth.n_samples;
            const int M = ref.n_sites;

            // ---- 1. Phased Array: PBWT K=512 ----
            {
                ImputeParams p;
                p.K = 512; p.Ne = 20000.0; p.err = 0.001; p.win_core = 1024; p.win_pad = 128; p.batch_size = 32;
                auto res = run_haploid_gpu(ref, arr_ph, p);
                auto ev = evaluate_imputation(ref, truth, res.dosages, nullptr, &arr_ph, true);
                print_eval_summary("1) Phased Array GPU — PBWT K=512", ev);
                write_ev("phased_pbwt_512", ev);

                // Measure honest CPU oracle on 8 samples (1-thread & 8-thread) and scale to 200 samples
                auto wins = build_marker_windows(arr_ph.n_typed, p.win_core, p.win_pad);
                BidirectionalPBWT pbwt; pbwt.build(ref, arr_ph.typed_to_ref);
                auto sel = select_pbwt_haploid(ref, arr_ph, wins, pbwt, p.K);
                auto c1 = run_haploid_cpu_oracle(ref, arr_ph, wins, sel, p, 8, 1);
                auto c8 = run_haploid_cpu_oracle(ref, arr_ph, wins, sel, p, 16, 8);
                double cpu1_all = c1.ms_total * (static_cast<double>(N) / 8.0);
                double cpu8_all = c8.ms_total * (static_cast<double>(N) / 16.0);
                double gpu_core = res.ms_hmm + res.ms_project;
                std::printf("  [timing] GPU core=%.1f ms (total=%.1f ms) | 1T-CPU=%.1f s (%.1fx) | 8T-CPU=%.1f s (%.1fx)\n",
                            gpu_core, res.ms_total, cpu1_all * 1e-3, cpu1_all / gpu_core,
                            cpu8_all * 1e-3, cpu8_all / gpu_core);
                tsv_spd << "phased_pbwt_512\t" << N << "\t" << M << "\t"
                        << res.ms_select << "\t" << res.ms_hmm << "\t" << res.ms_project << "\t" << res.ms_total << "\t"
                        << cpu1_all << "\t" << cpu8_all << "\t" << (cpu1_all / gpu_core) << "\t" << (cpu8_all / gpu_core) << "\t-1\n";
            }

            // ---- 2. Phased Array: Exact Full-Panel K=H (4,608 haps, ZERO PBWT approximation!) ----
            {
                ImputeParams p;
                p.K = ref.n_haps; p.Ne = 20000.0; p.err = 0.001; p.win_core = 1024; p.win_pad = 128; p.batch_size = 16;
                auto res = run_haploid_gpu(ref, arr_ph, p);
                auto ev = evaluate_imputation(ref, truth, res.dosages, nullptr, &arr_ph, true);
                print_eval_summary("2) Phased Array GPU — Exact Full-Panel K=" + std::to_string(ref.n_haps), ev);
                write_ev("phased_full_4608", ev);

                // Measure CPU oracle on 2 samples (1T) & 8 samples (8T)
                auto wins = build_marker_windows(arr_ph.n_typed, p.win_core, p.win_pad);
                std::vector<uint16_t> sel_full(static_cast<size_t>(16) * wins.size() * ref.n_haps);
                for (size_t i = 0; i < 16 * wins.size(); ++i)
                    for (int k = 0; k < ref.n_haps; ++k) sel_full[i * ref.n_haps + k] = static_cast<uint16_t>(k);
                auto c1 = run_haploid_cpu_oracle(ref, arr_ph, wins, sel_full, p, 2, 1);
                auto c8 = run_haploid_cpu_oracle(ref, arr_ph, wins, sel_full, p, 8, 8);
                double cpu1_all = c1.ms_total * (static_cast<double>(N) / 2.0);
                double cpu8_all = c8.ms_total * (static_cast<double>(N) / 8.0);
                double gpu_core = res.ms_hmm + res.ms_project;
                std::printf("  [timing] GPU core=%.1f ms (total=%.1f ms) | 1T-CPU=%.1f s (%.1fx) | 8T-CPU=%.1f s (%.1fx)\n",
                            gpu_core, res.ms_total, cpu1_all * 1e-3, cpu1_all / gpu_core,
                            cpu8_all * 1e-3, cpu8_all / gpu_core);
                tsv_spd << "phased_full_4608\t" << N << "\t" << M << "\t"
                        << res.ms_select << "\t" << res.ms_hmm << "\t" << res.ms_project << "\t" << res.ms_total << "\t"
                        << cpu1_all << "\t" << cpu8_all << "\t" << (cpu1_all / gpu_core) << "\t" << (cpu8_all / gpu_core) << "\t-1\n";
            }

            // ---- 3. Unphased Diploid Array Imputation & Phasing (2-Pass PBWT-Refined Exact 64x64 HMM) ----
            {
                ImputeParams p;
                p.K = 64; p.Ne = 20000.0; p.err = 0.001; p.win_core = 1024; p.win_pad = 128;
                p.batch_size = 72; p.refine_iters = 2; p.do_phase = true;
                auto res = run_diploid_gpu(ref, arr_un, p);
                auto ev = evaluate_imputation(ref, truth, res.dosages, &res.phased_typed, &arr_un, true);
                print_eval_summary("3) Unphased Diploid Array GPU — 2-Pass PBWT-Refined 64x64 HMM & Phasing", ev);
                write_ev("diploid_array_64", ev);

                // Measure honest CPU oracle on 2 samples (1T) & 8 samples (8T) for 2 passes
                auto wins = build_marker_windows(arr_un.n_typed, p.win_core, p.win_pad);
                auto sel = select_diploid_templates(ref, arr_un, wins, 64);
                auto c1 = run_diploid_cpu_oracle(ref, arr_un, wins, sel, p, 2, 1);
                auto c8 = run_diploid_cpu_oracle(ref, arr_un, wins, sel, p, 8, 8);
                double cpu1_all = 2.0 * c1.ms_total * (static_cast<double>(N) / 2.0);
                double cpu8_all = 2.0 * c8.ms_total * (static_cast<double>(N) / 8.0);
                double gpu_core = res.ms_hmm + res.ms_project;
                std::printf("  [timing] GPU core=%.1f ms (total=%.1f ms) | 1T-CPU=%.1f s (%.1fx) | 8T-CPU=%.1f s (%.1fx)\n",
                            gpu_core, res.ms_total, cpu1_all * 1e-3, cpu1_all / gpu_core,
                            cpu8_all * 1e-3, cpu8_all / gpu_core);
                tsv_spd << "diploid_array_64\t" << N << "\t" << M << "\t"
                        << res.ms_select << "\t" << res.ms_hmm << "\t" << res.ms_project << "\t" << res.ms_total << "\t"
                        << cpu1_all << "\t" << cpu8_all << "\t" << (cpu1_all / gpu_core) << "\t" << (cpu8_all / gpu_core) << "\t"
                        << (100.0 * ev.switch_error_rate) << "\n";
            }

            // ---- 4. Raw 1x lcWGS Baseline (No Imputation: HWE prior * GL) ----
            {
                auto raw_dos = compute_raw_gl_dosages(ref, lcwgs);
                auto ev = evaluate_imputation(ref, truth, raw_dos, nullptr, &lcwgs, false);
                print_eval_summary("4) Raw 1x lcWGS Baseline (No Imputation)", ev);
                write_ev("raw_lcwgs_1x", ev);
            }

            // ---- 5. 1x lcWGS / Ancient DNA GPU Imputation (GLIMPSE2 mode: Exact 64x64 Diploid GL HMM) ----
            {
                ImputeParams p;
                p.K = 64; p.Ne = 20000.0; p.err = 0.001; p.win_core = 4096; p.win_pad = 1024; p.batch_size = 40; p.do_phase = false;
                auto res = run_diploid_gpu(ref, lcwgs, p);
                auto ev = evaluate_imputation(ref, truth, res.dosages, nullptr, &lcwgs, false);
                print_eval_summary("5) 1x lcWGS / Ancient DNA GPU — Exact 64x64 Diploid GL HMM", ev);
                write_ev("diploid_lcwgs_1x", ev);

                // Measure honest CPU oracle on 1 sample (1T) & 8 samples (8T)
                auto wins = build_marker_windows(lcwgs.n_typed, p.win_core, p.win_pad);
                auto sel = select_diploid_templates(ref, lcwgs, wins, 64);
                auto c1 = run_diploid_cpu_oracle(ref, lcwgs, wins, sel, p, 1, 1);
                auto c8 = run_diploid_cpu_oracle(ref, lcwgs, wins, sel, p, 8, 8);
                double cpu1_all = c1.ms_total * static_cast<double>(N);
                double cpu8_all = c8.ms_total * (static_cast<double>(N) / 8.0);
                double gpu_core = res.ms_hmm + res.ms_project;
                std::printf("  [timing] GPU core=%.1f ms (total=%.1f ms) | 1T-CPU=%.1f s (%.1fx) | 8T-CPU=%.1f s (%.1fx)\n",
                            gpu_core, res.ms_total, cpu1_all * 1e-3, cpu1_all / gpu_core,
                            cpu8_all * 1e-3, cpu8_all / gpu_core);
                tsv_spd << "diploid_lcwgs_1x\t" << N << "\t" << M << "\t"
                        << res.ms_select << "\t" << res.ms_hmm << "\t" << res.ms_project << "\t" << res.ms_total << "\t"
                        << cpu1_all << "\t" << cpu8_all << "\t" << (cpu1_all / gpu_core) << "\t" << (cpu8_all / gpu_core) << "\t-1\n";
            }

            std::printf("\n[bench-all] Saved TSV summaries to %s/\n", odir.c_str());
            return 0;
        }

        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
