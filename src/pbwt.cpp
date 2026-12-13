#include "pbwt.hpp"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <thread>

namespace imp {

std::vector<MarkerWindow> build_marker_windows(int n_typed, int core_size, int pad) {
    std::vector<MarkerWindow> wins;
    if (n_typed <= 0) return wins;
    int wid = 0;
    for (int cs = 0; cs < n_typed; cs += core_size) {
        int ce = std::min(n_typed, cs + core_size);
        MarkerWindow w;
        w.win_id = wid++;
        w.core_start = cs;
        w.core_end = ce;
        w.ext_start = std::max(0, cs - pad);
        w.ext_end = std::min(n_typed, ce + pad);
        wins.push_back(w);
    }
    return wins;
}

static inline int rank1_bitvec(const uint32_t* bits, const uint16_t* occ1, int r) {
    int w = r >> 5;
    int b = r & 31;
    int cnt = occ1[w];
    if (b > 0) {
        uint32_t mask = (1u << b) - 1u;
        cnt += __builtin_popcount(bits[w] & mask);
    }
    return cnt;
}

static void build_one_direction(const RefPanel& ref,
                                const std::vector<int>& typed_to_ref,
                                bool reverse_dir,
                                std::vector<uint16_t>& a_all,
                                std::vector<uint32_t>& bwt_bits,
                                std::vector<uint16_t>& occ1_all,
                                std::vector<int>& c0_all) {
    const int T = static_cast<int>(typed_to_ref.size());
    const int H = ref.n_haps;
    const int W = (H + 31) / 32;

    a_all.resize(static_cast<size_t>(T) * H);
    bwt_bits.assign(static_cast<size_t>(T) * W, 0u);
    occ1_all.assign(static_cast<size_t>(T) * (W + 1), 0u);
    c0_all.assign(T, 0);

    std::vector<uint16_t> cur_a(H), next_a(H);
    std::iota(cur_a.begin(), cur_a.end(), 0);
    std::vector<uint16_t> buf0(H), buf1(H);

    for (int step = 0; step < T; ++step) {
        int t = reverse_dir ? (T - 1 - step) : step;
        int m = typed_to_ref[t];
        uint16_t* a_dst = a_all.data() + static_cast<size_t>(step) * H;
        uint32_t* bits_dst = bwt_bits.data() + static_cast<size_t>(step) * W;
        uint16_t* occ_dst = occ1_all.data() + static_cast<size_t>(step) * (W + 1);

        int n0 = 0, n1 = 0;
        const uint32_t* ref_row = ref.bits.data() + static_cast<size_t>(m) * ref.words_per_site;
        for (int i = 0; i < H; ++i) {
            uint16_t h = cur_a[i];
            a_dst[i] = h;
            uint32_t al = (ref_row[h >> 5] >> (h & 31)) & 1u;
            if (al) {
                bits_dst[i >> 5] |= (1u << (i & 31));
                buf1[n1++] = h;
            } else {
                buf0[n0++] = h;
            }
        }
        c0_all[step] = n0;
        int running = 0;
        for (int w = 0; w < W; ++w) {
            occ_dst[w] = static_cast<uint16_t>(running);
            running += __builtin_popcount(bits_dst[w]);
        }
        occ_dst[W] = static_cast<uint16_t>(running);

        std::copy(buf0.begin(), buf0.begin() + n0, next_a.begin());
        std::copy(buf1.begin(), buf1.begin() + n1, next_a.begin() + n0);
        cur_a.swap(next_a);
    }
}

void BidirectionalPBWT::build(const RefPanel& ref, const std::vector<int>& typed_to_ref) {
    Timer t0;
    n_typed = static_cast<int>(typed_to_ref.size());
    n_haps = ref.n_haps;
    words_per_site = (n_haps + 31) / 32;
    if (n_haps > 65535) {
        throw std::runtime_error("BidirectionalPBWT currently expects ref.n_haps <= 65535");
    }

    // Build forward and reverse PBWT concurrently on 2 CPU threads
    std::thread th_rev([&]() {
        build_one_direction(ref, typed_to_ref, true, a_rev, bwt_rev_bits, occ1_rev, c0_rev);
    });
    build_one_direction(ref, typed_to_ref, false, a_fwd, bwt_fwd_bits, occ1_fwd, c0_fwd);
    th_rev.join();

    std::printf("[pbwt] Built bidirectional Durbin PBWT index (%d typed sites x %d ref haps) in %.2f ms\n",
                n_typed, n_haps, t0.ms());
}

std::vector<uint16_t> select_pbwt_haploid(const RefPanel& ref,
                                          const TargetCohort& tgt,
                                          const std::vector<MarkerWindow>& windows,
                                          const BidirectionalPBWT& pbwt,
                                          int K,
                                          int n_threads) {
    Timer t0;
    const int n_haps_tgt = tgt.n_samples * 2;
    const int n_win = static_cast<int>(windows.size());
    const int H = ref.n_haps;
    const int T = tgt.n_typed;
    const int W = pbwt.words_per_site;
    K = std::min(K, H);

    std::vector<uint16_t> sel(static_cast<size_t>(n_haps_tgt) * n_win * K, 0);

    // If K == H, just fill 0..H-1 (exact full-panel mode!)
    if (K == H) {
        for (int th = 0; th < n_haps_tgt; ++th) {
            for (int w = 0; w < n_win; ++w) {
                uint16_t* dst = sel.data() + (static_cast<size_t>(th) * n_win + w) * K;
                for (int k = 0; k < H; ++k) dst[k] = static_cast<uint16_t>(k);
            }
        }
        return sel;
    }

    if (n_threads <= 0) n_threads = std::max(1u, std::thread::hardware_concurrency());
    n_threads = std::min(n_threads, std::max(1, n_haps_tgt));

    // Anchor stride inside each window for collecting PBWT neighbors
    const int anchor_step = 8;
    const int half_rad = std::max(8, std::min(32, K / 16));

    auto worker = [&](int tid) {
        std::vector<int> fwd_rank(T);
        std::vector<int> rev_rank(T);
        std::vector<float> score(H, 0.0f);
        std::vector<int> touched;
        touched.reserve(4096);
        std::vector<int> cand_idx;
        cand_idx.reserve(H);

        for (int th = tid; th < n_haps_tgt; th += n_threads) {
            const uint8_t* q = tgt.hap_alleles.data() + static_cast<size_t>(th) * T;

            // 1. Exact forward PBWT FM-index walk across [0, T)
            int r = H / 2;
            for (int t = 0; t < T; ++t) {
                fwd_rank[t] = r;
                const uint32_t* bits = pbwt.bwt_fwd_bits.data() + static_cast<size_t>(t) * W;
                const uint16_t* occ1 = pbwt.occ1_fwd.data() + static_cast<size_t>(t) * (W + 1);
                int r1 = rank1_bitvec(bits, occ1, r);
                int r0 = r - r1;
                uint8_t al = q[t];
                if (al == 0) {
                    r = r0;
                } else if (al == 1) {
                    r = pbwt.c0_fwd[t] + r1;
                } else {
                    // Missing allele: follow majority branch to preserve match
                    r = (pbwt.c0_fwd[t] * 2 >= H) ? r0 : (pbwt.c0_fwd[t] + r1);
                }
            }

            // 2. Exact reverse PBWT FM-index walk across [T-1 .. 0]
            r = H / 2;
            for (int step = 0; step < T; ++step) {
                int t = T - 1 - step;
                rev_rank[t] = r;
                const uint32_t* bits = pbwt.bwt_rev_bits.data() + static_cast<size_t>(step) * W;
                const uint16_t* occ1 = pbwt.occ1_rev.data() + static_cast<size_t>(step) * (W + 1);
                int r1 = rank1_bitvec(bits, occ1, r);
                int r0 = r - r1;
                uint8_t al = q[t];
                if (al == 0) {
                    r = r0;
                } else if (al == 1) {
                    r = pbwt.c0_rev[step] + r1;
                } else {
                    r = (pbwt.c0_rev[step] * 2 >= H) ? r0 : (pbwt.c0_rev[step] + r1);
                }
            }

            // 3. Score PBWT neighbors in each window (forward + reverse anchors)
            for (int w = 0; w < n_win; ++w) {
                const auto& win = windows[w];
                touched.clear();
                for (int t = win.ext_start; t < win.ext_end; t += anchor_step) {
                    // Forward neighbors at t (longest left-context matches ending at t)
                    int rf = fwd_rank[t];
                    const uint16_t* af = pbwt.a_fwd.data() + static_cast<size_t>(t) * H;
                    int lo = std::max(0, rf - half_rad);
                    int hi = std::min(H, rf + half_rad);
                    for (int p = lo; p < hi; ++p) {
                        uint16_t h = af[p];
                        if (score[h] == 0.0f) touched.push_back(h);
                        int dist = std::abs(p - rf);
                        score[h] += 1.0f / (1.0f + 0.25f * dist);
                    }
                    // Reverse neighbors at t (longest right-context matches starting at t)
                    int step = T - 1 - t;
                    int rr = rev_rank[t];
                    const uint16_t* ar = pbwt.a_rev.data() + static_cast<size_t>(step) * H;
                    lo = std::max(0, rr - half_rad);
                    hi = std::min(H, rr + half_rad);
                    for (int p = lo; p < hi; ++p) {
                        uint16_t h = ar[p];
                        if (score[h] == 0.0f) touched.push_back(h);
                        int dist = std::abs(p - rr);
                        score[h] += 1.0f / (1.0f + 0.25f * dist);
                    }
                }

                uint16_t* dst = sel.data() + (static_cast<size_t>(th) * n_win + w) * K;
                if (static_cast<int>(touched.size()) >= K) {
                    std::nth_element(touched.begin(), touched.begin() + K, touched.end(),
                                     [&](int a, int b) { return score[a] > score[b]; });
                    for (int k = 0; k < K; ++k) dst[k] = static_cast<uint16_t>(touched[k]);
                } else {
                    int filled = 0;
                    for (int h : touched) dst[filled++] = static_cast<uint16_t>(h);
                    // Pad deterministically with strided ref haps if fewer than K touched
                    int stride = std::max(1, H / K);
                    for (int h = 0; h < H && filled < K; h += stride) {
                        if (score[h] == 0.0f) {
                            dst[filled++] = static_cast<uint16_t>(h);
                            score[h] = -1.0f;
                            touched.push_back(h);
                        }
                    }
                    for (int h = 0; h < H && filled < K; ++h) {
                        if (score[h] == 0.0f) {
                            dst[filled++] = static_cast<uint16_t>(h);
                            score[h] = -1.0f;
                            touched.push_back(h);
                        }
                    }
                }
                std::sort(dst, dst + K);
                for (int h : touched) score[h] = 0.0f;
            }
        }
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < n_threads; ++i) threads.emplace_back(worker, i);
    for (auto& th : threads) th.join();

    std::printf("[pbwt] Selected K=%d bidirectional PBWT templates for %d target haps x %d windows in %.2f ms\n",
                K, n_haps_tgt, n_win, t0.ms());
    return sel;
}

std::vector<uint16_t> select_diploid_templates(const RefPanel& ref,
                                               const TargetCohort& tgt,
                                               const std::vector<MarkerWindow>& windows,
                                               int K,
                                               int n_threads) {
    Timer t0;
    const int N = tgt.n_samples;
    const int n_win = static_cast<int>(windows.size());
    const int H = ref.n_haps;
    const int T = tgt.n_typed;
    const int words = ref.words_per_site;
    K = std::min(K, H);

    std::vector<uint16_t> sel(static_cast<size_t>(N) * n_win * K, 0);
    if (K == H) {
        for (int s = 0; s < N; ++s) {
            for (int w = 0; w < n_win; ++w) {
                uint16_t* dst = sel.data() + (static_cast<size_t>(s) * n_win + w) * K;
                for (int k = 0; k < H; ++k) dst[k] = static_cast<uint16_t>(k);
            }
        }
        return sel;
    }

    if (n_threads <= 0) n_threads = std::max(1u, std::thread::hardware_concurrency());
    n_threads = std::min(n_threads, std::max(1, N));

    // Pre-extract ref panel bits at typed sites into contiguous [T * words] for cache speed
    std::vector<uint32_t> typed_bits(static_cast<size_t>(T) * words);
    for (int t = 0; t < T; ++t) {
        int m = tgt.typed_to_ref[t];
        const uint32_t* src = ref.bits.data() + static_cast<size_t>(m) * words;
        std::copy(src, src + words, typed_bits.data() + static_cast<size_t>(t) * words);
    }

    // Divide each extended window into 4 sub-windows so local recombinant segments
    // on BOTH chromosomes (h1 and complementary h2) enter the K template pool.
    constexpr int N_SUB = 4;

    auto worker = [&](int tid) {
        std::vector<float> sc1(H), sc2(H);
        std::vector<int> idx(H);
        std::vector<uint8_t> chosen(H, 0);
        std::vector<int> picked;
        picked.reserve(K * 2);

        // Precompute per-site log compatibility deltas for one sample
        std::vector<float> delta(T, 0.0f);
        std::vector<float> p0_arr(T, 0.0f), p1_arr(T, 0.0f), p2_arr(T, 0.0f);

        for (int s = tid; s < N; s += n_threads) {
            // Prepare site scores for sample s
            if (tgt.has_gl) {
                const float* gl = tgt.gl.data() + static_cast<size_t>(s) * T * 3;
                for (int t = 0; t < T; ++t) {
                    float l0 = gl[3 * t + 0], l1 = gl[3 * t + 1], l2 = gl[3 * t + 2];
                    // Skip uninformative zero-coverage sites (1, 1, 1)
                    if (l0 == l1 && l1 == l2) {
                        delta[t] = 0.0f;
                        p0_arr[t] = p1_arr[t] = p2_arr[t] = 0.0f;
                        continue;
                    }
                    float inv = 1.0f / (l0 + l1 + l2 + 1e-12f);
                    float p0 = l0 * inv, p1 = l1 * inv, p2 = l2 * inv;
                    p0_arr[t] = p0; p1_arr[t] = p1; p2_arr[t] = p2;
                    float w0 = std::log(p0 + 0.5f * p1 + 0.01f);
                    float w1 = std::log(p2 + 0.5f * p1 + 0.01f);
                    delta[t] = w1 - w0; // positive favors ALT=1, negative favors REF=0
                }
            } else {
                const uint8_t* g = tgt.geno.data() + static_cast<size_t>(s) * T;
                for (int t = 0; t < T; ++t) {
                    uint8_t gv = g[t];
                    if (gv == 0) {
                        p0_arr[t] = 1.0f; p1_arr[t] = 0.0f; p2_arr[t] = 0.0f;
                        delta[t] = -4.0f;
                    } else if (gv == 2) {
                        p0_arr[t] = 0.0f; p1_arr[t] = 0.0f; p2_arr[t] = 1.0f;
                        delta[t] = +4.0f;
                    } else if (gv == 1) {
                        p0_arr[t] = 0.0f; p1_arr[t] = 1.0f; p2_arr[t] = 0.0f;
                        delta[t] = 0.0f;
                    } else {
                        p0_arr[t] = p1_arr[t] = p2_arr[t] = 0.0f;
                        delta[t] = 0.0f;
                    }
                }
            }

            for (int w = 0; w < n_win; ++w) {
                const auto& win = windows[w];
                const int len = win.ext_end - win.ext_start;
                picked.clear();

                // Budget per sub-window: K / (2 * N_SUB) primary + K / (2 * N_SUB) complementary
                int per_sub_1 = std::max(2, K / (2 * N_SUB));
                int per_sub_2 = std::max(2, K / (2 * N_SUB));
                int step_t = (len > 2500) ? 2 : 1;

                for (int sub = 0; sub < N_SUB; ++sub) {
                    int t0_s = win.ext_start + (len * sub) / N_SUB;
                    int t1_s = win.ext_start + (len * (sub + 1)) / N_SUB;
                    if (t1_s <= t0_s) continue;

                    // Stage 1: Single-haplotype compatibility score across sub-window
                    std::fill(sc1.begin(), sc1.end(), 0.0f);
                    for (int t = t0_s; t < t1_s; t += step_t) {
                        float d = delta[t];
                        if (d == 0.0f) continue;
                        const uint32_t* row = typed_bits.data() + static_cast<size_t>(t) * words;
                        for (int wi = 0; wi < words; ++wi) {
                            uint32_t bits = row[wi];
                            int base = wi << 5;
                            while (bits) {
                                int b = __builtin_ctz(bits);
                                sc1[base + b] += d;
                                bits &= (bits - 1u);
                            }
                        }
                    }

                    // Find top `per_sub_1` primary haplotypes
                    std::iota(idx.begin(), idx.end(), 0);
                    int take1 = std::min(per_sub_1 + 4, H);
                    std::nth_element(idx.begin(), idx.begin() + take1, idx.end(),
                                     [&](int a, int b) { return sc1[a] > sc1[b]; });
                    std::sort(idx.begin(), idx.begin() + take1,
                              [&](int a, int b) { return sc1[a] > sc1[b]; });

                    int h1_best = idx[0];
                    int added = 0;
                    for (int i = 0; i < take1 && added < per_sub_1; ++i) {
                        int h = idx[i];
                        if (!chosen[h]) {
                            chosen[h] = 1;
                            picked.push_back(h);
                            ++added;
                        }
                    }

                    // Stage 2: Complementary diploid pair score conditioning on h1_best!
                    // At het sites where h1_best has 0, rewards h2=1; where h1_best has 1, rewards h2=0!
                    std::fill(sc2.begin(), sc2.end(), 0.0f);
                    const int w_h1 = h1_best >> 5;
                    const int b_h1 = h1_best & 31;
                    for (int t = t0_s; t < t1_s; t += step_t) {
                        float p0 = p0_arr[t], p1 = p1_arr[t], p2 = p2_arr[t];
                        if (p0 + p1 + p2 == 0.0f) continue;
                        const uint32_t* row = typed_bits.data() + static_cast<size_t>(t) * words;
                        uint32_t a1 = (row[w_h1] >> b_h1) & 1u;
                        // Expected diploid likelihood for h2=0 vs h2=1 given h1=a1
                        float l_h2_0 = (a1 == 0) ? p0 : p1;
                        float l_h2_1 = (a1 == 0) ? p1 : p2;
                        float d2 = std::log(l_h2_1 + 0.01f) - std::log(l_h2_0 + 0.01f);
                        if (std::fabs(d2) < 1e-4f) continue;
                        for (int wi = 0; wi < words; ++wi) {
                            uint32_t bits = row[wi];
                            int base = wi << 5;
                            while (bits) {
                                int b = __builtin_ctz(bits);
                                sc2[base + b] += d2;
                                bits &= (bits - 1u);
                            }
                        }
                    }

                    std::iota(idx.begin(), idx.end(), 0);
                    int take2 = std::min(per_sub_2 + 8, H);
                    std::nth_element(idx.begin(), idx.begin() + take2, idx.end(),
                                     [&](int a, int b) { return sc2[a] > sc2[b]; });
                    std::sort(idx.begin(), idx.begin() + take2,
                              [&](int a, int b) { return sc2[a] > sc2[b]; });
                    added = 0;
                    for (int i = 0; i < take2 && added < per_sub_2; ++i) {
                        int h = idx[i];
                        if (!chosen[h]) {
                            chosen[h] = 1;
                            picked.push_back(h);
                            ++added;
                        }
                    }
                }

                // Fill any remaining slots up to K using full-window sc1 + sc2 sum
                if (static_cast<int>(picked.size()) < K) {
                    std::iota(idx.begin(), idx.end(), 0);
                    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                        return (sc1[a] + sc2[a]) > (sc1[b] + sc2[b]);
                    });
                    for (int i = 0; i < H && static_cast<int>(picked.size()) < K; ++i) {
                        if (!chosen[idx[i]]) {
                            chosen[idx[i]] = 1;
                            picked.push_back(idx[i]);
                        }
                    }
                }

                uint16_t* dst = sel.data() + (static_cast<size_t>(s) * n_win + w) * K;
                for (int k = 0; k < K; ++k) dst[k] = static_cast<uint16_t>(picked[k]);
                std::sort(dst, dst + K);
                for (int h : picked) chosen[h] = 0;
            }
        }
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < n_threads; ++i) threads.emplace_back(worker, i);
    for (auto& th : threads) th.join();

    std::printf("[sel-diploid] Selected K=%d complementary diploid templates for %d samples x %d windows in %.2f ms\n",
                K, N, n_win, t0.ms());
    return sel;
}

std::vector<uint16_t> select_pbwt_diploid_from_phased(const RefPanel& ref,
                                                      const std::vector<uint8_t>& phased_typed,
                                                      int n_samples,
                                                      int n_typed,
                                                      const std::vector<MarkerWindow>& windows,
                                                      const BidirectionalPBWT& pbwt,
                                                      int K,
                                                      int n_threads) {
    Timer t0;
    TargetCohort tmp;
    tmp.n_samples = n_samples;
    tmp.n_typed = n_typed;
    tmp.is_phased = true;
    tmp.hap_alleles = phased_typed;

    // Request K/2 + 6 top PBWT matches per haplotype so ALL entries are top-scoring!
    int K_hap = std::min(ref.n_haps, K / 2 + 6);
    auto sel_h = select_pbwt_haploid(ref, tmp, windows, pbwt, K_hap, n_threads);
    const int n_win = static_cast<int>(windows.size());
    const int H = ref.n_haps;

    std::vector<uint16_t> out(static_cast<size_t>(n_samples) * n_win * K, 0);
    std::vector<uint8_t> seen(H, 0);
    std::vector<uint16_t> picked;
    picked.reserve(K);

    for (int s = 0; s < n_samples; ++s) {
        for (int w = 0; w < n_win; ++w) {
            const uint16_t* s0 = sel_h.data() + (static_cast<size_t>(2 * s) * n_win + w) * K_hap;
            const uint16_t* s1 = sel_h.data() + (static_cast<size_t>(2 * s + 1) * n_win + w) * K_hap;
            picked.clear();
            int i0 = 0, i1 = 0;
            // Alternate picking from hap0 and hap1 so both parental haplotypes get equal representation
            while (static_cast<int>(picked.size()) < K && (i0 < K_hap || i1 < K_hap)) {
                while (i0 < K_hap && seen[s0[i0]]) ++i0;
                if (i0 < K_hap && static_cast<int>(picked.size()) < K) {
                    seen[s0[i0]] = 1;
                    picked.push_back(s0[i0++]);
                }
                while (i1 < K_hap && seen[s1[i1]]) ++i1;
                if (i1 < K_hap && static_cast<int>(picked.size()) < K) {
                    seen[s1[i1]] = 1;
                    picked.push_back(s1[i1++]);
                }
            }
            for (int h = 0; h < H && static_cast<int>(picked.size()) < K; ++h) {
                if (!seen[h]) { seen[h] = 1; picked.push_back(static_cast<uint16_t>(h)); }
            }
            uint16_t* dst = out.data() + (static_cast<size_t>(s) * n_win + w) * K;
            std::copy(picked.begin(), picked.end(), dst);
            std::sort(dst, dst + K);
            for (uint16_t h : picked) seen[h] = 0;
        }
    }
    std::printf("[pbwt-refine] Merged K=%d bidirectional PBWT diploid templates for %d samples x %d windows in %.2f ms\n",
                K, n_samples, n_win, t0.ms());
    return out;
}

} // namespace imp
