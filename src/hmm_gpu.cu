#include "hmm_gpu.cuh"
#include "common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace imp {

// ---------------------------------------------------------------------------
// Precomputed site-to-typed linear genetic-map bridge for projection
// ---------------------------------------------------------------------------
struct SiteBridge {
    int ref_m = 0;      // reference site index in [0, M_ref)
    int tL_loc = 0;     // local index inside window's [core_start, min(T, core_end+1))
    int tR_loc = 0;     // local index inside window's [core_start, min(T, core_end+1))
    float lam = 0.0f;   // interpolation weight for tR_loc in [0, 1]
};

static std::vector<std::vector<SiteBridge>> build_window_bridges(
    const RefPanel& ref,
    const TargetCohort& tgt,
    const std::vector<MarkerWindow>& windows) {
    const int M = ref.n_sites;
    const int T = tgt.n_typed;
    const int n_win = static_cast<int>(windows.size());

    // Map each typed marker t to its unique owning window w
    std::vector<int> typed_to_win(T, 0);
    for (int w = 0; w < n_win; ++w) {
        for (int t = windows[w].core_start; t < windows[w].core_end; ++t) {
            typed_to_win[t] = w;
        }
    }

    std::vector<std::vector<SiteBridge>> per_win(n_win);
    int cur_t = 0;
    for (int m = 0; m < M; ++m) {
        while (cur_t + 1 < T && tgt.typed_to_ref[cur_t + 1] <= m) ++cur_t;
        int tL = cur_t;
        int tR = cur_t;
        float lam = 0.0f;
        if (m < tgt.typed_to_ref[0]) {
            tL = 0; tR = 0; lam = 0.0f;
        } else if (m >= tgt.typed_to_ref[T - 1]) {
            tL = T - 1; tR = T - 1; lam = 0.0f;
        } else if (m == tgt.typed_to_ref[cur_t]) {
            tL = cur_t; tR = cur_t; lam = 0.0f;
        } else {
            tL = cur_t;
            tR = cur_t + 1;
            int mL = tgt.typed_to_ref[tL];
            int mR = tgt.typed_to_ref[tR];
            double dcm = ref.sites[mR].gpos_cm - ref.sites[mL].gpos_cm;
            if (dcm > 1e-9) {
                lam = static_cast<float>((ref.sites[m].gpos_cm - ref.sites[mL].gpos_cm) / dcm);
            } else {
                double dbp = static_cast<double>(ref.sites[mR].pos - ref.sites[mL].pos);
                lam = (dbp > 0.0)
                          ? static_cast<float>((ref.sites[m].pos - ref.sites[mL].pos) / dbp)
                          : 0.5f;
            }
            lam = std::max(0.0f, std::min(1.0f, lam));
        }
        int w = typed_to_win[tL];
        SiteBridge sb;
        sb.ref_m = m;
        sb.tL_loc = tL - windows[w].core_start;
        sb.tR_loc = tR - windows[w].core_start;
        sb.lam = lam;
        per_win[w].push_back(sb);
    }
    return per_win;
}

// Compute Li-Stephens stay probability s[t] and jump-per-template u[t] for t = 0..T-1
// (transition from t-1 to t; index 0 is unused)
static void build_ls_transitions(const RefPanel& ref,
                                 const TargetCohort& tgt,
                                 double Ne,
                                 int K,
                                 std::vector<float>& s_arr,
                                 std::vector<float>& u_arr) {
    const int T = tgt.n_typed;
    const double H_panel = static_cast<double>(std::max(1, ref.n_haps));
    s_arr.assign(T, 1.0f);
    u_arr.assign(T, 0.0f);
    for (int t = 1; t < T; ++t) {
        int m0 = tgt.typed_to_ref[t - 1];
        int m1 = tgt.typed_to_ref[t];
        double d_cm = std::max(1e-5, ref.sites[m1].gpos_cm - ref.sites[m0].gpos_cm);
        double rho = 4.0 * Ne * (d_cm * 0.01) / H_panel;
        double s = std::exp(-rho);
        s = std::max(1e-6, std::min(1.0 - 1e-7, s));
        s_arr[t] = static_cast<float>(s);
        u_arr[t] = static_cast<float>((1.0 - s) / static_cast<double>(K));
    }
}

std::vector<float> compute_info_r2(const std::vector<float>& dosages, int n_samples, int n_sites) {
    std::vector<float> info(n_sites, 0.0f);
    if (n_samples <= 1) return info;
    const double invN = 1.0 / static_cast<double>(n_samples);
    for (int m = 0; m < n_sites; ++m) {
        double sum = 0.0, sum2 = 0.0;
        for (int s = 0; s < n_samples; ++s) {
            double d = dosages[static_cast<size_t>(s) * n_sites + m];
            sum += d;
            sum2 += d * d;
        }
        double mean = sum * invN;
        double p = 0.5 * mean;
        double var_exp = 2.0 * p * (1.0 - p);
        double var_obs = std::max(0.0, sum2 * invN - mean * mean);
        double r2 = (var_exp > 1e-8) ? std::min(1.0, var_obs / var_exp) : 1.0;
        info[m] = static_cast<float>(r2);
    }
    return info;
}

// ---------------------------------------------------------------------------
// CUDA Device Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float block_sum_256(float v, float* s_red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wv += __shfl_down_sync(0xffffffffu, wv, off);
        }
        if (lane == 0) s_red[0] = wv;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float row_sum_4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

// ---------------------------------------------------------------------------
// KERNEL 1: Haploid Li-Stephens Forward-Backward (Minimac4 / Beagle5 mode)
// 1 block (256 threads) per target haplotype in batch, for one window w.
// Supports arbitrary K (including PBWT K=256/512 AND full-panel K=4608!).
// Dynamic shared memory layout:
//   float s_state[K] + float s_red[8] + uint16_t s_sel[K]
// ---------------------------------------------------------------------------
__global__ void haploid_fb_window_kernel(
    const uint32_t* __restrict__ d_ref_bits,
    const int* __restrict__ d_typed_to_ref,
    const uint8_t* __restrict__ d_tgt_haps, // [n_haps_tgt * T]
    const uint16_t* __restrict__ d_sel,     // [batch_haps * K] for this window
    const float* __restrict__ d_s_arr,      // [T]
    const float* __restrict__ d_u_arr,      // [T]
    float* __restrict__ d_fwd,              // [batch_haps * L * K]
    float* __restrict__ d_post,             // [batch_haps * out_len * K]
    int words_per_site,
    int T,
    int K,
    int hap_offset,
    int ext_start,
    int ext_end,
    int core_start,
    int out_end,
    float err) {
    extern __shared__ char smem_raw[];
    float* s_state = reinterpret_cast<float*>(smem_raw);
    float* s_red = s_state + K;
    uint16_t* s_sel = reinterpret_cast<uint16_t*>(s_red + 8);

    const int bh = blockIdx.x;
    const int th_global = hap_offset + bh;
    const int tid = threadIdx.x;
    const int L = ext_end - ext_start;
    const int out_len = out_end - core_start;
    const float invK = 1.0f / static_cast<float>(K);
    const float one_m_err = 1.0f - err;

    // Load template indices into shared memory once
    const uint16_t* sel_row = d_sel + static_cast<size_t>(bh) * K;
    for (int k = tid; k < K; k += blockDim.x) {
        s_sel[k] = sel_row[k];
    }
    __syncthreads();

    const uint8_t* q_row = d_tgt_haps + static_cast<size_t>(th_global) * T;
    float* fwd_base = d_fwd + static_cast<size_t>(bh) * L * K;
    float* post_base = d_post + static_cast<size_t>(bh) * out_len * K;

    // ---- Forward Pass ----
    for (int t = ext_start; t < ext_end; ++t) {
        int loc = t - ext_start;
        uint8_t q = q_row[t];
        const uint32_t* ref_row = d_ref_bits + static_cast<size_t>(d_typed_to_ref[t]) * words_per_site;
        float s_t = (t == ext_start) ? 0.0f : d_s_arr[t];
        float u_t = (t == ext_start) ? invK : d_u_arr[t];

        float sum = 0.0f;
        for (int k = tid; k < K; k += blockDim.x) {
            float v = (t == ext_start) ? invK : (s_t * s_state[k] + u_t);
            if (q <= 1u) {
                uint16_t rh = s_sel[k];
                uint8_t ra = static_cast<uint8_t>((ref_row[rh >> 5] >> (rh & 31)) & 1u);
                v *= (ra == q) ? one_m_err : err;
            }
            s_state[k] = v;
            sum += v;
        }
        float Z = block_sum_256(sum, s_red);
        float invZ = 1.0f / fmaxf(Z, 1e-30f);
        float* fwd_dst = fwd_base + static_cast<size_t>(loc) * K;
        for (int k = tid; k < K; k += blockDim.x) {
            float norm_v = s_state[k] * invZ;
            s_state[k] = norm_v;
            fwd_dst[k] = norm_v;
        }
        __syncthreads();
    }

    // ---- Backward Pass ----
    for (int k = tid; k < K; k += blockDim.x) {
        s_state[k] = invK;
    }
    __syncthreads();

    for (int t = ext_end - 1; t >= ext_start; --t) {
        int loc = t - ext_start;
        // Emit normalized posterior for core + 1 bridge marker
        if (t >= core_start && t < out_end) {
            const float* fwd_src = fwd_base + static_cast<size_t>(loc) * K;
            float psum = 0.0f;
            for (int k = tid; k < K; k += blockDim.x) {
                psum += fwd_src[k] * s_state[k];
            }
            float Zp = block_sum_256(psum, s_red);
            float invZp = 1.0f / fmaxf(Zp, 1e-30f);
            float* post_dst = post_base + static_cast<size_t>(t - core_start) * K;
            for (int k = tid; k < K; k += blockDim.x) {
                post_dst[k] = (fwd_src[k] * s_state[k]) * invZp;
            }
        }

        if (t > ext_start) {
            uint8_t q = q_row[t];
            const uint32_t* ref_row = d_ref_bits + static_cast<size_t>(d_typed_to_ref[t]) * words_per_site;
            float s_t = d_s_arr[t];
            float u_t = d_u_arr[t];

            float vsum = 0.0f;
            for (int k = tid; k < K; k += blockDim.x) {
                float eb = s_state[k];
                if (q <= 1u) {
                    uint16_t rh = s_sel[k];
                    uint8_t ra = static_cast<uint8_t>((ref_row[rh >> 5] >> (rh & 31)) & 1u);
                    eb *= (ra == q) ? one_m_err : err;
                }
                s_state[k] = eb;
                vsum += eb;
            }
            float S = block_sum_256(vsum, s_red);
            float invS = 1.0f / fmaxf(S, 1e-30f);
            // Exact auto-normalized backward update: sum_k (s_t * (v_k/S) + u_t) = 1.0!
            for (int k = tid; k < K; k += blockDim.x) {
                s_state[k] = s_t * (s_state[k] * invS) + u_t;
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL 2: Shared-Memory Bit-Packed Dosage Projection (Haploid & Diploid Array!)
// 1 block (256 threads = 8 warps) per ref site in the window.
// Loads the entire bitvector for ref site m (~576 B for 1000G) into shared memory ONCE,
// then all 8 warps stream through the batch haplotypes/samples at peak L1/SMEM speed!
//   scale = 1.0f for haploid (outputs allele prob in [0,1] per hap)
//   scale = 2.0f for diploid marginal R(k) (outputs diploid dosage in [0,2] per sample)
// ---------------------------------------------------------------------------
__global__ void project_window_dosages_kernel(
    const uint32_t* __restrict__ d_ref_bits,
    const SiteBridge* __restrict__ d_bridges, // [n_sites_win]
    const uint16_t* __restrict__ d_sel,       // [batch_n * K]
    const float* __restrict__ d_post,         // [batch_n * out_len * K]
    float* __restrict__ d_out,                // [batch_n * M_ref]
    int words_per_site,
    int M_ref,
    int out_len,
    int K,
    int batch_n,
    int n_sites_win,
    float scale) {
    extern __shared__ uint32_t s_bits[];
    const int bidx = blockIdx.x;
    if (bidx >= n_sites_win) return;

    const SiteBridge sb = d_bridges[bidx];
    const uint32_t* ref_row = d_ref_bits + static_cast<size_t>(sb.ref_m) * words_per_site;

    for (int w = threadIdx.x; w < words_per_site; w += blockDim.x) {
        s_bits[w] = ref_row[w];
    }
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float lam = sb.lam;
    const float one_m_lam = 1.0f - lam;
    const bool same_t = (sb.tL_loc == sb.tR_loc);

    for (int b = wid; b < batch_n; b += 8) {
        const uint16_t* sel_row = d_sel + static_cast<size_t>(b) * K;
        const float* pL = d_post + (static_cast<size_t>(b) * out_len + sb.tL_loc) * K;
        const float* pR = d_post + (static_cast<size_t>(b) * out_len + sb.tR_loc) * K;

        float acc = 0.0f;
        for (int k = lane; k < K; k += 32) {
            uint16_t rh = sel_row[k];
            uint32_t bit = (s_bits[rh >> 5] >> (rh & 31)) & 1u;
            if (bit) {
                float w = same_t ? pL[k] : (one_m_lam * pL[k] + lam * pR[k]);
                acc += w;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            d_out[static_cast<size_t>(b) * M_ref + sb.ref_m] = acc * scale;
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL 3: Exact O(K^2) Symmetric Diploid Li-Stephens Forward-Backward HMM (K = 64)
// Handles BOTH Unphased Array (0/1/2) AND 1x lcWGS / Ancient DNA (GL likelihoods),
// plus exact Rao-Blackwellized Conditional-Posterior Haplotype Phasing!
// 1 block (256 threads) per diploid sample in batch; 16 KB shared memory for 64x64 matrix!
// ---------------------------------------------------------------------------
constexpr int DIP_K = 64;
constexpr int DIP_K2 = DIP_K * DIP_K; // 4096

__global__ void diploid_fb_window_kernel(
    const uint32_t* __restrict__ d_ref_bits,
    const int* __restrict__ d_typed_to_ref,
    const uint8_t* __restrict__ d_geno,    // [N * T] if !has_gl
    const float* __restrict__ d_gl,        // [N * T * 3] if has_gl
    const uint16_t* __restrict__ d_sel,    // [batch_n * 64]
    const float* __restrict__ d_s_arr,     // [T]
    const float* __restrict__ d_u_arr,     // [T]
    uint32_t* __restrict__ d_fwd,          // [batch_n * L * 2048] packed BF16 pairs (exact FP32 exponent range, 2x bandwidth!)
    float* __restrict__ d_post_marg,       // [batch_n * out_len * 64] (if !direct_out)
    float* __restrict__ d_direct_dosage,   // [batch_n * M_ref] (if direct_out)
    uint8_t* __restrict__ d_phase_win,     // [batch_n * phase_len * 2] (if do_phase)
    int words_per_site,
    int M_ref,
    int T,
    int sample_offset,
    int ext_start,
    int ext_end,
    int core_start,
    int out_end,
    bool has_gl,
    bool direct_out,
    bool do_phase,
    float err) {
    __shared__ float s_A[DIP_K2];
    __shared__ float s_row[DIP_K];
    __shared__ uint16_t s_sel[DIP_K];
    __shared__ uint8_t s_al[DIP_K];
    __shared__ float s_red[32];
    __shared__ int s_red_idx[8];
    __shared__ int s_cur_a;
    __shared__ int s_cur_b;

    const int bs = blockIdx.x;
    const int s_global = sample_offset + bs;
    const int tid = threadIdx.x;
    const int a = tid >> 2;        // row 0..63
    const int c0 = (tid & 3) << 4; // col offset 0, 16, 32, 48
    const int lane4 = tid & 3;
    const int L = ext_end - ext_start;
    const int out_len = out_end - core_start;
    const int phase_len = out_end - ext_start;

    if (tid < DIP_K) {
        s_sel[tid] = d_sel[bs * DIP_K + tid];
    }
    __syncthreads();

    const float invK2 = 1.0f / static_cast<float>(DIP_K2);
    const float om = 1.0f - err;
    const float arr_hom_match = om * om;
    const float arr_hom_het = err * om;
    const float arr_hom_mis = err * err;
    const float arr_het_match = om * om + err * err;
    const float arr_het_mis = 2.0f * err * om;

    uint32_t* fwd_base = d_fwd + static_cast<size_t>(bs) * L * (DIP_K2 / 2);

    // ---- Forward Pass ----
    for (int t = ext_start; t < ext_end; ++t) {
        int loc = t - ext_start;
        const uint32_t* ref_row = d_ref_bits + static_cast<size_t>(d_typed_to_ref[t]) * words_per_site;
        if (tid < DIP_K) {
            uint16_t rh = s_sel[tid];
            s_al[tid] = static_cast<uint8_t>((ref_row[rh >> 5] >> (rh & 31)) & 1u);
        }
        __syncthreads();

        float e0 = 1.0f, e1 = 1.0f, e2 = 1.0f;
        if (has_gl) {
            size_t off = (static_cast<size_t>(s_global) * T + t) * 3;
            e0 = fmaxf(d_gl[off + 0], 1e-6f);
            e1 = fmaxf(d_gl[off + 1], 1e-6f);
            e2 = fmaxf(d_gl[off + 2], 1e-6f);
        } else {
            uint8_t g = d_geno[static_cast<size_t>(s_global) * T + t];
            if (g == 0u) {
                e0 = arr_hom_match; e1 = arr_hom_het; e2 = arr_hom_mis;
            } else if (g == 1u) {
                e0 = arr_het_mis; e1 = arr_het_match; e2 = arr_het_mis;
            } else if (g == 2u) {
                e0 = arr_hom_mis; e1 = arr_hom_het; e2 = arr_hom_match;
            }
        }

        const uint8_t xa = s_al[a];
        float s_t = (t == ext_start) ? 0.0f : d_s_arr[t];
        float u_t = (t == ext_start) ? 0.0f : d_u_arr[t];
        float s2 = s_t * s_t;
        float su = s_t * u_t;
        float u2 = u_t * u_t;
        float Ra = (t == ext_start) ? 0.0f : s_row[a];

        float vals[16];
        float lsum = 0.0f;
        int row_off = a * DIP_K + c0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int b = c0 + j;
            uint8_t gt = xa + s_al[b];
            float em = (gt == 0u) ? e0 : ((gt == 1u) ? e1 : e2);
            float pred = (t == ext_start) ? invK2 : (s2 * s_A[row_off + j] + su * (Ra + s_row[b]) + u2);
            float v = pred * em;
            vals[j] = v;
            lsum += v;
        }
        float Z = block_sum_256(lsum, s_red);
        float invZ = 1.0f / fmaxf(Z, 1e-30f);

        float rsum_norm = 0.0f;
        uint32_t* fwd_dst2 = fwd_base + static_cast<size_t>(loc) * (DIP_K2 / 2) + (row_off >> 1);
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            float nv0 = vals[j] * invZ;
            float nv1 = vals[j + 1] * invZ;
            s_A[row_off + j] = nv0;
            s_A[row_off + j + 1] = nv1;
            uint32_t u0 = (__float_as_uint(nv0) + 0x7FFFu) >> 16;
            uint32_t u1 = (__float_as_uint(nv1) + 0x7FFFu) & 0xFFFF0000u;
            fwd_dst2[j >> 1] = u0 | u1;
            rsum_norm += nv0 + nv1;
        }
        rsum_norm = row_sum_4(rsum_norm);
        if (lane4 == 0) s_row[a] = rsum_norm;
        __syncthreads();
    }

    // ---- Backward Pass (+ Exact Marginal / Direct Dosage + Conditional-Posterior Phasing) ----
    int row_off = a * DIP_K + c0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_A[row_off + j] = invK2;
    }
    __syncthreads();

    for (int t = ext_end - 1; t >= ext_start; --t) {
        int loc = t - ext_start;
        const uint32_t* ref_row = d_ref_bits + static_cast<size_t>(d_typed_to_ref[t]) * words_per_site;
        if (tid < DIP_K) {
            uint16_t rh = s_sel[tid];
            s_al[tid] = static_cast<uint8_t>((ref_row[rh >> 5] >> (rh & 31)) & 1u);
        }
        __syncthreads();

        const uint8_t xa = s_al[a];
        const uint32_t* fwd_src2 = fwd_base + static_cast<size_t>(loc) * (DIP_K2 / 2) + (row_off >> 1);

        // 1. Posterior computation for core markers
        const bool need_post = (t >= core_start && t < out_end);
        float fwd_vals[16];
        if (need_post || do_phase) {
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                uint32_t pk = fwd_src2[j >> 1];
                fwd_vals[j]     = __uint_as_float(pk << 16);
                fwd_vals[j + 1] = __uint_as_float(pk & 0xFFFF0000u);
            }
        }

        if (need_post) {
            float p_part = 0.0f;
            float dos_part = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float p = fwd_vals[j] * s_A[row_off + j];
                p_part += p;
                if (direct_out) {
                    int gt = static_cast<int>(xa) + static_cast<int>(s_al[c0 + j]);
                    if (gt == 1) dos_part += p;
                    else if (gt == 2) dos_part += 2.0f * p;
                }
            }
            float rpost = row_sum_4(p_part);
            float Zp = block_sum_256(p_part, s_red);
            float invZp = 1.0f / fmaxf(Zp, 1e-30f);

            if (direct_out) {
                float Dtot = block_sum_256(dos_part, s_red);
                if (tid == 0) {
                    int m_ref = d_typed_to_ref[t];
                    d_direct_dosage[static_cast<size_t>(bs) * M_ref + m_ref] = Dtot * invZp;
                }
            } else {
                if (lane4 == 0) {
                    d_post_marg[(static_cast<size_t>(bs) * out_len + (t - core_start)) * DIP_K + a] =
                        rpost * invZp;
                }
            }
        }

        // 2. Exact Conditional-Posterior Haplotype Phasing
        if (do_phase) {
            float best_v = -1.0f;
            int best_idx = 0;
            float p01_part = 0.0f, p10_part = 0.0f;

            if (t == ext_end - 1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    int b = c0 + j;
                    float v = fwd_vals[j];
                    if (a <= b && v > best_v) {
                        best_v = v;
                        best_idx = row_off + j;
                    }
                    uint8_t xb = s_al[b];
                    if (xa == 0u && xb == 1u) p01_part += v;
                    else if (xa == 1u && xb == 0u) p10_part += v;
                }
            } else {
                int ca = s_cur_a;
                int cb = s_cur_b;
                float sn = d_s_arr[t + 1];
                float un = d_u_arr[t + 1];
                float ta = (a == ca) ? (sn + un) : un;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    int b = c0 + j;
                    float tb = (b == cb) ? (sn + un) : un;
                    float v = fwd_vals[j] * ta * tb;
                    if (v > best_v) {
                        best_v = v;
                        best_idx = row_off + j;
                    }
                    uint8_t xb = s_al[b];
                    if (xa == 0u && xb == 1u) p01_part += v;
                    else if (xa == 1u && xb == 0u) p10_part += v;
                }
            }

            // Block argmax reduction for (best_v, best_idx)
            int wid = tid >> 5;
            int lane = tid & 31;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, best_v, off);
                int oi = __shfl_down_sync(0xffffffffu, best_idx, off);
                if (ov > best_v) { best_v = ov; best_idx = oi; }
            }
            if (lane == 0) {
                s_red[wid] = best_v;
                s_red_idx[wid] = best_idx;
            }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 8) ? s_red[lane] : -1.0f;
                int bi = (lane < 8) ? s_red_idx[lane] : 0;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    int oi = __shfl_down_sync(0xffffffffu, bi, off);
                    if (ov > bv) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_cur_a = bi >> 6;
                    s_cur_b = bi & 63;
                }
            }
            __syncthreads();

            float p01_tot = block_sum_256(p01_part, s_red);
            float p10_tot = block_sum_256(p10_part, s_red);

            if (tid == 0 && t < out_end) {
                uint8_t h0 = s_al[s_cur_a];
                uint8_t h1 = s_al[s_cur_b];
                if (!has_gl) {
                    uint8_t g = d_geno[static_cast<size_t>(s_global) * T + t];
                    if (g == 0u) { h0 = 0u; h1 = 0u; }
                    else if (g == 2u) { h0 = 1u; h1 = 1u; }
                    else if (g == 1u) {
                        if (p01_tot >= p10_tot) { h0 = 0u; h1 = 1u; }
                        else { h0 = 1u; h1 = 0u; }
                    }
                }
                size_t poff = (static_cast<size_t>(bs) * phase_len + (t - ext_start)) * 2;
                d_phase_win[poff + 0] = h0;
                d_phase_win[poff + 1] = h1;
            }
        }

        // 3. Propagate beta backward from t to t - 1
        if (t > ext_start) {
            float e0 = 1.0f, e1 = 1.0f, e2 = 1.0f;
            if (has_gl) {
                size_t off = (static_cast<size_t>(s_global) * T + t) * 3;
                e0 = fmaxf(d_gl[off + 0], 1e-6f);
                e1 = fmaxf(d_gl[off + 1], 1e-6f);
                e2 = fmaxf(d_gl[off + 2], 1e-6f);
            } else {
                uint8_t g = d_geno[static_cast<size_t>(s_global) * T + t];
                if (g == 0u) {
                    e0 = arr_hom_match; e1 = arr_hom_het; e2 = arr_hom_mis;
                } else if (g == 1u) {
                    e0 = arr_het_mis; e1 = arr_het_match; e2 = arr_het_mis;
                } else if (g == 2u) {
                    e0 = arr_hom_mis; e1 = arr_hom_het; e2 = arr_hom_match;
                }
            }

            float eb[16];
            float rb_part = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t gt = xa + s_al[c0 + j];
                float em = (gt == 0u) ? e0 : ((gt == 1u) ? e1 : e2);
                float v = s_A[row_off + j] * em;
                eb[j] = v;
                rb_part += v;
            }
            float RB_a = row_sum_4(rb_part);
            if (lane4 == 0) s_row[a] = RB_a;
            float TB = block_sum_256(rb_part, s_red);
            float invTB = 1.0f / fmaxf(TB, 1e-30f);
            __syncthreads();

            float s_t = d_s_arr[t];
            float u_t = d_u_arr[t];
            float s2 = s_t * s_t;
            float su = s_t * u_t;
            float u2 = u_t * u_t;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                int b = c0 + j;
                s_A[row_off + j] = (s2 * eb[j] + su * (RB_a + s_row[b])) * invTB + u2;
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Host Driver 1: GPU Haploid Phased Array Imputation
// ---------------------------------------------------------------------------
ImputeResult run_haploid_gpu(const RefPanel& ref,
                             const TargetCohort& tgt,
                             const ImputeParams& params) {
    if (!tgt.is_phased) {
        throw std::runtime_error("run_haploid_gpu requires phased TargetCohort");
    }
    Timer t_all;
    ImputeResult res;
    res.n_samples = tgt.n_samples;
    res.n_sites = ref.n_sites;
    res.dosages.assign(static_cast<size_t>(tgt.n_samples) * ref.n_sites, 0.0f);

    const int n_haps_tgt = tgt.n_samples * 2;
    const int T = tgt.n_typed;
    const int M = ref.n_sites;
    const int K = std::min(params.K, ref.n_haps);

    auto windows = build_marker_windows(T, params.win_core, params.win_pad);
    const int n_win = static_cast<int>(windows.size());
    auto bridges = build_window_bridges(ref, tgt, windows);

    // 1. PBWT selection (skipped in exact full-panel mode K == H!)
    Timer t_sel;
    std::vector<uint16_t> sel;
    if (K < ref.n_haps) {
        BidirectionalPBWT pbwt;
        pbwt.build(ref, tgt.typed_to_ref);
        sel = select_pbwt_haploid(ref, tgt, windows, pbwt, K);
    } else {
        sel.resize(static_cast<size_t>(n_haps_tgt) * n_win * K);
        for (int th = 0; th < n_haps_tgt; ++th) {
            for (int w = 0; w < n_win; ++w) {
                uint16_t* dst = sel.data() + (static_cast<size_t>(th) * n_win + w) * K;
                for (int k = 0; k < K; ++k) dst[k] = static_cast<uint16_t>(k);
            }
        }
    }
    res.ms_select = t_sel.ms();

    std::vector<float> s_arr, u_arr;
    build_ls_transitions(ref, tgt, params.Ne, K, s_arr, u_arr);

    // Determine safe batch size based on K & window length
    int max_L = 0, max_out = 0;
    for (const auto& w : windows) {
        max_L = std::max(max_L, w.ext_end - w.ext_start);
        max_out = std::max(max_out, std::min(T, w.core_end + 1) - w.core_start);
    }
    size_t bytes_per_hap = static_cast<size_t>(max_L + max_out) * K * sizeof(float);
    int max_batch_vram = static_cast<int>(std::max<size_t>(1, (1500ULL << 20) / std::max<size_t>(1, bytes_per_hap)));
    int batch_haps = std::min({params.batch_size * 2, n_haps_tgt, max_batch_vram});
    batch_haps = std::max(2, (batch_haps / 2) * 2); // keep pairs aligned to diploid samples

    // Allocate persistent GPU buffers
    uint32_t* d_ref_bits = nullptr;
    int* d_typed_to_ref = nullptr;
    uint8_t* d_tgt_haps = nullptr;
    float *d_s_arr = nullptr, *d_u_arr = nullptr;
    uint16_t* d_sel = nullptr;
    float *d_fwd = nullptr, *d_post = nullptr, *d_hap_out = nullptr;
    SiteBridge* d_bridges = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ref_bits, ref.bits.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_typed_to_ref, tgt.typed_to_ref.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tgt_haps, tgt.hap_alleles.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_s_arr, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u_arr, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel, static_cast<size_t>(batch_haps) * K * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_fwd, static_cast<size_t>(batch_haps) * max_L * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_post, static_cast<size_t>(batch_haps) * max_out * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hap_out, static_cast<size_t>(batch_haps) * M * sizeof(float)));

    int max_br = 1;
    for (const auto& bv : bridges) max_br = std::max(max_br, static_cast<int>(bv.size()));
    CUDA_CHECK(cudaMalloc(&d_bridges, static_cast<size_t>(max_br) * sizeof(SiteBridge)));

    CUDA_CHECK(cudaMemcpy(d_ref_bits, ref.bits.data(), ref.bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_typed_to_ref, tgt.typed_to_ref.data(), tgt.typed_to_ref.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt_haps, tgt.hap_alleles.data(), tgt.hap_alleles.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_arr, s_arr.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_arr, u_arr.data(), T * sizeof(float), cudaMemcpyHostToDevice));

    size_t smem_fb = (static_cast<size_t>(K) + 8) * sizeof(float) + static_cast<size_t>(K) * sizeof(uint16_t);
    size_t smem_proj = static_cast<size_t>(ref.words_per_site) * sizeof(uint32_t);
    if (smem_fb > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(haploid_fb_window_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem_fb)));
    }

    std::vector<uint16_t> h_sel_batch(static_cast<size_t>(batch_haps) * K);
    std::vector<float> h_hap_out(static_cast<size_t>(batch_haps) * M);

    for (int h0 = 0; h0 < n_haps_tgt; h0 += batch_haps) {
        int cur_bh = std::min(batch_haps, n_haps_tgt - h0);
        for (int w = 0; w < n_win; ++w) {
            const auto& win = windows[w];
            int out_end = std::min(T, win.core_end + 1);
            int out_len = out_end - win.core_start;

            for (int bh = 0; bh < cur_bh; ++bh) {
                const uint16_t* src = sel.data() + (static_cast<size_t>(h0 + bh) * n_win + w) * K;
                std::memcpy(h_sel_batch.data() + static_cast<size_t>(bh) * K, src, K * sizeof(uint16_t));
            }
            CUDA_CHECK(cudaMemcpy(d_sel, h_sel_batch.data(), static_cast<size_t>(cur_bh) * K * sizeof(uint16_t), cudaMemcpyHostToDevice));

            Timer t_h;
            haploid_fb_window_kernel<<<cur_bh, 256, smem_fb>>>(
                d_ref_bits, d_typed_to_ref, d_tgt_haps, d_sel, d_s_arr, d_u_arr,
                d_fwd, d_post, ref.words_per_site, T, K, h0,
                win.ext_start, win.ext_end, win.core_start, out_end,
                static_cast<float>(params.err));
            CUDA_CHECK(cudaDeviceSynchronize());
            res.ms_hmm += t_h.ms();

            const auto& bv = bridges[w];
            if (!bv.empty()) {
                Timer t_p;
                CUDA_CHECK(cudaMemcpy(d_bridges, bv.data(), bv.size() * sizeof(SiteBridge), cudaMemcpyHostToDevice));
                project_window_dosages_kernel<<<static_cast<int>(bv.size()), 256, smem_proj>>>(
                    d_ref_bits, d_bridges, d_sel, d_post, d_hap_out,
                    ref.words_per_site, M, out_len, K, cur_bh,
                    static_cast<int>(bv.size()), 1.0f);
                CUDA_CHECK(cudaDeviceSynchronize());
                res.ms_project += t_p.ms();
            }
        }

        CUDA_CHECK(cudaMemcpy(h_hap_out.data(), d_hap_out,
                              static_cast<size_t>(cur_bh) * M * sizeof(float), cudaMemcpyDeviceToHost));
        for (int bh = 0; bh < cur_bh; bh += 2) {
            int s_idx = (h0 + bh) / 2;
            const float* p0 = h_hap_out.data() + static_cast<size_t>(bh) * M;
            const float* p1 = h_hap_out.data() + static_cast<size_t>(bh + 1) * M;
            float* dst = res.dosages.data() + static_cast<size_t>(s_idx) * M;
            for (int m = 0; m < M; ++m) dst[m] = p0[m] + p1[m];
        }
    }

    CUDA_CHECK(cudaFree(d_ref_bits));
    CUDA_CHECK(cudaFree(d_typed_to_ref));
    CUDA_CHECK(cudaFree(d_tgt_haps));
    CUDA_CHECK(cudaFree(d_s_arr));
    CUDA_CHECK(cudaFree(d_u_arr));
    CUDA_CHECK(cudaFree(d_sel));
    CUDA_CHECK(cudaFree(d_fwd));
    CUDA_CHECK(cudaFree(d_post));
    CUDA_CHECK(cudaFree(d_hap_out));
    CUDA_CHECK(cudaFree(d_bridges));

    res.info_r2 = compute_info_r2(res.dosages, res.n_samples, res.n_sites);
    res.ms_total = t_all.ms();
    return res;
}

// ---------------------------------------------------------------------------
// Host Driver 2: GPU Exact O(K^2) Symmetric Diploid Imputation & Phasing
// ---------------------------------------------------------------------------
ImputeResult run_diploid_gpu(const RefPanel& ref,
                             const TargetCohort& tgt,
                             const ImputeParams& params) {
    Timer t_all;
    ImputeResult res;
    res.n_samples = tgt.n_samples;
    res.n_sites = ref.n_sites;
    res.dosages.assign(static_cast<size_t>(tgt.n_samples) * ref.n_sites, 0.0f);

    const int N = tgt.n_samples;
    const int T = tgt.n_typed;
    const int M = ref.n_sites;
    const int K = DIP_K; // exact 64x64 = 4,096 diploid states in 16 KB shared mem!
    const bool direct_out = (T == M && tgt.has_gl);

    const int n_iters = (params.refine_iters >= 2 && !tgt.has_gl) ? params.refine_iters : 1;
    const bool need_phase_buf = params.do_phase || (n_iters > 1);
    if (need_phase_buf) {
        res.phased_typed.assign(static_cast<size_t>(2 * N) * T, 0u);
    }

    auto windows = build_marker_windows(T, params.win_core, params.win_pad);
    const int n_win = static_cast<int>(windows.size());
    std::vector<std::vector<SiteBridge>> bridges;
    if (!direct_out) bridges = build_window_bridges(ref, tgt, windows);

    // 1. Initial complementary diploid template selection (phase-free!)
    Timer t_sel;
    auto sel = select_diploid_templates(ref, tgt, windows, K);
    res.ms_select = t_sel.ms();

    std::vector<float> s_arr, u_arr;
    build_ls_transitions(ref, tgt, params.Ne, K, s_arr, u_arr);

    int max_L = 0, max_out = 0, max_phase = 0;
    for (const auto& w : windows) {
        int out_end = std::min(T, w.core_end + 1);
        max_L = std::max(max_L, w.ext_end - w.ext_start);
        max_out = std::max(max_out, out_end - w.core_start);
        max_phase = std::max(max_phase, out_end - w.ext_start);
    }

    // Packed BF16 d_fwd halves VRAM & global memory bandwidth with full FP32 exponent range!
    size_t fwd_per_sample = static_cast<size_t>(max_L) * (DIP_K2 / 2) * sizeof(uint32_t);
    int max_batch_vram = static_cast<int>(std::max<size_t>(1, (2200ULL << 20) / std::max<size_t>(1, fwd_per_sample)));
    int batch_n = std::min({params.batch_size, N, max_batch_vram});
    batch_n = std::max(1, batch_n);

    uint32_t* d_ref_bits = nullptr;
    int* d_typed_to_ref = nullptr;
    uint8_t* d_geno = nullptr;
    float* d_gl = nullptr;
    float *d_s_arr = nullptr, *d_u_arr = nullptr;
    uint16_t* d_sel = nullptr;
    uint32_t* d_fwd = nullptr;
    float* d_post_marg = nullptr;
    float* d_dosage = nullptr;
    uint8_t* d_phase_win = nullptr;
    SiteBridge* d_bridges = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ref_bits, ref.bits.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_typed_to_ref, tgt.typed_to_ref.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_s_arr, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u_arr, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel, static_cast<size_t>(batch_n) * K * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_fwd, static_cast<size_t>(batch_n) * max_L * (DIP_K2 / 2) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dosage, static_cast<size_t>(batch_n) * M * sizeof(float)));

    if (tgt.has_gl) {
        CUDA_CHECK(cudaMalloc(&d_gl, tgt.gl.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_gl, tgt.gl.data(), tgt.gl.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMalloc(&d_geno, tgt.geno.size() * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(d_geno, tgt.geno.data(), tgt.geno.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    }
    if (!direct_out) {
        CUDA_CHECK(cudaMalloc(&d_post_marg, static_cast<size_t>(batch_n) * max_out * K * sizeof(float)));
        int max_br = 1;
        for (const auto& bv : bridges) max_br = std::max(max_br, static_cast<int>(bv.size()));
        CUDA_CHECK(cudaMalloc(&d_bridges, static_cast<size_t>(max_br) * sizeof(SiteBridge)));
    }
    if (need_phase_buf) {
        CUDA_CHECK(cudaMalloc(&d_phase_win, static_cast<size_t>(batch_n) * max_phase * 2 * sizeof(uint8_t)));
    }

    CUDA_CHECK(cudaMemcpy(d_ref_bits, ref.bits.data(), ref.bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_typed_to_ref, tgt.typed_to_ref.data(), tgt.typed_to_ref.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_arr, s_arr.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_arr, u_arr.data(), T * sizeof(float), cudaMemcpyHostToDevice));

    size_t smem_proj = static_cast<size_t>(ref.words_per_site) * sizeof(uint32_t);
    std::vector<uint16_t> h_sel_batch(static_cast<size_t>(batch_n) * K);
    std::vector<uint8_t> h_phase_win(static_cast<size_t>(batch_n) * max_phase * 2);

    BidirectionalPBWT pbwt_ref;
    bool pbwt_built = false;

    for (int iter = 0; iter < n_iters; ++iter) {
        const bool is_final = (iter == n_iters - 1);
        if (iter > 0) {
            Timer t_rs;
            if (!pbwt_built) {
                pbwt_ref.build(ref, tgt.typed_to_ref);
                pbwt_built = true;
            }
            sel = select_pbwt_diploid_from_phased(ref, res.phased_typed, N, T, windows, pbwt_ref, K);
            res.ms_select += t_rs.ms();
        }

        for (int s0 = 0; s0 < N; s0 += batch_n) {
            int cur_bn = std::min(batch_n, N - s0);
            for (int w = 0; w < n_win; ++w) {
                const auto& win = windows[w];
                int out_end = std::min(T, win.core_end + 1);
                int out_len = out_end - win.core_start;
                int phase_len = out_end - win.ext_start;

                for (int bs = 0; bs < cur_bn; ++bs) {
                    const uint16_t* src = sel.data() + (static_cast<size_t>(s0 + bs) * n_win + w) * K;
                    std::memcpy(h_sel_batch.data() + static_cast<size_t>(bs) * K, src, K * sizeof(uint16_t));
                }
                CUDA_CHECK(cudaMemcpy(d_sel, h_sel_batch.data(), static_cast<size_t>(cur_bn) * K * sizeof(uint16_t), cudaMemcpyHostToDevice));

                Timer t_h;
                diploid_fb_window_kernel<<<cur_bn, 256>>>(
                    d_ref_bits, d_typed_to_ref, d_geno, d_gl, d_sel, d_s_arr, d_u_arr,
                    d_fwd, d_post_marg, d_dosage, d_phase_win,
                    ref.words_per_site, M, T, s0,
                    win.ext_start, win.ext_end, win.core_start, out_end,
                    tgt.has_gl, direct_out && is_final, need_phase_buf,
                    static_cast<float>(params.err));
                CUDA_CHECK(cudaDeviceSynchronize());
                res.ms_hmm += t_h.ms();

                if (is_final && !direct_out && !bridges[w].empty()) {
                    const auto& bv = bridges[w];
                    Timer t_p;
                    CUDA_CHECK(cudaMemcpy(d_bridges, bv.data(), bv.size() * sizeof(SiteBridge), cudaMemcpyHostToDevice));
                    project_window_dosages_kernel<<<static_cast<int>(bv.size()), 256, smem_proj>>>(
                        d_ref_bits, d_bridges, d_sel, d_post_marg, d_dosage,
                        ref.words_per_site, M, out_len, K, cur_bn,
                        static_cast<int>(bv.size()), 2.0f);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    res.ms_project += t_p.ms();
                }

                // Stitch phased haplotypes across overlapping window boundaries
                if (need_phase_buf) {
                    CUDA_CHECK(cudaMemcpy(h_phase_win.data(), d_phase_win,
                                          static_cast<size_t>(cur_bn) * phase_len * 2, cudaMemcpyDeviceToHost));
                    for (int bs = 0; bs < cur_bn; ++bs) {
                        int sg = s0 + bs;
                        uint8_t* dst0 = res.phased_typed.data() + static_cast<size_t>(2 * sg) * T;
                        uint8_t* dst1 = res.phased_typed.data() + static_cast<size_t>(2 * sg + 1) * T;
                        const uint8_t* pw = h_phase_win.data() + static_cast<size_t>(bs) * phase_len * 2;
                        bool flip = false;
                        if (w > 0 && win.ext_start < win.core_start) {
                            int same = 0, opp = 0;
                            for (int t = win.ext_start; t < win.core_start; ++t) {
                                uint8_t a0 = pw[(t - win.ext_start) * 2 + 0];
                                uint8_t a1 = pw[(t - win.ext_start) * 2 + 1];
                                uint8_t p0 = dst0[t];
                                uint8_t p1 = dst1[t];
                                if (a0 != a1 && p0 != p1) {
                                    if (a0 == p0) ++same; else ++opp;
                                }
                            }
                            flip = (opp > same);
                        }
                        for (int t = win.core_start; t < win.core_end; ++t) {
                            uint8_t a0 = pw[(t - win.ext_start) * 2 + 0];
                            uint8_t a1 = pw[(t - win.ext_start) * 2 + 1];
                            dst0[t] = flip ? a1 : a0;
                            dst1[t] = flip ? a0 : a1;
                        }
                    }
                }
            }

            if (is_final) {
                CUDA_CHECK(cudaMemcpy(res.dosages.data() + static_cast<size_t>(s0) * M,
                                      d_dosage, static_cast<size_t>(cur_bn) * M * sizeof(float),
                                      cudaMemcpyDeviceToHost));
            }
        }
    }

    CUDA_CHECK(cudaFree(d_ref_bits));
    CUDA_CHECK(cudaFree(d_typed_to_ref));
    CUDA_CHECK(cudaFree(d_s_arr));
    CUDA_CHECK(cudaFree(d_u_arr));
    CUDA_CHECK(cudaFree(d_sel));
    CUDA_CHECK(cudaFree(d_fwd));
    CUDA_CHECK(cudaFree(d_dosage));
    if (d_gl) CUDA_CHECK(cudaFree(d_gl));
    if (d_geno) CUDA_CHECK(cudaFree(d_geno));
    if (d_post_marg) CUDA_CHECK(cudaFree(d_post_marg));
    if (d_bridges) CUDA_CHECK(cudaFree(d_bridges));
    if (d_phase_win) CUDA_CHECK(cudaFree(d_phase_win));

    res.info_r2 = compute_info_r2(res.dosages, res.n_samples, res.n_sites);
    res.ms_total = t_all.ms();
    return res;
}

// ---------------------------------------------------------------------------
// Pure-CPU Reference Oracles (Exact same Li-Stephens math for verification & speedup!)
// ---------------------------------------------------------------------------
ImputeResult run_haploid_cpu_oracle(const RefPanel& ref,
                                    const TargetCohort& tgt,
                                    const std::vector<MarkerWindow>& windows,
                                    const std::vector<uint16_t>& sel,
                                    const ImputeParams& params,
                                    int max_samples,
                                    int n_threads) {
    Timer t_all;
    const int N = (max_samples > 0 && max_samples < tgt.n_samples) ? max_samples : tgt.n_samples;
    const int T = tgt.n_typed;
    const int M = ref.n_sites;
    const int K = std::min(params.K, ref.n_haps);
    const int n_win = static_cast<int>(windows.size());

    auto bridges = build_window_bridges(ref, tgt, windows);
    std::vector<float> s_arr, u_arr;
    build_ls_transitions(ref, tgt, params.Ne, K, s_arr, u_arr);

    ImputeResult res;
    res.n_samples = N;
    res.n_sites = M;
    res.dosages.assign(static_cast<size_t>(N) * M, 0.0f);

    if (n_threads <= 0) n_threads = 1;
    const float err = static_cast<float>(params.err);
    const float one_m_err = 1.0f - err;
    const float invK = 1.0f / static_cast<float>(K);

    auto worker = [&](int tid) {
        std::vector<float> state(K), fwd, post;
        std::vector<float> hap_dos(2 * M);
        for (int s = tid; s < N; s += n_threads) {
            std::fill(hap_dos.begin(), hap_dos.end(), 0.0f);
            for (int hi = 0; hi < 2; ++hi) {
                int th = 2 * s + hi;
                const uint8_t* q_row = tgt.hap_alleles.data() + static_cast<size_t>(th) * T;
                float* hd = hap_dos.data() + static_cast<size_t>(hi) * M;

                for (int w = 0; w < n_win; ++w) {
                    const auto& win = windows[w];
                    int L = win.ext_end - win.ext_start;
                    int out_end = std::min(T, win.core_end + 1);
                    int out_len = out_end - win.core_start;
                    const uint16_t* srow = sel.data() + (static_cast<size_t>(th) * n_win + w) * K;
                    fwd.resize(static_cast<size_t>(L) * K);
                    post.resize(static_cast<size_t>(out_len) * K);

                    // Forward
                    for (int t = win.ext_start; t < win.ext_end; ++t) {
                        int loc = t - win.ext_start;
                        uint8_t q = q_row[t];
                        int m_ref = tgt.typed_to_ref[t];
                        float st = s_arr[t], ut = u_arr[t];
                        float Z = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            float v = (t == win.ext_start) ? invK : (st * state[k] + ut);
                            if (q <= 1u) {
                                uint8_t ra = ref.get_allele(m_ref, srow[k]);
                                v *= (ra == q) ? one_m_err : err;
                            }
                            state[k] = v;
                            Z += v;
                        }
                        float invZ = 1.0f / std::max(Z, 1e-30f);
                        float* fdst = fwd.data() + static_cast<size_t>(loc) * K;
                        for (int k = 0; k < K; ++k) {
                            state[k] *= invZ;
                            fdst[k] = state[k];
                        }
                    }

                    // Backward
                    std::fill(state.begin(), state.end(), invK);
                    for (int t = win.ext_end - 1; t >= win.ext_start; --t) {
                        int loc = t - win.ext_start;
                        if (t >= win.core_start && t < out_end) {
                            const float* fsrc = fwd.data() + static_cast<size_t>(loc) * K;
                            float* pdst = post.data() + static_cast<size_t>(t - win.core_start) * K;
                            float Zp = 0.0f;
                            for (int k = 0; k < K; ++k) {
                                pdst[k] = fsrc[k] * state[k];
                                Zp += pdst[k];
                            }
                            float invZp = 1.0f / std::max(Zp, 1e-30f);
                            for (int k = 0; k < K; ++k) pdst[k] *= invZp;
                        }
                        if (t > win.ext_start) {
                            uint8_t q = q_row[t];
                            int m_ref = tgt.typed_to_ref[t];
                            float st = s_arr[t], ut = u_arr[t];
                            float S = 0.0f;
                            for (int k = 0; k < K; ++k) {
                                if (q <= 1u) {
                                    uint8_t ra = ref.get_allele(m_ref, srow[k]);
                                    state[k] *= (ra == q) ? one_m_err : err;
                                }
                                S += state[k];
                            }
                            float invS = 1.0f / std::max(S, 1e-30f);
                            for (int k = 0; k < K; ++k) state[k] = st * (state[k] * invS) + ut;
                        }
                    }

                    // Project
                    for (const auto& sb : bridges[w]) {
                        const float* pL = post.data() + static_cast<size_t>(sb.tL_loc) * K;
                        const float* pR = post.data() + static_cast<size_t>(sb.tR_loc) * K;
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            if (ref.get_allele(sb.ref_m, srow[k])) {
                                acc += (sb.tL_loc == sb.tR_loc) ? pL[k] : ((1.0f - sb.lam) * pL[k] + sb.lam * pR[k]);
                            }
                        }
                        hd[sb.ref_m] = acc;
                    }
                }
            }
            float* dst = res.dosages.data() + static_cast<size_t>(s) * M;
            for (int m = 0; m < M; ++m) dst[m] = hap_dos[m] + hap_dos[M + m];
        }
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        for (int i = 0; i < n_threads; ++i) ths.emplace_back(worker, i);
        for (auto& th : ths) th.join();
    }

    res.ms_total = t_all.ms();
    res.ms_hmm = res.ms_total;
    return res;
}

ImputeResult run_diploid_cpu_oracle(const RefPanel& ref,
                                    const TargetCohort& tgt,
                                    const std::vector<MarkerWindow>& windows,
                                    const std::vector<uint16_t>& sel,
                                    const ImputeParams& params,
                                    int max_samples,
                                    int n_threads) {
    Timer t_all;
    const int N = (max_samples > 0 && max_samples < tgt.n_samples) ? max_samples : tgt.n_samples;
    const int T = tgt.n_typed;
    const int M = ref.n_sites;
    const int K = DIP_K;
    const int K2 = DIP_K2;
    const int n_win = static_cast<int>(windows.size());
    const bool direct_out = (T == M && tgt.has_gl);

    std::vector<std::vector<SiteBridge>> bridges;
    if (!direct_out) bridges = build_window_bridges(ref, tgt, windows);
    std::vector<float> s_arr, u_arr;
    build_ls_transitions(ref, tgt, params.Ne, K, s_arr, u_arr);

    ImputeResult res;
    res.n_samples = N;
    res.n_sites = M;
    res.dosages.assign(static_cast<size_t>(N) * M, 0.0f);

    if (n_threads <= 0) n_threads = 1;
    const float err = static_cast<float>(params.err);
    const float om = 1.0f - err;
    const float arr_hom_match = om * om, arr_hom_het = err * om, arr_hom_mis = err * err;
    const float arr_het_match = om * om + err * err, arr_het_mis = 2.0f * err * om;
    const float invK2 = 1.0f / static_cast<float>(K2);

    auto worker = [&](int tid) {
        std::vector<float> A(K2), row_s(K), fwd, post_marg;
        std::vector<uint8_t> al(K);
        for (int s = tid; s < N; s += n_threads) {
            for (int w = 0; w < n_win; ++w) {
                const auto& win = windows[w];
                int L = win.ext_end - win.ext_start;
                int out_end = std::min(T, win.core_end + 1);
                int out_len = out_end - win.core_start;
                const uint16_t* srow = sel.data() + (static_cast<size_t>(s) * n_win + w) * K;
                fwd.resize(static_cast<size_t>(L) * K2);
                if (!direct_out) post_marg.resize(static_cast<size_t>(out_len) * K);

                // Forward
                for (int t = win.ext_start; t < win.ext_end; ++t) {
                    int loc = t - win.ext_start;
                    int m_ref = tgt.typed_to_ref[t];
                    for (int k = 0; k < K; ++k) al[k] = ref.get_allele(m_ref, srow[k]);
                    float e[3] = {1.0f, 1.0f, 1.0f};
                    if (tgt.has_gl) {
                        size_t off = (static_cast<size_t>(s) * T + t) * 3;
                        e[0] = std::max(tgt.gl[off + 0], 1e-6f);
                        e[1] = std::max(tgt.gl[off + 1], 1e-6f);
                        e[2] = std::max(tgt.gl[off + 2], 1e-6f);
                    } else {
                        uint8_t g = tgt.geno[static_cast<size_t>(s) * T + t];
                        if (g == 0u) { e[0] = arr_hom_match; e[1] = arr_hom_het; e[2] = arr_hom_mis; }
                        else if (g == 1u) { e[0] = arr_het_mis; e[1] = arr_het_match; e[2] = arr_het_mis; }
                        else if (g == 2u) { e[0] = arr_hom_mis; e[1] = arr_hom_het; e[2] = arr_hom_match; }
                    }
                    float st = s_arr[t], ut = u_arr[t];
                    float s2 = st * st, su = st * ut, u2 = ut * ut;
                    float Z = 0.0f;
                    for (int a = 0; a < K; ++a) {
                        float Ra = row_s[a];
                        uint8_t xa = al[a];
                        for (int b = 0; b < K; ++b) {
                            float pred = (t == win.ext_start) ? invK2 : (s2 * A[a * K + b] + su * (Ra + row_s[b]) + u2);
                            float v = pred * e[xa + al[b]];
                            A[a * K + b] = v;
                            Z += v;
                        }
                    }
                    float invZ = 1.0f / std::max(Z, 1e-30f);
                    float* fdst = fwd.data() + static_cast<size_t>(loc) * K2;
                    for (int a = 0; a < K; ++a) {
                        float rs = 0.0f;
                        for (int b = 0; b < K; ++b) {
                            float nv = A[a * K + b] * invZ;
                            A[a * K + b] = nv;
                            fdst[a * K + b] = nv;
                            rs += nv;
                        }
                        row_s[a] = rs;
                    }
                }

                // Backward
                std::fill(A.begin(), A.end(), invK2);
                for (int t = win.ext_end - 1; t >= win.ext_start; --t) {
                    int loc = t - win.ext_start;
                    int m_ref = tgt.typed_to_ref[t];
                    for (int k = 0; k < K; ++k) al[k] = ref.get_allele(m_ref, srow[k]);

                    if (t >= win.core_start && t < out_end) {
                        const float* fsrc = fwd.data() + static_cast<size_t>(loc) * K2;
                        float Zp = 0.0f, Dtot = 0.0f;
                        for (int a = 0; a < K; ++a) {
                            float rp = 0.0f;
                            for (int b = 0; b < K; ++b) {
                                float p = fsrc[a * K + b] * A[a * K + b];
                                rp += p;
                                if (direct_out) Dtot += p * static_cast<float>(al[a] + al[b]);
                            }
                            row_s[a] = rp;
                            Zp += rp;
                        }
                        float invZp = 1.0f / std::max(Zp, 1e-30f);
                        if (direct_out) {
                            res.dosages[static_cast<size_t>(s) * M + m_ref] = Dtot * invZp;
                        } else {
                            float* pdst = post_marg.data() + static_cast<size_t>(t - win.core_start) * K;
                            for (int a = 0; a < K; ++a) pdst[a] = row_s[a] * invZp;
                        }
                    }

                    if (t > win.ext_start) {
                        float e[3] = {1.0f, 1.0f, 1.0f};
                        if (tgt.has_gl) {
                            size_t off = (static_cast<size_t>(s) * T + t) * 3;
                            e[0] = std::max(tgt.gl[off + 0], 1e-6f);
                            e[1] = std::max(tgt.gl[off + 1], 1e-6f);
                            e[2] = std::max(tgt.gl[off + 2], 1e-6f);
                        } else {
                            uint8_t g = tgt.geno[static_cast<size_t>(s) * T + t];
                            if (g == 0u) { e[0] = arr_hom_match; e[1] = arr_hom_het; e[2] = arr_hom_mis; }
                            else if (g == 1u) { e[0] = arr_het_mis; e[1] = arr_het_match; e[2] = arr_het_mis; }
                            else if (g == 2u) { e[0] = arr_hom_mis; e[1] = arr_hom_het; e[2] = arr_hom_match; }
                        }
                        float TB = 0.0f;
                        for (int a = 0; a < K; ++a) {
                            float rb = 0.0f;
                            for (int b = 0; b < K; ++b) {
                                float v = A[a * K + b] * e[al[a] + al[b]];
                                A[a * K + b] = v;
                                rb += v;
                            }
                            row_s[a] = rb;
                            TB += rb;
                        }
                        float invTB = 1.0f / std::max(TB, 1e-30f);
                        float st = s_arr[t], ut = u_arr[t];
                        float s2 = st * st, su = st * ut, u2 = ut * ut;
                        for (int a = 0; a < K; ++a) {
                            float ra = row_s[a];
                            for (int b = 0; b < K; ++b) {
                                A[a * K + b] = (s2 * A[a * K + b] + su * (ra + row_s[b])) * invTB + u2;
                            }
                        }
                    }
                }

                if (!direct_out) {
                    for (const auto& sb : bridges[w]) {
                        const float* pL = post_marg.data() + static_cast<size_t>(sb.tL_loc) * K;
                        const float* pR = post_marg.data() + static_cast<size_t>(sb.tR_loc) * K;
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            if (ref.get_allele(sb.ref_m, srow[k])) {
                                acc += (sb.tL_loc == sb.tR_loc) ? pL[k] : ((1.0f - sb.lam) * pL[k] + sb.lam * pR[k]);
                            }
                        }
                        res.dosages[static_cast<size_t>(s) * M + sb.ref_m] = 2.0f * acc;
                    }
                }
            }
        }
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        for (int i = 0; i < n_threads; ++i) ths.emplace_back(worker, i);
        for (auto& th : ths) th.join();
    }

    res.ms_total = t_all.ms();
    res.ms_hmm = res.ms_total;
    return res;
}

} // namespace imp
