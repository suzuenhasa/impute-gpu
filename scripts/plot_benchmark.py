#!/usr/bin/env python3
"""Render publication-grade 3-panel 1000G Phase 3 chr22 benchmark figure for impute-gpu."""
import csv
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "text.color": "#e6edf3",
    "grid.color": "#30363d",
    "grid.alpha": 0.45,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
})

maf_bins = ["0.5-1%", "1-2%", "2-5%", "5-10%", "10-20%", "20-50%"]
maf_data = defaultdict(dict)
with open("results/bench_maf_r2.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        maf_data[r["mode"]][r["maf_bin"]] = (float(r["agg_r2"]), float(r["mean_site_r2"]), float(r["concordance"]))

sp_order = ["EUR", "AMR", "EAS", "SAS", "AFR"]
sp_data = defaultdict(dict)
with open("results/bench_superpop_r2.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        sp_data[r["mode"]][r["superpop"]] = float(r["agg_r2"])

spd_data = {}
with open("results/bench_speed.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        spd_data[r["mode"]] = {k: float(v) for k, v in r.items() if k != "mode"}

fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=200)
fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.14, wspace=0.23)

# --- Panel A: Imputation Accuracy (Aggregate R^2) across MAF Bins ---
ax = axes[0]
x = np.arange(len(maf_bins))
curves = [
    ("diploid_lcwgs_1x",  "1x lcWGS GPU (64x64 GL HMM)",     "#3fb950", "o", "-",  2.6),
    ("phased_pbwt_512",   "Phased Array GPU (PBWT K=512)",   "#58a6ff", "s", "-",  2.5),
    ("phased_full_4608",  "Phased Array GPU (Full K=4608)",  "#bc8cff", "^", "--", 2.0),
    ("diploid_array_64",  "Unphased Array GPU (2-Pass 64x64)", "#f0883e", "D", "-", 2.3),
    ("raw_lcwgs_1x",      "Raw 1x lcWGS (No Imputation)",    "#f85149", "x", ":",  2.2),
]
for key, label, col, mk, ls, lw in curves:
    ys = [maf_data[key][b][0] for b in maf_bins]
    ax.plot(x, ys, marker=mk, linestyle=ls, linewidth=lw, markersize=6.5, color=col, label=label)

ax.set_xticks(x)
ax.set_xticklabels(maf_bins, fontsize=9.5)
ax.set_xlabel("Reference Panel Minor Allele Frequency (MAF)")
ax.set_ylabel("Aggregate Imputation $R^2$")
ax.set_ylim(0.45, 1.01)
ax.grid(True, linestyle="--", alpha=0.4)
ax.set_title("A. Imputation $R^2$ by MAF (218K chr22 SNPs)", fontsize=12, fontweight="bold", pad=10)
ax.legend(loc="lower right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.4)

# --- Panel B: Multi-Ancestry Accuracy (EUR / AMR / EAS / SAS / AFR) ---
ax = axes[1]
bx = np.arange(len(sp_order))
bar_modes = [
    ("diploid_lcwgs_1x", "1x lcWGS GPU",      "#3fb950"),
    ("phased_pbwt_512",  "Phased PBWT K=512", "#58a6ff"),
    ("diploid_array_64", "Unphased Diploid",  "#f0883e"),
    ("raw_lcwgs_1x",     "Raw 1x (No Imp.)",  "#f85149"),
]
w = 0.19
for i, (key, label, col) in enumerate(bar_modes):
    vals = [sp_data[key][sp] for sp in sp_order]
    bars = ax.bar(bx + (i - 1.5) * w, vals, width=w, color=col, edgecolor="#0d1117", linewidth=0.6, label=label)
    if i in (0, 1):
        for rect, val in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 0.008, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=7.5, color=col, fontweight="bold")

ax.set_xticks(bx)
ax.set_xticklabels(sp_order, fontsize=10, fontweight="bold")
ax.set_xlabel("1000 Genomes Superpopulation (40 held-out each)")
ax.set_ylabel("Overall Aggregate Imputation $R^2$")
ax.set_ylim(0.60, 1.03)
ax.grid(True, axis="y", linestyle="--", alpha=0.4)
ax.set_title("B. Multi-Ancestry Generalization (N=200)", fontsize=12, fontweight="bold", pad=10)
ax.legend(loc="lower right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5)

# --- Panel C: GPU vs Pure-CPU Oracle Speedup (RTX 2070) ---
ax = axes[2]
spd_modes = [
    ("phased_full_4608", "Phased Array\nFull K=4608"),
    ("phased_pbwt_512",  "Phased Array\nPBWT K=512"),
    ("diploid_array_64", "Unphased Array\n2-Pass 64x64"),
    ("diploid_lcwgs_1x", "1x lcWGS\n64x64 GL"),
]
sx = np.arange(len(spd_modes))
s1 = [spd_data[k]["speedup_1t"] for k, _ in spd_modes]
s8 = [spd_data[k]["speedup_8t"] for k, _ in spd_modes]
g_ms = [spd_data[k]["gpu_hmm_ms"] + spd_data[k]["gpu_proj_ms"] for k, _ in spd_modes]

bw = 0.34
b1 = ax.bar(sx - bw / 2, s1, width=bw, color="#58a6ff", edgecolor="#0d1117", label="vs. 1-Thread CPU Oracle")
b8 = ax.bar(sx + bw / 2, s8, width=bw, color="#3fb950", edgecolor="#0d1117", label="vs. 8-Thread CPU Oracle")

for rect, val, ms in zip(b1, s1, g_ms):
    t_str = f"{ms:.0f} ms" if ms < 1000 else f"{ms/1000:.2f} s"
    ax.text(rect.get_x() + rect.get_width() / 2, val * 1.04, f"{val:.0f}x\n({t_str})",
            ha="center", va="bottom", fontsize=8.0, color="#79c0ff", fontweight="bold")
for rect, val in zip(b8, s8):
    ax.text(rect.get_x() + rect.get_width() / 2, val * 1.04, f"{val:.0f}x",
            ha="center", va="bottom", fontsize=8.2, color="#56d364", fontweight="bold")

ax.set_xticks(sx)
ax.set_xticklabels([lbl for _, lbl in spd_modes], fontsize=8.8)
ax.set_ylabel("GPU Core Speedup vs. Pure-CPU Oracle (x)")
ax.set_ylim(0, max(s1) * 1.24)
ax.grid(True, axis="y", linestyle="--", alpha=0.4)
ax.set_title("C. RTX 2070 GPU Speedup (200 Samples x 218K SNPs)", fontsize=12, fontweight="bold", pad=10)
ax.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.8)

fig.suptitle(
    "impute-gpu — Real 1000 Genomes Phase 3 chr22 Benchmark (2,304 Ref / 200 Held-Out Multi-Ancestry, 96.5% Array Masked)",
    fontsize=13.5, fontweight="bold", y=0.955, color="#f0f6fc"
)
fig.text(
    0.5, 0.905,
    "Zero-Dependency CUDA C++17: Bidirectional Durbin PBWT + FP32 Haploid & BF16-Buffered Exact 64x64 Diploid Li-Stephens HMM (NVIDIA RTX 2070)",
    ha="center", fontsize=9.8, color="#8b949e"
)

out_path = "results/impute_gpu_1kg_chr22_benchmark.png"
plt.savefig(out_path, dpi=200)
print(f"Saved {out_path}")
