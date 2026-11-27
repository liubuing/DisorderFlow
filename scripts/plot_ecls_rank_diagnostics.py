"""Plot native H3 rank diagnostics using the archived temporal and development scores."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK = "#183448"
TEAL = "#137e78"
RUST = "#b85f46"
NEUTRAL = "#e1e8eb"
GRAY = "#879ba3"
GENERATORS = (("bfn", "BFN"), ("proteinmpnn", "ProteinMPNN"), ("esm_if", "ESM-IF"))


def cluster_percentiles(temporal):
    clusters = sorted(temporal["inference_units"], key=lambda row: int(row["unit"][1:]))
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 4.35), sharex=True)
    figure.subplots_adjust(left=.092, right=.975, top=.73, bottom=.16, wspace=.33)
    figure.text(.02, .96, "Native H3 percentiles among composition-matched shuffles",
                va="top", fontsize=15, weight="bold", color=INK)
    legend = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                     markeredgecolor=INK, markeredgewidth=1.5, label="Full-complex NLL"),
              Line2D([], [], marker="D", linestyle="none", color=TEAL, label="ECLS")]
    figure.legend(handles=legend, loc="upper left", bbox_to_anchor=(.013, .875),
                  ncol=2, frameon=False, handlelength=1, columnspacing=2)
    median = {"unit": "Median"}
    for field in ("mean_native_complex_percentile", "mean_native_delta_percentile"):
        median[field] = float(np.median([row[field] for row in clusters]))
    for axis, rows in zip(axes, (clusters[:8], clusters[8:] + [median])):
        for y, row in enumerate(rows):
            base = row["mean_native_complex_percentile"]
            contrast = row["mean_native_delta_percentile"]
            axis.plot([base, contrast], [y-.11, y+.11], color=GRAY, linewidth=1.3)
            axis.scatter(base, y-.11, s=39, facecolors="white", edgecolors=INK, linewidths=1.45, zorder=3)
            axis.scatter(contrast, y+.11, s=28, marker="D", color=TEAL, zorder=4)
        axis.set(yticks=range(len(rows)), yticklabels=[r["unit"] for r in rows],
                 xlim=(-.035,1.035), ylim=(len(rows)-.48,-.52), xlabel="Native H3 percentile")
        axis.set_xticks([0,.25,.5,.75,1], ["0",".25",".50",".75","1.00"])
        axis.grid(axis="x", color=NEUTRAL, linewidth=.8)
        axis.tick_params(axis="y", length=0, pad=5)
        axis.spines[["top","left","right"]].set_visible(False)
        axis.spines["bottom"].set_color(GRAY)
        axis.set_axisbelow(True)
    axes[1].axhline(6.5, color=GRAY, linewidth=.8, linestyle=":")
    axes[1].get_yticklabels()[-1].set_weight("bold")
    return figure


def pool_diagnostics(candidate):
    sizes = np.zeros((len(GENERATORS), 8), dtype=int)
    directions = np.zeros((len(GENERATORS), 3), dtype=int)
    for i, (key, _) in enumerate(GENERATORS):
        rows = [row for row in candidate["results"] if row["generator"] == key]
        units = Counter(row["unit"] for row in rows)
        if len(units) != 7 or set(units.values()) != {3}:
            raise ValueError(f"Unexpected development panel for {key}")
        for row in rows:
            k = len(row["candidates"])
            if not 1 <= k <= 8 or k != row["metrics"]["n_unique_candidates"]:
                raise ValueError("Invalid count of unique non-native alternatives")
            sizes[i, k-1] += 1
            gain = row["metrics"]["ecls_nnr"] - row["metrics"]["complex_nll_nnr"]
            directions[i, int(np.sign(gain)) + 1] += 1

    figure, (size_ax, rank_ax) = plt.subplots(1, 2, figsize=(9.0, 3.35),
                                               gridspec_kw={"width_ratios": [1.15, 1]})
    figure.subplots_adjust(left=.14, right=.975, top=.67, bottom=.27, wspace=.23)
    figure.text(.018, .97, "Candidate diversity and native rank in 63 development pools",
                fontsize=15, weight="bold", va="top", color=INK)
    labels = [name for _, name in GENERATORS]
    size_ax.set_title("A   Unique alternatives per pool", loc="left", fontsize=11, weight="bold", pad=11)
    size_ax.imshow(sizes, cmap="Blues", vmin=0, vmax=24, aspect="auto", interpolation="nearest")
    for i, row in enumerate(sizes):
        for j, n in enumerate(row):
            if n:
                size_ax.text(j, i, str(n), ha="center", va="center", weight="bold",
                             color="white" if n>=11 else INK)
    size_ax.set(yticks=range(3), yticklabels=labels, xticks=range(8), xticklabels=range(1,9),
                xlabel="Unique alternatives (native excluded)")
    size_ax.tick_params(length=0)
    size_ax.set_xticks(np.arange(-.5,8,1), minor=True)
    size_ax.set_yticks(np.arange(-.5,3,1), minor=True)
    size_ax.grid(which="minor",color="white",linewidth=1.7)
    size_ax.tick_params(which="minor", length=0)
    size_ax.spines[:].set_visible(False)
    rank_ax.set_title("B   Change in native H3 rank", loc="left", fontsize=11, weight="bold", pad=11)
    colors = (RUST,NEUTRAL,TEAL)
    start = np.zeros(3,dtype=int)
    for j, color in enumerate(colors):
        vals = directions[:,j]
        rank_ax.barh(range(3), vals, left=start, height=.60, color=color)
        for i, n in enumerate(vals):
            if n:
                rank_ax.text(start[i]+n/2, i, str(n), ha="center", va="center", weight="bold",
                             color=INK if j==1 else "white")
        start += vals
    rank_ax.set(xlim=(0,21), ylim=(2.5,-.5), xticks=(0,7,14,21), yticks=[],
                xlabel="Pools per generator")
    rank_ax.spines[["top","left","right"]].set_visible(False)
    rank_ax.spines["bottom"].set_color(GRAY)
    handles = [Patch(facecolor=color,label=name) for color,name in
               zip(colors, ("Lower", "Unchanged", "Higher"))]
    figure.legend(handles=handles,loc="lower right",bbox_to_anchor=(.97,.001),
                  ncol=3,frameon=False,handlelength=1.0,columnspacing=1.3)
    return figure


def generator_comparison(candidate, calibration):
    aggregate = candidate["aggregate"]
    groups = aggregate["generators"]
    calibrated = calibration["development"]
    rows = []
    for key, label in GENERATORS:
        g = groups[key]
        rows.append((label, g["mean_complex_nll_nnr"], g["mean_ecls_nnr"],
                     g["mean_gain"], g["gain_ci95"]))
    baseline = np.mean([unit["complex_nll_nnr"] for unit in aggregate["units"]])
    rows.extend([
        ("Pooled", baseline, aggregate["mean_ecls_nnr"],
         aggregate["overall_mean_gain"], aggregate["overall_gain_ci95"]),
        ("Pooled, calibrated", baseline, calibrated["mean_generator_aware_nnr"],
         calibrated["mean_gain_over_complex_nll"], calibrated["gain_over_complex_nll_ci95"]),
    ])
    figure, (rank, gain) = plt.subplots(1, 2, figsize=(9.7, 4.65),
                                         gridspec_kw={"width_ratios": [1.13, 1]})
    figure.subplots_adjust(left=.183, right=.971, top=.715, bottom=.16, wspace=.20)
    figure.text(.018, .96, "Native H3 retrieval across candidate generators",
                fontsize=16, weight="bold", va="top", color=INK)
    handles = [
        Line2D([], [], linestyle="none", marker="o", markeredgewidth=1.5, markerfacecolor="white",
               markeredgecolor=INK, label="Full-complex NLL"),
        Line2D([], [], linestyle="none", marker="D", color=TEAL, label="ECLS"),
        Line2D([], [], linestyle="none", marker="^", color=RUST, label="Exploratory calibration"),
    ]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(.009, .888),
                  frameon=False, ncol=3, handlelength=1.1, columnspacing=1.8)
    rank.set_title("A   Mean normalized native rank", loc="left", fontsize=11, weight="bold", pad=11)
    gain.set_title("B   Paired gain and 95% interval", loc="left", fontsize=11, weight="bold", pad=11)
    y_values = [0,1,2,3.32,4.32]
    for i, ((label, base, score, effect, interval), y) in enumerate(zip(rows, y_values)):
        adjusted = i == 4
        color, marker = (RUST, "^") if adjusted else (TEAL, "D")
        rank.plot([base, score], [y,y], color=GRAY, linewidth=2.4, solid_capstyle="round")
        rank.scatter(base,y,s=44, facecolors="white", edgecolors=INK, linewidths=1.4,zorder=3)
        rank.scatter(score,y,s=39, marker=marker, color=color,zorder=4)
        rank.annotate(f"{base:.3f}", (base,y), xytext=(0,-7), textcoords="offset points",
                      ha="center", va="top", fontsize=8.2, color=INK)
        rank.annotate(f"{score:.3f}", (score,y), xytext=(0,6), textcoords="offset points",
                      ha="center", va="bottom", fontsize=8.2, color=color, weight="bold")
        low,high = interval
        gain.hlines(y, low, high, color=color, linewidth=1.7)
        gain.vlines([low, high], y-.085, y+.085, color=color, linewidth=1.2)
        gain.scatter(effect, y, s=39, marker=marker, color=color, zorder=3)
        gain.annotate(f"{effect:+.3f}", (effect,y), xytext=(0,6), textcoords="offset points",
                      ha="center", va="bottom", fontsize=8.5, color=INK)
    rank.set(xlim=(-.069,1.069), yticks=y_values, yticklabels=[row[0] for row in rows],
             xticks=[0,.25,.50,.75,1], xticklabels=["0",".25",".50",".75","1"],
             xlabel="Normalized rank (1 = native first)")
    gain.set(xlim=(-.65,.95), yticks=[], xticks=[-.5,0,.5], xticklabels=["−0.5","0","+0.5"],
             xlabel="Gain over full-complex NLL")
    for ax in (rank, gain):
        ax.set_ylim(4.83,-.55)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color(GRAY)
        ax.grid(axis="x", color=NEUTRAL, linewidth=.8)
        ax.axhline(2.68, color=GRAY, linewidth=.8, linestyle=":")
        ax.set_axisbelow(True)
    gain.axvline(0,color=INK,linewidth=.9,linestyle="--",zorder=1)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.root / "publication" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    prepared = args.root / "release" / "ecls_v1" / "prepared"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
                         "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42})
    plots = (
        ("temporal_results_portable.json", cluster_percentiles, "ecls_native_percentiles"),
        ("candidate_results.json", pool_diagnostics, "ecls_pool_diagnostics"),
    )
    for filename, make_figure, name in plots:
        payload = json.loads((prepared / filename).read_text(encoding="utf-8"))
        figure = make_figure(payload)
        figure.savefig(out / f"{name}.png", dpi=350, facecolor="white")
        figure.savefig(out / f"{name}.pdf", facecolor="white")
        plt.close(figure)
    candidate = json.loads((prepared / "candidate_results.json").read_text(encoding="utf-8"))
    calibration = json.loads((prepared / "calibration_analysis.json").read_text(encoding="utf-8"))
    figure = generator_comparison(candidate, calibration)
    figure.savefig(out / "ecls_generator_rank_comparison.png", dpi=350, facecolor="white")
    figure.savefig(out / "ecls_generator_rank_comparison.pdf", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
