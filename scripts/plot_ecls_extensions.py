"""Draw manuscript extension figures from saved evidence, without model inference.

Run in the repository, or with --archive-root on an extracted review package.
The three seed trajectories use the homology-filtered training arm exclusively.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
INK = "#172F41"
COLORS = ("#157F80", "#C57B27", "#95618D")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(root):
    paths = {
        "m0": "results/publication/h3_ecls_temporal_final_v1/results.json",
        "m2": "results/ecls_cross_arch_v1/decision_m2.json",
        "seed_decision": "results/ecls_cross_arch_v1/decision_m3_seeds.json",
        "seed1": "results/ecls_cross_arch_v1/m3_scale_eval/scale_curve.json",
        "seed2": "results/ecls_cross_arch_v1/m3_scale_eval_seed20261112/scale_curve.json",
        "seed3": "results/ecls_cross_arch_v1/m3_scale_eval_seed20261113/scale_curve.json",
        "seed2_ep20": "results/ecls_cross_arch_v1/m3_scale_eval_seed20261112_ep20/scale_curve.json",
        "seed3_ep20": "results/ecls_cross_arch_v1/m3_scale_eval_seed20261113_ep20/scale_curve.json",
        "affinity": "results/ecls_cross_arch_v1/aayl_m3/scores.json",
        "affinity_decision": "results/ecls_cross_arch_v1/decision_aayl_m3.json",
    }
    sources = {k: read(root / p) for k, p in paths.items()}
    curves = [sources["seed1"], {**sources["seed2"], **sources["seed2_ep20"]},
              {**sources["seed3"], **sources["seed3_ep20"]}]
    for seed, curve in zip((20261111, 20261112, 20261113), curves):
        assert set(curve) == {"1", "3", "5", "10", "20"}
        decision = sources["seed_decision"]["seeds"][str(seed)]
        for epoch in (10, 20):
            assert abs(curve[str(epoch)]["mean_ecls_advantage"] - decision[f"epoch{epoch}_mean"]) < 1e-8
            assert curve[str(epoch)]["gate_pass"] == decision[f"epoch{epoch}_gate"]
    return {
        "schema_version": 1,
        "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths.values()},
        "m0": sources["m0"]["aggregate"], "m2": sources["m2"]["result"],
        "curves": curves, "affinity_records": sources["affinity"]["records"],
        "affinity_decision": sources["affinity_decision"],
        "scope": "same 31 structures / 15 antigen clusters; extensions do not enlarge the frozen primary panel",
        "model_forward_performed": False,
    }


def axes_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#B8C5CC")
    ax.tick_params(colors=INK, labelsize=10)
    ax.grid(axis="y", color="#E8ECEF", linewidth=.6, zorder=0)


def save(fig, out, name):
    for extension in ("png", "pdf", "svg"):
        meta = {"CreationDate": None, "ModDate": None} if extension == "pdf" else {"Date": None} if extension == "svg" else None
        fig.savefig(out / f"{name}.{extension}", dpi=350, facecolor="white", metadata=meta)
    plt.close(fig)


def draw_replication(data, out):
    fig = plt.figure(figsize=(11.8, 6.0))
    fig.text(.055, .945, "Native recognition replicates; training stability remains limited", fontsize=17, weight="bold", color=INK)
    fig.text(.055, .898, "Same 31 structures and 15 antigen clusters  |  saved-score analysis", fontsize=11, color="#586D79")
    left = fig.add_axes([.205, .26, .285, .49])
    right = fig.add_axes([.61, .26, .34, .49])
    fig.text(.055, .815, "A", weight="bold", fontsize=15, color=INK)
    fig.text(.08, .815, "Across models and seeds", fontsize=12, color=INK)
    fig.text(.555, .815, "B", weight="bold", fontsize=15, color=INK)
    fig.text(.58, .815, "Three complete training trajectories", fontsize=12, color=INK)
    rows = [("ProteinMPNN", data["m0"]["mean_ecls_advantage"], data["m0"]["ecls_advantage_mean_ci95"], INK),
            ("AntiFold", data["m2"]["mean_ecls_advantage"], data["m2"]["ecls_advantage_mean_ci95"], "#337EAC")]
    for i, curve in enumerate(data["curves"]):
        row = curve["10"]
        rows.append((f"M3 seed {i+1}", row["mean_ecls_advantage"], row["ci95"], COLORS[i]))
    left.axvline(0, color="#8F9FA7", lw=1)
    for i, (label, mean, ci, color) in enumerate(rows):
        y = len(rows)-i-1
        left.plot(ci, [y, y], color=color, lw=2.2)
        passed = i < 2 or data["curves"][i-2]["10"]["gate_pass"]
        left.scatter(mean, y, facecolors=color if passed else "white", edgecolors=color, linewidths=1.5, s=48, zorder=3)
        left.text(.54, y, f"{mean:.3f}", va="center", fontsize=10, color=color)
    left.set_yticks(range(5), [r[0] for r in reversed(rows)])
    left.set_xlim(-.12, .64); left.set_ylim(-.55, 4.55)
    left.set_xlabel("Mean native advantage (nats / residue)", fontsize=10, color=INK, labelpad=10)
    axes_style(left); left.grid(False)
    epochs = np.array([1, 3, 5, 10, 20])
    for i, (curve, color) in enumerate(zip(data["curves"], COLORS)):
        means = [curve[str(e)]["mean_ecls_advantage"] for e in epochs]
        right.plot(epochs, means, color=color, lw=2, label=f"Seed {i+1} ({20261111+i})")
        for epoch, mean in zip(epochs, means):
            row = curve[str(epoch)]
            right.plot([epoch, epoch], row["ci95"], color=color, lw=.9, alpha=.32)
            right.scatter(epoch, mean, s=43, facecolors=color if row["gate_pass"] else "white", edgecolors=color, zorder=3, linewidths=1.5)
    right.axhline(0, color="#8F9FA7", lw=1)
    right.set_xticks(epochs); right.set_xlim(0, 21); right.set_ylim(-.18, .43)
    right.set_xlabel("Training epoch", fontsize=11, color=INK, labelpad=10)
    right.set_ylabel("Mean native advantage", fontsize=11, color=INK)
    right.legend(frameon=False, fontsize=9, loc="upper left")
    axes_style(right)
    fig.text(.055, .115, "AntiFold: 12/15 positive clusters. M3 gate passes: 2/3 seeds at epoch 10; 1/3 at epoch 20.", fontsize=11, color=INK)
    fig.text(.055, .065, "Intervals: stored 95% cluster-bootstrap CIs. Filled circles pass the full gate; open circles fail. M3 uses the homology-filtered arm.", fontsize=9, color="#586D79")
    save(fig, out, "ecls_replication_seeds")


def draw_affinity(data, out):
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.97, bottom=.23, top=.72, wspace=.17)
    fig.text(.055, .94, "The structural contrast does not track estimated affinity", fontsize=17, weight="bold", color=INK)
    fig.text(.055, .89, "508 public variants  |  two parent lineages  |  one antigen", fontsize=11, color="#586D79")
    for i, (ax, family, color) in enumerate(zip(axs, ("AAYL49", "AAYL51"), COLORS)):
        records = [r for r in data["affinity_records"] if r["family"] == family]
        x = np.array([r["ecls"] for r in records]); y = np.array([r["endpoint"] for r in records])
        rho = float(spearmanr(x, y).statistic)
        expected = data["affinity_decision"]["result"][family]
        assert len(records) == expected["n"]
        assert abs(rho - expected["spearman_ecls_endpoint"]) < 1e-10
        ax.scatter(x, y, s=16, c=color, alpha=.43, linewidths=0, rasterized=False)
        ax.set_title(f"{'AB'[i]}   {family}     n = {len(records)}     Spearman = {rho:+.4f}", loc="left", fontsize=11, color=INK, pad=17)
        ax.set_xlabel("ECLS (nats / residue; lower is favorable)", fontsize=10, color=INK, labelpad=10)
        axes_style(ax)
    axs[0].set_ylabel("AlphaSeq-derived affinity endpoint\n(higher is stronger)", fontsize=11, color=INK, labelpad=9)
    fig.text(.055, .09, "Endpoint: 9 - median(log10 Kd in nM). AF3-predicted parent backbones; retrospective evaluation.", fontsize=10, color="#586D79")
    fig.text(.055, .045, "These are public assay-derived estimates. No new SPR/BLI measurements or designed-binder validation are reported.", fontsize=10, color="#586D79")
    save(fig, out, "ecls_affinity_boundary")


def build(root=ROOT, archive_root=None):
    root = Path(root)
    if archive_root:
        root = Path(archive_root)
        data = read(root / "extension_figure_source_data.json")
        out = root / "manuscript/figures"
    else:
        data = collect(root)
        out = root / "publication/figures"
        dest = root / "release/ecls_v1/extension_figure_source_data.json"
        dest.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
    draw_replication(data, out)
    draw_affinity(data, out)
    return {"figures": 2, "formats": ["png", "pdf", "svg"], "model_forward_performed": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(archive_root=args.archive_root)))
