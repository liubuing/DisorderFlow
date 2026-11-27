"""Depth figures: flatness-redrawn affinity boundary + perturbation-class gradient.

Reads saved evidence only; no model inference, no rescoring, no frozen-file edits.
Outputs NEW figure names into publication/figures/ (originals untouched) and a
provenance JSON (depth_figure_source_data.json) into release/ecls_v1/.

Figure 1 (ecls_affinity_flatness_v2): faint scatter + 7 quantile-bin median trend
with 95% variant-bootstrap ribbons + grand-median flat reference + rho bootstrap CI.
Figure 2 (ecls_control_gradient): Panel A native-advantage forest across control
classes (temporal shuffles vs development double-swaps); Panel B within-lineage
pair accuracy for six saved models against the 0.5 chance line.

Run: python scripts/plot_ecls_depth_figures.py
"""
from __future__ import annotations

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
GRAY = "#B8C5CC"
GRID = "#E8ECEF"
MUTED = "#586D79"
AXIS = "#8F9FA7"
BOOT_SEED = 20260916
BOOT_REPS = 2000
N_BINS = 7

SOURCES = {
    "affinity": "results/ecls_cross_arch_v1/aayl_m3/scores.json",
    "affinity_decision": "results/ecls_cross_arch_v1/decision_aayl_m3.json",
    "temporal_final": "results/publication/h3_ecls_temporal_final_v1/results.json",
    "hard_controls": "results/ecls_hard_controls_scored_v1/report.json",
    "low_order": "results/aayl_low_order_v2/report.json",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def axes_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color(GRAY)
    ax.tick_params(colors=INK, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=.6, zorder=0)


def save(fig, out, name):
    for extension in ("png", "pdf", "svg"):
        meta = {"CreationDate": None, "ModDate": None} if extension == "pdf" else {"Date": None} if extension == "svg" else None
        fig.savefig(out / f"{name}.{extension}", dpi=350, facecolor="white", metadata=meta)
    plt.close(fig)


def collect(root):
    src = {k: read(root / p) for k, p in SOURCES.items()}
    records = src["affinity"]["records"]
    decision = src["affinity_decision"]["result"]
    families = {}
    rng = np.random.default_rng(BOOT_SEED)
    for family in ("AAYL49", "AAYL51"):
        rows = [r for r in records if r["family"] == family]
        x = np.array([r["ecls"] for r in rows])
        y = np.array([r["endpoint"] for r in rows])
        rho = float(spearmanr(x, y).statistic)
        assert len(rows) == decision[family]["n"]
        assert abs(rho - decision[family]["spearman_ecls_endpoint"]) < 1e-10
        # rho bootstrap CI (variant resampling, descriptive)
        n = len(x)
        rho_boot = np.empty(BOOT_REPS)
        for b in range(BOOT_REPS):
            idx = rng.integers(0, n, n)
            rho_boot[b] = spearmanr(x[idx], y[idx]).statistic
        rho_ci = [float(np.quantile(rho_boot, q)) for q in (.025, .975)]
        # quantile bins of ECLS -> median endpoint + bootstrap CI of the median
        edges = np.quantile(x, np.linspace(0, 1, N_BINS + 1))
        edges[0] -= 1e-9
        edges[-1] += 1e-9
        bin_id = np.clip(np.digitize(x, edges[1:-1]), 0, N_BINS - 1)
        bins = []
        for b in range(N_BINS):
            mask = bin_id == b
            xb, yb = x[mask], y[mask]
            med = float(np.median(yb))
            boot = np.array([np.median(yb[rng.integers(0, len(yb), len(yb))]) for _ in range(BOOT_REPS)])
            bins.append({
                "n": int(mask.sum()),
                "ecls_center": float(np.median(xb)),
                "endpoint_median": med,
                "median_ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            })
        families[family] = {
            "n": n, "rho": rho, "rho_ci95": rho_ci,
            "grand_median_endpoint": float(np.median(y)),
            "bins": bins, "x": x.tolist(), "y": y.tolist(),
        }
    # tier 1: temporal hold-out clusters
    agg = src["temporal_final"]["aggregate"]
    units = src["temporal_final"]["inference_units"]
    tier1 = [float(u["mean_ecls_advantage"]) for u in units]
    assert abs(np.mean(tier1) - agg["mean_ecls_advantage"]) < 1e-5
    assert len(tier1) == agg["n_inference_units"] == 15
    # tier 2: hard controls components
    hc = src["hard_controls"]
    tier2 = [float(c["mean_native_advantage"]) for c in hc["components"]]
    assert abs(np.mean(tier2) - hc["mean_native_advantage"]) < 1e-9
    assert len(tier2) == hc["component_count"] == 6
    # tier 3: within-lineage metrics. "all" stratum comes from the official
    # primary selection (budget=all, seed=20260916); the non-overlapping-pair
    # stratum exists only in the full metrics list at the same budget/seed.
    primary = [m for m in src["low_order"]["primary"] if m["budget"] == "all" and m["seed"] == 20260916]
    seen = {(m["family"], m["model"], m["stratum"]): m for m in primary}
    for m in src["low_order"]["metrics"]:
        if m["budget"] == "all" and m["seed"] == 20260916:
            seen.setdefault((m["family"], m["model"], m["stratum"]), m)
    for m in src["low_order"]["metrics"]:
        key = (m["family"], m["model"], m["stratum"])
        if key in seen and m["budget"] == "all" and m["seed"] == 20260916:
            for field in ("pair_accuracy", "spearman", "n_pairs", "n"):
                assert seen[key].get(field) == m.get(field)
    models = ["ECLS", "negative_complex_NLL", "negative_apo_NLL",
              "position_ridge", "position_rbf", "esm2_ridge"]
    tier3 = {}
    for family in ("AAYL49", "AAYL51"):
        row = seen[(family, "ECLS", "nonoverlapping_replicate_ranges")]
        tier3[family] = {
            "n_pairs": row["n_pairs"], "total_pairs": row["total_pairs"],
            "pair_accuracy": {mo: seen[(family, mo, "nonoverlapping_replicate_ranges")]["pair_accuracy"] for mo in models},
            "spearman_all": seen[(family, "ECLS", "all")]["spearman"],
            "n_all": seen[(family, "ECLS", "all")]["n"],
            "selection": "budget=all, seed=20260916 (protocol primary condition)",
        }
    return {
        "schema_version": 1,
        "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in SOURCES.values()},
        "bootstrap": {"seed": BOOT_SEED, "reps": BOOT_REPS, "unit": "variant (descriptive, not cluster inference)"},
        "affinity_flatness": {f: {k: v for k, v in d.items() if k not in ("x", "y")} for f, d in families.items()},
        "gradient": {
            "tier1": {"values": tier1, "mean": agg["mean_ecls_advantage"],
                      "ci95": agg["ecls_advantage_mean_ci95"],
                      "positive": int(round(agg["fraction_positive_ecls_advantage"] * 15)),
                      "evidence": "frozen temporal hold-out, 15 antigen clusters, 10000 cluster bootstrap"},
            "tier2": {"values": tier2, "mean": hc["mean_native_advantage"],
                      "ci95": hc["descriptive_component_bootstrap_95_interval"],
                      "positive": hc["positive_components"],
                      "evidence": "development only, six previously inspected components, descriptive component bootstrap"},
            "tier3": tier3,
        },
        "model_forward_performed": False,
        "scope": "saved-score redraw; frozen results and original figures untouched; no binding/affinity/design claim",
    }, families


def draw_flatness(families, out):
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.97, bottom=.27, top=.70, wspace=.17)
    fig.text(.055, .94, "The structural contrast does not track estimated affinity", fontsize=17, weight="bold", color=INK)
    fig.text(.055, .89, "508 public variants  |  two parent lineages  |  one antigen  |  binned medians with 95% bootstrap intervals",
             fontsize=11, color=MUTED)
    for i, (ax, family, color) in enumerate(zip(axs, ("AAYL49", "AAYL51"), COLORS)):
        d = families[family]
        x = np.array(d["x"]); y = np.array(d["y"])
        ax.scatter(x, y, s=13, c=color, alpha=.20, linewidths=0, zorder=2)
        centers = np.array([b["ecls_center"] for b in d["bins"]])
        meds = np.array([b["endpoint_median"] for b in d["bins"]])
        lo = np.array([b["median_ci95"][0] for b in d["bins"]])
        hi = np.array([b["median_ci95"][1] for b in d["bins"]])
        order = np.argsort(centers)
        ax.fill_between(centers[order], lo[order], hi[order], color=color, alpha=.16, zorder=3, linewidth=0)
        ax.plot(centers[order], meds[order], color=color, lw=2, zorder=4)
        ax.scatter(centers, meds, s=26, c=color, edgecolors="white", linewidths=.6, zorder=5)
        gm = d["grand_median_endpoint"]
        ax.axhline(gm, color=AXIS, lw=1.1, ls=(0, (4, 3)), zorder=1)
        ax.text(.985, gm, "grand median  ", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=8.5, color=MUTED)
        rho_lo, rho_hi = d["rho_ci95"]
        ax.set_title(f"{'AB'[i]}   {family}     n = {d['n']}     ρ = {d['rho']:+.3f}  [{rho_lo:+.3f}, {rho_hi:+.3f}]",
                     loc="left", fontsize=10.5, color=INK, pad=17)
        ax.set_xlabel("ECLS (nats / residue; lower is favorable)", fontsize=10, color=INK, labelpad=10)
        axes_style(ax)
    axs[0].set_ylabel("AlphaSeq-derived affinity endpoint\n(higher is stronger)", fontsize=11, color=INK, labelpad=9)
    fig.text(.055, .155, "Trend: median endpoint in 7 ECLS quantile bins; ribbons = 95% variant-bootstrap CIs of the median "
             f"({BOOT_REPS:,} resamples, seed {BOOT_SEED}).",
             fontsize=9.5, color=MUTED)
    fig.text(.055, .11, "ρ intervals use the same variant resampling (descriptive, not cluster inference). "
             "Endpoint: 9 − median(log10 Kd in nM).",
             fontsize=9.5, color=MUTED)
    fig.text(.055, .065, "AF3-predicted parent backbones; retrospective evaluation of public assay-derived estimates.",
             fontsize=9.5, color=MUTED)
    fig.text(.055, .02, "No new SPR/BLI measurements or designed-binder validation are reported.",
             fontsize=9.5, color=MUTED)
    save(fig, out, "ecls_affinity_flatness_v2")


def draw_gradient(data, out):
    g = data["gradient"]
    fig = plt.figure(figsize=(11.8, 6.0))
    fig.text(.055, .945, "Native advantage contracts toward zero for near-native controls", fontsize=17, weight="bold", color=INK)
    fig.text(.055, .898, "Composition shuffles → double-residue swaps → within-lineage variants  |  saved-score analysis, no model inference",
             fontsize=11, color=MUTED)
    fig.text(.055, .815, "A", weight="bold", fontsize=15, color=INK)
    fig.text(.08, .815, "Native advantage by control class", fontsize=12, color=INK)
    fig.text(.585, .815, "B", weight="bold", fontsize=15, color=INK)
    fig.text(.61, .815, "Within-lineage variant ranking", fontsize=12, color=INK)

    # ---- Panel A: forest across control classes ----
    ax = fig.add_axes([.235, .30, .265, .44])
    ax.axvline(0, color=AXIS, lw=1)
    tiers = [
        (1, g["tier1"], COLORS[0], "Composition shuffles\n15 temporal clusters"),
        (0, g["tier2"], COLORS[1], "Near-native double swaps\n6 development components"),
    ]
    for y, tier, color, _label in tiers:
        vals = np.sort(tier["values"])
        yy = y + np.linspace(-.17, .17, len(vals))
        ax.scatter(vals, yy, s=24, c=color, alpha=.8, linewidths=0, zorder=3)
        mean, (lo, hi) = tier["mean"], tier["ci95"]
        ax.plot([lo, hi], [y, y], color=INK, lw=2.2, zorder=4)
        passes = lo > 0
        ax.scatter(mean, y, marker="D", s=64, facecolors=INK if passes else "white",
                   edgecolors=INK, linewidths=1.5, zorder=5)
        ax.text(mean, y + .33, f"{mean:.3f}  [{lo:.3f}, {hi:.3f}]", ha="center", fontsize=9, color=INK)
        ax.text(.70, y, f"{tier['positive']}/{len(vals)} positive\nCI {'excludes' if passes else 'includes'} 0",
                va="center", fontsize=9, color=MUTED)
    ax.set_yticks([1, 0], [t[3] for t in tiers])
    ax.tick_params(axis="y", labelsize=9.5, length=0)
    ax.set_xlim(-.32, .95); ax.set_ylim(-.6, 1.62)
    ax.set_xlabel("Mean native advantage (nats / residue)", fontsize=10, color=INK, labelpad=10)
    axes_style(ax); ax.grid(False)
    ax.grid(axis="x", color=GRID, linewidth=.6, zorder=0)

    # ---- Panel B: pair accuracy vs chance ----
    ax = fig.add_axes([.665, .30, .29, .44])
    models = ["ECLS", "negative_complex_NLL", "negative_apo_NLL",
              "position_ridge", "position_rbf", "esm2_ridge"]
    names = ["ECLS", "−NLL (complex)", "−NLL (apo)", "Position ridge", "Position RBF", "ESM-2 ridge"]
    t3 = g["tier3"]
    ax.axvline(.5, color=AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(.5, -.42, "chance", ha="center", va="center", fontsize=8.5, color=MUTED)
    for i, mo in enumerate(models):
        y = len(models) - 1 - i
        v49 = t3["AAYL49"]["pair_accuracy"][mo]
        v51 = t3["AAYL51"]["pair_accuracy"][mo]
        ax.plot([v49, v51], [y, y], color=GRAY, lw=1.2, zorder=2)
        size = 62 if mo == "ECLS" else 40
        ax.scatter(v49, y, s=size, c=COLORS[0], edgecolors="white", linewidths=.7, zorder=3,
                   label="AAYL49" if i == 0 else None)
        ax.scatter(v51, y, s=size, c=COLORS[1], edgecolors="white", linewidths=.7, zorder=3,
                   label="AAYL51" if i == 0 else None)
        if mo == "ECLS":
            ax.text(v49, y + .14, f"{v49:.3f}", ha="center", va="bottom", fontsize=8.5, color=COLORS[0])
            ax.text(v51, y + .14, f"{v51:.3f}", ha="center", va="bottom", fontsize=8.5, color=COLORS[1])
    ax.set_yticks(range(len(models)), list(reversed(names)))
    ax.tick_params(axis="y", labelsize=9.5, length=0)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_xlim(.30, .665); ax.set_ylim(-.55, 5.62)
    ax.set_xlabel("Pair accuracy (higher = better endpoint ordering)", fontsize=10, color=INK, labelpad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes_style(ax); ax.grid(False)
    ax.grid(axis="x", color=GRID, linewidth=.6, zorder=0)

    fig.text(.055, .175, "A: filled diamond = 95% CI excludes zero; open diamond = CI includes zero. "
             "Tier 1 CI: 10,000 cluster bootstrap, frozen temporal hold-out (15 antigen clusters).",
             fontsize=9.5, color=INK)
    fig.text(.055, .135, "Tier 2: six previously inspected development components; descriptive component-bootstrap CI; "
             "three scoring seeds are sensitivity checks, not biological replicates.",
             fontsize=9, color=MUTED)
    fig.text(.055, .095, "B: pair accuracy on non-overlapping replicate-range pairs "
             f"({t3['AAYL49']['n_pairs']:,} / {t3['AAYL51']['n_pairs']:,}); baselines at full training budget (protocol primary). "
             "Two measured lineages, development only.",
             fontsize=9, color=MUTED)
    fig.text(.055, .055, f"ECLS Spearman ρ = {t3['AAYL49']['spearman_all']:+.3f} (AAYL49, n = {t3['AAYL49']['n_all']}) / "
             f"{t3['AAYL51']['spearman_all']:+.3f} (AAYL51, n = {t3['AAYL51']['n_all']}) on all triples; "
             "replicate ranges are empirical, not confidence intervals.",
             fontsize=9, color=MUTED)
    fig.text(.055, .015, "All controls test fixed-backbone sequence compatibility, not binding specificity; "
             "near-native controls carry no binding labels. No affinity or design claim is made.",
             fontsize=9, color=MUTED)
    save(fig, out, "ecls_control_gradient")


def build(root=ROOT):
    root = Path(root)
    data, families = collect(root)
    out = root / "publication/figures"
    out.mkdir(parents=True, exist_ok=True)
    dest = root / "release/ecls_v1/depth_figure_source_data.json"
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
    draw_flatness(families, out)
    draw_gradient(data, out)
    return {"figures": 2, "formats": ["png", "pdf", "svg"], "model_forward_performed": False,
            "provenance": str(dest)}


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False))