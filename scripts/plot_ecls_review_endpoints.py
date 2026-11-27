"""Draw the development-pool and measured-lineage panels for the ECLS review manuscript."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import spearmanr

from plot_ecls_rank_diagnostics import ROOT, INK, TEAL, RUST


def draw_retrieval():
    source = ROOT / "release/ecls_v1/prepared/candidate_results.json"
    groups = json.loads(source.read_text(encoding="utf-8"))["aggregate"]["generators"]
    keys = ["bfn", "esm_if", "proteinmpnn"]
    labels = ["BFN", "ESM-IF", "ProteinMPNN"]
    clusters = sorted((r["unit"] for r in groups[keys[0]]["units"]), key=lambda x: int(x[1:]))
    columns = []
    for key in keys:
        rows = {r["unit"]: r for r in groups[key]["units"]}
        assert rows.keys() == set(clusters)
        gains = np.array([rows[c]["ecls_nnr"] - rows[c]["complex_nll_nnr"] for c in clusters])
        np.testing.assert_allclose(gains, [rows[c]["gain"] for c in clusters])
        np.testing.assert_allclose(np.mean(gains), groups[key]["mean_gain"])
        columns.append(gains)
    matrix = np.column_stack(columns)
    plt.rcParams.update({"font.size": 8.4, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig = plt.figure(figsize=(7.35, 3.05))
    fig.text(.018,.924,"A   Native rank under each score",fontsize=10.2,weight="bold")
    fig.text(.522,.924,"B   Rank change by antigen cluster",fontsize=10.2,weight="bold")
    ax = fig.add_axes([.15,.26,.30,.52])
    for y,key in enumerate(keys):
        a, b = (groups[key][k] for k in ("mean_complex_nll_nnr","mean_ecls_nnr"))
        ax.plot([a,b],[y,y],lw=1.8,color="#98a8af")
        ax.scatter(a,y,s=46,facecolor="white",edgecolor=INK,linewidth=1.3,zorder=3)
        ax.scatter(b,y,s=39,marker="D",color=TEAL,zorder=3)
    ax.set(xlim=(-.065,1.065),ylim=(2.45,-.45),xticks=[0,.5,1],yticks=range(3),yticklabels=labels,
           xlabel="Mean normalized rank (1 = first)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",color="#dce3e6",linewidth=.65)
    ax.set_axisbelow(True)
    handles = [Line2D([],[],ls="",marker="o",mfc="white",mec=INK,label="Full-complex NLL"),
               Line2D([],[],ls="",marker="D",color=TEAL,label="ECLS")]
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.24,.055),frameon=False,ncol=2,handletextpad=.3)
    ax = fig.add_axes([.615,.115,.355,.69])
    cmap = LinearSegmentedColormap.from_list("rank_change",[RUST,"#f7f8f7",TEAL])
    ax.imshow(matrix,vmin=-1,vmax=1,cmap=cmap,aspect="auto")
    for i, row in enumerate(matrix):
        for j,value in enumerate(row):
            ax.text(j,i,f"{value:+.2f}" if value else "0",ha="center",va="center",
                    fontsize=8.6,color="white" if abs(value)>.7 else INK)
    ax.set(xticks=range(3),xticklabels=labels,yticks=range(len(clusters)),yticklabels=clusters)
    ax.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,length=0)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(-.5,3,1), minor=True)
    ax.set_yticks(np.arange(-.5,len(clusters),1), minor=True)
    ax.grid(which="minor",color="white",lw=1.2)
    ax.tick_params(which="minor",length=0)
    fig.text(.793,.042,"ECLS rank − full-complex rank",ha="center")
    out = ROOT / "publication/figures/ecls_cluster_retrieval"
    for ext in ("png","pdf"):
        fig.savefig(out.with_suffix("."+ext),dpi=400,facecolor="white")
    plt.close(fig)


def draw_affinity():
    families = json.loads((ROOT / "release/ecls_v1/depth_figure_source_data.json").read_text())["affinity_flatness"]
    records = json.loads((ROOT / "results/ecls_cross_arch_v1/aayl_m3/scores.json").read_text())["records"]
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.19, top=.80, wspace=.15)
    for ax, (name, summary), letter, color in zip(axes, families.items(), "AB", [TEAL,"#925817"], strict=True):
        points = [r for r in records if r["family"] == name]
        x, y = np.array([(r["ecls"],r["endpoint"]) for r in points]).T
        assert len(x) == summary["n"]
        np.testing.assert_allclose(spearmanr(x,y).statistic, summary["rho"])
        bins = summary["bins"]
        centers = [v["ecls_center"] for v in bins]
        low, high = np.array([v["median_ci95"] for v in bins]).T
        ax.scatter(x,y,s=8,alpha=.30,color=color,linewidths=0)
        ax.axhline(summary["grand_median_endpoint"],linestyle="--",color="#68787e",linewidth=.8)
        ax.fill_between(centers,low,high,color=color,alpha=.16,linewidth=0)
        ax.plot(centers,[v["endpoint_median"] for v in bins],"-o",ms=3,lw=1.4,color=color)
        lo, hi = summary["rho_ci95"]
        ax.text(0,1.19,f"{letter}   {name}  ·  {len(x)} variants",transform=ax.transAxes,weight="bold",fontsize=10.2)
        ax.text(0,1.06,f"ρ = {summary['rho']:+.4f}   (95% CI {lo:+.3f} to {hi:+.3f})",transform=ax.transAxes)
        ax.spines[["right","top"]].set_visible(False)
        ax.set(xlim=(-.49,.30),ylim=(2.3,9.5),xticks=[-.4,-.2,0,.2],yticks=[3,5,7,9],
               xlabel="ECLS (nats per H3 residue)")
    axes[0].set_ylabel("AlphaSeq affinity endpoint")
    out = ROOT / "publication/figures/ecls_lineage_affinity"
    for ext in ("png","pdf"):
        fig.savefig(out.with_suffix("."+ext),dpi=400,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw_retrieval()
    draw_affinity()
