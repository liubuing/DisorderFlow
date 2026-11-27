"""Render the scored Fv backbone with PyMOL and plot the two archived ECLS endpoints."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
from PIL import Image
from pymol import cmd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/publication"
TEMPORAL = RESULTS / "h3_ecls_temporal_final_v1"
OUT = ROOT / "publication/figures/ecls_structure_evidence"
INK, GREY, TEAL, ORANGE = "#20323a", "#66777d", "#007f80", "#d37826"
CHAIN_COLORS = {"heavy": "#9caebf", "light": "#c8bbad", "loop": TEAL, "pep": ORANGE}


def unit(vector):
    return vector / np.linalg.norm(vector)


def molecular_views(record, directory):
    model = record["id"]
    pdb = TEMPORAL / "work" / model / "complex" / f"{model}_complex.pdb"
    lines = [line for line in pdb.read_text().splitlines() if line.startswith("ATOM")]
    xyz = np.array([[float(l[start:start+8]) for start in (30, 38, 46)] for l in lines])
    chain = np.array([l[21] for l in lines])
    resi = np.array([int(l[22:26]) for l in lines])
    ca = np.array([l[12:16].strip() == "CA" for l in lines])
    h3_ids = resi[ca & (chain == "H")][record["provenance"]["h3_indices"]]
    h3 = (chain == "H") & np.isin(resi, h3_ids)
    pep = chain == "P"
    assert h3_ids.size == len(record["native"]["sequence"])
    # Orient the variable domains side by side, with the binding site facing up.
    center = xyz[ca & ~pep].mean(0)
    up = unit(xyz[ca & h3].mean(0) - center)
    across = xyz[ca & (chain == "L")].mean(0) - xyz[ca & (chain == "H")].mean(0)
    right = unit(across - up * (across @ up))
    front = np.cross(right, up)
    if (xyz[pep].mean(0) - xyz[h3].mean(0)) @ front < 0:
        right, front = -right, -front
    # Look slightly down toward the binding site to expose the peptide.
    angle = np.deg2rad(28)
    basis = np.column_stack((right, up*np.cos(angle)-front*np.sin(angle),
                             up*np.sin(angle)+front*np.cos(angle)))
    coords = (xyz - center) @ basis
    oriented = [l[:30] + "".join(f"{v:8.3f}" for v in pos) + l[54:]
                for l, pos in zip(lines, coords, strict=True)]
    cmd.reinitialize()
    cmd.read_pdbstr("\n".join(oriented) + "\nEND\n", "fv")
    cmd.select("loop", "chain H and resi " + "+".join(map(str, h3_ids)))
    cmd.select("pep", "chain P")
    cmd.dss("fv")
    cmd.bg_color("white")
    cmd.set("orthoscopic", 1)
    cmd.set("ray_opaque_background", 1)
    cmd.set("ambient", .52)
    cmd.set("direct", .45)
    cmd.set("specular", .15)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("antialias", 2)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_loop_radius", .34)
    cmd.set("cartoon_discrete_colors", 1)
    for name, color in CHAIN_COLORS.items():
        cmd.set_color(name+"_color", matplotlib.colors.to_rgb(color))
    for sel, name in [("chain H", "heavy"), ("chain L", "light"), ("loop", "loop"), ("pep", "pep")]:
        cmd.color(name+"_color", sel)
    cmd.hide("everything")
    cmd.show("cartoon", "fv and not pep")
    cmd.show("sticks", "pep")
    cmd.set("stick_radius", .28)
    cmd.viewport(1200, 830)
    cmd.zoom("fv", buffer=1.0)
    overview_path = directory / "overview.png"
    cmd.png(str(overview_path), width=1600, height=1100, ray=1, quiet=1)
    overview = np.array(Image.open(overview_path).convert("RGB"))[80:-80, 120:-120]
    # Locate the highlighted atoms from the ray-traced image itself.
    r, g, b = overview.astype(float).transpose(2, 0, 1)
    colored = ((g-r > 30) & (b-r > 20)) | ((r-g > 45) & (g-b > 22))
    yy, xx = np.where(colored)
    bbox = (xx.min()-21, yy.min()-21, xx.max()+21, yy.max()+21)

    cmd.color("gray88", "(chain H or chain L) and not loop")
    cmd.hide("cartoon", "loop")
    cmd.set("cartoon_transparency", .63)
    cmd.show("sticks", "pep or loop")
    cmd.set("stick_radius", .22)
    cmd.turn("y", 48)
    cmd.turn("z", 57)
    cmd.zoom("pep or loop", buffer=0)
    detail_path = directory / "detail.png"
    cmd.png(str(detail_path), width=1600, height=1100, ray=1, quiet=1)
    detail = np.array(Image.open(detail_path).convert("RGB"))[65:-65, 94:-94]
    return overview, detail, bbox


def heading(fig, x, y, letter, title, subtitle):
    fig.text(x, y, letter, fontsize=13, weight="bold", va="baseline")
    fig.text(x+.035, y, title, fontsize=10, weight="bold", va="baseline")
    fig.text(x+.035, y-.035, subtitle, fontsize=7.6, color=GREY)


def axis_style(ax):
    ax.axvline(0, color="#87959b", ls=(0, (2, 2)), lw=.8, zorder=0)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#7f8c92")
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2.4, pad=3)


def estimate(ax, mean, ci, y, color, marker="o"):
    ax.errorbar(mean, y, xerr=[[mean-ci[0]], [ci[1]-mean]], fmt=marker, ms=5,
                color=color, elinewidth=1.4, capsize=2.5, zorder=3)


def main():
    temporal = json.loads((TEMPORAL / "results.json").read_text())
    ranks = json.loads((RESULTS / "h3_candidate_reranking_dev_v1/results.json").read_text())["aggregate"]
    record = min(temporal["results"], key=lambda row: row["id"])
    assert record["id"] == "pdb_00007rqr_A_B"
    with TemporaryDirectory() as tmp:
        overview, detail, (x0, y0, x1, y1) = molecular_views(record, Path(tmp))
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8, "pdf.fonttype":42,
                         "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK})
    fig = plt.figure(figsize=(7.45, 5.15), facecolor="white")
    heading(fig,.018,.952,"A","Antibody–peptide complex","PDB 7RQR  ·  variable domains used for scoring")
    heading(fig,.524,.952,"B","H3–peptide interface","Rotated view of the bound backbone atoms")
    a = fig.add_axes([.027,.548,.452,.345])
    b = fig.add_axes([.54,.548,.435,.345])
    for ax, img in [(a, overview), (b, detail)]:
        ax.imshow(img)
        ax.axis("off")
    line = "#73828a"
    a.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=line,ls=(0,(3,2)),lw=.85))
    b.add_patch(Rectangle((0,0),1,1,transform=b.transAxes,fill=False,edgecolor=line,lw=.7))
    for y, by in ((y0, 1), (y1, 0)):
        connector = ConnectionPatch((x1,y),(0,by),"data","axes fraction",axesA=a,axesB=b,
                                    color=line,ls=(0,(3,3)),lw=.6,clip_on=False)
        fig.add_artist(connector)
    labels = ["Heavy chain", "Light chain", "H3", "Peptide"]
    handles = [Line2D([],[],color=c,lw=3,solid_capstyle="round",label=l)
               for c,l in zip(CHAIN_COLORS.values(), labels, strict=True)]
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,.513),frameon=False,ncol=4,
               handlelength=1.5,columnspacing=1.85)

    heading(fig,.018,.44,"C","Native H3 recognition","15 antigen clusters  ·  temporal holdout")
    heading(fig,.524,.44,"D","Native rank among candidates","7 development clusters  ·  3 generators")
    ax = fig.add_axes([.118,.13,.352,.214])
    values = sorted(row["mean_ecls_advantage"] for row in temporal["inference_units"])
    # Pack nearby points into rows while preserving the exact horizontal coordinate.
    rows = [[] for _ in range(7)]
    offsets = [0,.14,-.14,.28,-.28,.42,-.42]
    for v in values:
        idx = next(i for i,row in enumerate(rows) if not row or v-row[-1]>.029)
        rows[idx].append(v)
        ax.plot(v,1+offsets[idx],"o",ms=4.6,color=TEAL if v>0 else "#8a7264",
                markeredgecolor="white",markeredgewidth=.35)
    aggregate = temporal["aggregate"]
    mean = aggregate["mean_ecls_advantage"]
    ci = aggregate["ecls_advantage_mean_ci95"]
    estimate(ax,mean,ci,0,INK,"D")
    ax.set(ylim=(-.46,1.6),xlim=(-.28,.67),yticks=[1,0],yticklabels=["Clusters","Mean"],
           xticks=[-.2,0,.2,.4,.6],xlabel="Native advantage (nats per residue)")
    axis_style(ax)
    ax = fig.add_axes([.681,.13,.285,.214])
    for y, key in enumerate(["bfn","esm_if","proteinmpnn"]):
        row=ranks["generators"][key]
        estimate(ax,row["mean_gain"],row["gain_ci95"],y,"#506f83")
    estimate(ax,ranks["overall_mean_gain"],ranks["overall_gain_ci95"],3,INK,"D")
    ax.axhline(2.5,color="#d7dfe2",lw=.6)
    ax.set(ylim=(3.5,-.5),xlim=(-.72,1),yticks=range(4),
           yticklabels=["BFN","ESM-IF","ProteinMPNN","Pooled"],
           xticks=[-.5,0,.5,1],xlabel="Change in normalized native rank")
    axis_style(ax)
    for x,m,interval in [(.053,mean,ci),(.559,ranks["overall_mean_gain"],ranks["overall_gain_ci95"])]:
        summary = f"Mean {m:+.3f}   (95% CI {interval[0]:.3f} to {interval[1]:.3f})"
        fig.text(x,.028,summary,fontsize=7.5,weight="bold")
    for ext in ["pdf","png"]:
        fig.savefig(OUT.with_suffix("."+ext),dpi=450,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
