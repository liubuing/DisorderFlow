"""Audit the public Desai et al. clone 97 data without executing the authors' notebooks."""

import csv
import hashlib
import io
import itertools
import json
import os
import statistics
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import curve_fit

from audit_desai_abeta_screen_scores import screening_audit


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "50c9a2c3ee4c35515f1f7bbe134ed2fb0b675785"
ARCHIVE = ROOT / "results/desai_abeta_external_v1/source" / (COMMIT + ".zip")
OUTPUT = ROOT / "experiments/desai_abeta_external_v1/evaluation.json"
PREFIX = f"druglike-abeta-antibodies-{COMMIT}/"
FAMILY = ("97", "97A3", "97A5", "97A7", "97A34", "97A35")
CONTROLS = ("aducanumab", "crenezumab")


def curve(dose, top, bottom, ec50):
    return bottom + (top - bottom) * dose / (dose + ec50)


def read_worksheet(archive, filename):
    return load_workbook(io.BytesIO(archive.read(PREFIX + "data/" + filename)),
                         read_only=True, data_only=True)


def refit_fibril_curves(archive):
    table = archive.read(PREFIX + "results/Figure-3-Fits.csv").decode("utf-8-sig")
    reference = {row[""]: row for row in csv.DictReader(io.StringIO(table))}
    names = FAMILY + CONTROLS
    if set(reference) != set(names):
        raise ValueError("Unexpected Figure 3 fit identifiers")
    workbook = read_worksheet(archive, "97_maturation_fibril_binding.xlsx")
    try:
        if "(nM)" not in workbook["AXES LABEL"]["A1"].value:
            raise ValueError("Unexpected antibody concentration unit")
        estimates = {name: [] for name in names}
        for sheet in ("Rep 1", "Rep 2"):
            headings, *body = workbook[sheet].values
            if [str(cell) for cell in headings[1:]] != list(names):
                raise ValueError(f"Unexpected clone columns in {sheet}")
            values = np.array([r for r in body if any(cell is not None for cell in r)], dtype=float)
            doses = values[:, 0]
            if (values.shape != (8, 9) or not np.isfinite(values).all()
                    or len(set(doses)) != 8 or min(doses) <= 0):
                raise ValueError(f"Invalid dose or response in {sheet}")
            for i, name in enumerate(names, start=1):
                params, _ = curve_fit(curve, doses, values[:, i], bounds=([0, 0, 0], [2000, 2000, 100]))
                estimates[name].append(float(params[2]))
    finally:
        workbook.close()
    rows = {}
    for name, values in estimates.items():
        mean = float(reference[name]["EC50"])
        sd = float(reference[name]["EC50_std"])
        rows[name] = {"role": "clinical_control" if name in CONTROLS else
                      ("parent" if name == "97" else "selected_variant"),
                      "reported_mean_nM": mean, "reported_sample_sd_nM": sd,
                      "refit_independent_replicates_nM": values,
                      "absolute_mean_difference_nM": abs(statistics.mean(values) - mean),
                      "absolute_sd_difference_nM": abs(statistics.stdev(values) - sd)}
        if max(rows[name]["absolute_mean_difference_nM"], rows[name]["absolute_sd_difference_nM"]) > 1e-4:
            raise ValueError(f"Independent fit differs from published results for {name}")
    reversals = []
    for a, b in itertools.combinations(FAMILY, 2):
        if (estimates[a][0] - estimates[b][0]) * (estimates[a][1] - estimates[b][1]) < 0:
            reversals.append([a, b])
    return {"unit": "nM antibody, apparent EC50 for binding to immobilized human Aβ fibrils",
            "assay": "IgG1, microsphere flow cytometry; two independent dose-response fits",
            "doses_per_curve": 8, "curves": 16, "rows": rows,
            "within_family_pair_count": len(list(itertools.combinations(FAMILY, 2))),
            "within_family_replicate_order_reversals": reversals}


def endpoint_inventory(archive):
    inventory = {}
    for filename, endpoint in (
        ("97_maturation_monomer_competition.xlsx", "percent antibody bound in competition"),
        ("97_maturation_SMP_binding.xlsx", "non-specific binding readout"),
    ):
        workbook = read_worksheet(archive, filename)
        try:
            header = next(workbook["RAW DATA"].values)
            known = set(FAMILY[1:]) | set(CONTROLS) | {"97 WT", "emibetuzumab", "elotuzumab"}
            names = [h for h in header[1:] if h in known]
            if not (set(FAMILY[1:]) | {"97 WT"}).issubset(names):
                raise ValueError(f"Missing clone 97 measurements in {filename}")
            inventory[filename] = {"endpoint": endpoint, "clone_columns": names,
                                   "included_in_fibril_ranking": False}
        finally:
            workbook.close()
    return inventory


def main():
    with ZipFile(ARCHIVE) as archive:
        if archive.comment.decode("ascii") != COMMIT:
            raise ValueError("Downloaded archive is not the recorded author commit")
        files = [n for n in archive.namelist() if n.startswith(PREFIX) and not n.endswith("/")]
        coordinates = [n for n in files if n.lower().endswith((".pdb", ".cif", ".mmcif", ".bcif"))]
        result = {
            "source_commit": COMMIT, "doi": "10.3389/fimmu.2025.1655893",
            "source_archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            "classification": "external retrospective measurement and input-coverage audit",
            "fibril_binding": refit_fibril_curves(archive),
            "other_measured_endpoints": endpoint_inventory(archive),
            "screening_vs_measurement": screening_audit(archive),
            "applicability": {"varied_regions": ["H1", "L2"], "H3_varied": False,
                              "author_archive_coordinate_files": coordinates,
                              "fixed_parent_H3_composition": "identical across the six family members",
                              "fixed_parent_H3_contacts": "would tie for any shared valid geometry; no matched coordinates supplied or scores computed",
                              "replication_of_modified_peptide_SPR_result": "not evaluable",
                              "new_4HIX_blind_measurements": 0},
        }
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                            dir=OUTPUT.parent) as tmp:
        tmp.write(payload)
    try:
        os.replace(tmp.name, OUTPUT)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print(OUTPUT)


if __name__ == "__main__":
    main()
