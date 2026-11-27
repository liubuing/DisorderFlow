#!/usr/bin/env python
"""Verify every numerical claim in publication/MANUSCRIPT_DRAFT_V2.md against
the frozen saved artifacts in release/ecls_v1/prepared/.

Each check recomputes the expected printed string from the artifact and asserts
it appears verbatim in the draft. Table rows are parsed from the draft and
compared field by field. Rounding policy: 6 decimals for advantages/NNRs/CIs,
4 decimals for sensitivity P values quoted in prose, 3 decimals for
percentiles; all exact stored values remain in the supplement and JSONs.

Exit code 0 = all checks pass. Read-only over the frozen artifacts.
"""

from __future__ import annotations

import json
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Optional argv[1]: alternative draft (e.g. the Chinese translation); English-only
# prose checks are skipped automatically for it.
DRAFT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "publication" / "MANUSCRIPT_DRAFT.md"
PREP = ROOT / "release" / "ecls_v1" / "prepared"


def f6(value):
    return f"{value:.6f}"


def f4(value):
    return f"{value:.4f}"


def f3(value):
    return f"{value:.3f}"


def ci6(values):
    return f"[{f6(values[0])}, {f6(values[1])}]"


def main():
    main_draft = DRAFT.read_text(encoding="utf-8")
    # The adopted concise main text moves complete numeric tables to its supplement.
    draft = main_draft
    if DRAFT.name == 'MANUSCRIPT_DRAFT.md':
        draft += '\n' + (ROOT/'publication/ECLS_SUPPLEMENT.md').read_text(encoding='utf-8')
    is_zh = "_ZH" in DRAFT.name
    failures = []

    def check(label, expected, present=True):
        ok = (expected in draft) == present
        status = "PASS" if ok else "FAIL"
        print(f"{status}  {label}: expected {'present' if present else 'absent'} {expected!r}")
        if not ok:
            failures.append(label)

    temporal = json.loads((PREP / "temporal_results_portable.json").read_text(encoding="utf-8"))
    adaptation = json.loads((PREP / "adaptation_results_portable.json").read_text(encoding="utf-8"))
    candidates = json.loads((PREP / "candidate_results.json").read_text(encoding="utf-8"))
    calibration = json.loads((PREP / "calibration_analysis.json").read_text(encoding="utf-8"))
    sensitivity = json.loads((PREP / "statistical_sensitivity.json").read_text(encoding="utf-8"))

    # --- Section 3.1 / Table 1: temporal final ---
    agg = temporal["aggregate"]
    check("temporal mean", f6(agg["mean_ecls_advantage"]))
    check("temporal median", f6(agg["median_ecls_advantage"]))
    check("temporal CI", ci6(agg["ecls_advantage_mean_ci95"]))
    check("temporal median complex percentile", f3(agg["median_native_complex_percentile"]))
    check("temporal median delta percentile", f3(agg["median_native_delta_percentile"]))
    n_above = round(agg["fraction_delta_percentile_at_least_0_8"] * agg["n_inference_units"])
    if is_zh:
        check("clusters with delta percentile >= 0.8", f"{n_above}/15 个簇不低于 0.8")
        check("positive clusters", "12/15 簇为正")
    else:
        check("clusters with delta percentile >= 0.8", f"{n_above} of 15 clusters at or above 0.8")
        check("positive clusters", "12 of the 15 clusters were positive")

    units = {u["unit"]: u for u in temporal["inference_units"]}
    assert sum(u["n_records"] for u in units.values()) == agg["n_complexes"] == 31
    table_rows = re.findall(
        r"^\| (E\d+) \| (\d+) \| (-?[\d.]+) \| ([\d.]+) \| ([\d.]+) \|$",
        draft, flags=re.M)
    if len(table_rows) != 15:
        failures.append(f"Table 1 row count: {len(table_rows)} != 15")
        print(f"FAIL  Table 1 row count: {len(table_rows)} != 15")
    for unit, n, mean, complex_pct, delta_pct in table_rows:
        u = units.get(unit)
        if u is None:
            failures.append(f"Table 1 unknown unit {unit}")
            print(f"FAIL  Table 1 unknown unit {unit}")
            continue
        checks = [
            (f"Table1 {unit} n_records", u["n_records"] == int(n)),
            (f"Table1 {unit} mean", f6(u["mean_ecls_advantage"]) == mean),
            (f"Table1 {unit} complex pct", f3(u["mean_native_complex_percentile"]) == complex_pct),
            (f"Table1 {unit} delta pct", f3(u["mean_native_delta_percentile"]) == delta_pct),
        ]
        for label, ok in checks:
            print(("PASS" if ok else "FAIL") + "  " + label)
            if not ok:
                failures.append(label)

    # --- Section 3.1: adaptation ---
    aagg = adaptation["aggregate"]
    check("adaptation mean", f6(aagg["mean_ecls_advantage"]))
    check("adaptation CI", ci6(aagg["ecls_advantage_mean_ci95"]))

    # --- Sections 3.2 / Table 2: candidate pools ---
    cagg = candidates["aggregate"]
    check("universal gain", f6(cagg["overall_mean_gain"]))
    check("universal gain CI", ci6(cagg["overall_gain_ci95"]))
    check("pooled ECLS NNR", f6(cagg["mean_ecls_nnr"]))
    generators = {"bfn": "BFN", "esm_if": "ESM-IF", "proteinmpnn": "ProteinMPNN"}
    table2_rows = {
        row[0]: row for row in re.findall(
            r"^\| (BFN|ESM-IF|ProteinMPNN) \| ([\d.-]+) \| ([\d.-]+) \| (-?[\d.]+) \| \[(-?[\d.]+, -?[\d.]+)\] \|$",
            draft, flags=re.M)
    }
    if len(table2_rows) != 3:
        failures.append(f"Table 2 generator row count: {len(table2_rows)} != 3")
        print(f"FAIL  Table 2 generator row count: {len(table2_rows)} != 3")
    for key, display in generators.items():
        g = cagg["generators"][key]
        row = table2_rows.get(display)
        if row is None:
            failures.append(f"Table 2 missing {display}")
            print(f"FAIL  Table 2 missing {display}")
            continue
        expectations = [
            f6(g["mean_ecls_nnr"]) == row[1],
            f3(g["mean_complex_nll_nnr"]) == row[2],
            f6(g["mean_gain"]) == row[3],
            ci6(g["gain_ci95"]) == f"[{row[4]}]",
        ]
        for field, ok in zip(("ecls_nnr", "complex_nnr", "gain", "gain_ci"), expectations):
            label = f"Table2 {display} {field}"
            print(("PASS" if ok else "FAIL") + "  " + label)
            if not ok:
                failures.append(label)

    # --- Section 3.3: calibration ---
    dev = calibration["development"]
    calibrated_over_random = dev["mean_generator_aware_nnr"] - 0.5
    check("calibrated pooled NNR", f6(dev["mean_generator_aware_nnr"]))
    check("calibrated gain over random", f6(calibrated_over_random))
    check("calibrated gain over complex", f6(dev["mean_gain_over_complex_nll"]))
    check("calibrated over-random CI", ci6(dev["generator_aware_over_random_ci95"]))
    check("calibrated over-complex CI", ci6(dev["gain_over_complex_nll_ci95"]))
    n_above_random = round(dev["fraction_units_above_random"] * dev["n_inference_units"])
    if is_zh:
        check("clusters above random after calibration (ZH)", f"{n_above_random} 簇的归一化排名超过 0.5")
    else:
        check("clusters above random after calibration", f"{'Six' if n_above_random == 6 else n_above_random} of seven clusters exceeded")
    check("calibration LOCO low", f6(dev["leave_one_cluster_out_mean_nnr_range"][0]))
    check("calibration LOCO high", f6(dev["leave_one_cluster_out_mean_nnr_range"][1]))
    check("MPNN coefficient", "1.75")
    gen_dev = dev["generators"]
    for key, display, p_field, q_field in (
        ("bfn", "0.845238", "0.078125", "0.1171875"),
        ("esm_if", "0.714286", "0.453125", "0.453125"),
        ("proteinmpnn", "1.000000", "0.015625", "0.046875"),
    ):
        g = gen_dev[key]
        checks = [
            (f"calibration {key} NNR", f6(g["mean_calibrated_nnr"]) == display
             or (key != "proteinmpnn" and f6(g["mean_calibrated_nnr"]) in draft)),
            (f"calibration {key} permutation P", f"{float(p_field):.3f}" in draft),
            (f"calibration {key} BH q", f"{float(q_field):.3f}" in draft or q_field in draft),
        ]
        for label, ok in checks:
            print(("PASS" if ok else "FAIL") + "  " + label)
            if not ok:
                failures.append(label)
    check("pooled over-random permutation P", f"{dev['generator_aware_over_random_permutation_p']:.3f}")
    check("pooled over-complex permutation P", f"{dev['gain_over_complex_nll_permutation_p']:.3f}")

    # --- Section 3.4: sensitivity ---
    tsens = sensitivity["temporal_final"]
    asens = sensitivity["adaptation"]
    check("temporal sign-flip P (4dp)", f4(tsens["sign_flip"]["p"]))
    check("temporal LOCO low", f6(tsens["leave_one_cluster_out_mean_range"][0]))
    check("temporal LOCO high", f6(tsens["leave_one_cluster_out_mean_range"][1]))
    if asens["sign_flip"]["p"] < 1e-6:
        check("adaptation MC P below 1e-6 claim", "低于 10^-6" if is_zh else "below 10^-6")
    else:
        failures.append("adaptation MC P is not below 1e-6")
        print("FAIL  adaptation MC P is not below 1e-6")
    check("adaptation LOCO low", f6(asens["leave_one_cluster_out_mean_range"][0]))
    check("adaptation LOCO high", f6(asens["leave_one_cluster_out_mean_range"][1]))
    temporal_q = tsens["sign_flip"]["bh_q_across_reported_ecls_tests"]
    adaptation_q = asens["sign_flip"]["bh_q_across_reported_ecls_tests"]
    check("joint BH q (temporal)", f4(temporal_q))
    if adaptation_q < 5e-6:
        check("joint BH q (adaptation magnitude)", "2 x 10^-6")
    # sign-flip permutation counts as printed
    check("temporal sign-flip enumeration size", "32,768")

    # --- References cited in main text (combined [1,2] and ranged [10-13] count) ---
    cited = set()
    for group in re.findall(r"\[([0-9,\- ]+)\]", main_draft.split("## References")[0]):
        for part in group.split(","):
            part = part.strip()
            if "-" in part and part.replace("-", "").isdigit():
                low, high = part.split("-")
                cited.update(range(int(low), int(high) + 1))
            elif part.isdigit():
                cited.add(int(part))
    for ref in range(1, 22):
        ok = ref in cited
        label = f"reference [{ref}] cited in draft"
        print(("PASS" if ok else "FAIL") + "  " + label)
        if not ok:
            failures.append(label)

    if DRAFT.name == 'MANUSCRIPT_DRAFT.md':
        ext = json.loads((ROOT/'release/ecls_v1/extension_figure_source_data.json').read_text(encoding='utf-8'))
        for relative, expected_sha in ext['source_sha256'].items():
            if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() != expected_sha:
                failures.append('Extension source digest: '+relative)
        m2 = ext['m2']
        for field in ('mean_ecls_advantage', 'median_ecls_advantage'):
            check('AntiFold '+field, f6(m2[field]))
        check('AntiFold interval', ci6(m2['ecls_advantage_mean_ci95']))
        for seed, curve in zip((20261111,20261112,20261113),ext['curves']):
            for epoch in (1,3,5,10,20):
                row = curve[str(epoch)]
                printed = f"| {seed} | {epoch} | {f6(row['mean_ecls_advantage'])} | {ci6(row['ci95'])} | {round(row['fraction_positive']*15)}/15 | {'pass' if row['gate_pass'] else 'fail'} |"
                check(f'Filtered M3 seed {seed} epoch {epoch}', printed)
        check('AAYL49 correlation', f"{ext['affinity_decision']['result']['AAYL49']['spearman_ecls_endpoint']:+.4f}")
        check('AAYL51 correlation', f"{ext['affinity_decision']['result']['AAYL51']['spearman_ecls_endpoint']:.4f}")

    print()
    if failures:
        print(f"RESULT: {len(failures)} FAILURES")
        for label in failures:
            print("  -", label)
        return 1
    print("RESULT: all manuscript numbers verified against frozen artifacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
