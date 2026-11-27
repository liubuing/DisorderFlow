#!/usr/bin/env python3
"""Collect Boltz-2 confidence metrics for the PAE-v2 confcal panel.

用途：从 results/pae_v2_confcal_v1/boltz2/boltz_results_*/predictions/*/
confidence_*.json 收集置信度指标，合并 panel.json 的臂标签，写
results/pae_v2_confcal_v1/boltz2/boltz2_results.jsonl（幂等重跑）。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "results/pae_v2_confcal_v1/panel.json"
BOLTZ_DIR = ROOT / "results/pae_v2_confcal_v1/boltz2"
OUT = BOLTZ_DIR / "boltz2_results.jsonl"

METRICS = ["iptm", "ptm", "complex_plddt", "complex_iplddt", "complex_ipde",
           "complex_pde", "protein_iptm", "ligand_iptm", "confidence_score", "rank"]


def main() -> None:
    panel = json.load(open(PANEL, encoding="utf-8"))
    labels = {}
    for target, td in panel["targets"].items():
        for record in td["records"]:
            labels[record["stem"]] = {"target": target, "arm": record["arm"],
                                      "binding_score": record["binding_score"]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for stem, record in labels.items():
        # 目录式批量运行的布局：boltz_results_inputs_boltz/predictions/<stem>/
        conf = BOLTZ_DIR / "boltz_results_inputs_boltz" / "predictions" / stem / f"confidence_{stem}_model_0.json"
        if not conf.exists():
            # 兼容单 YAML 运行布局
            conf = BOLTZ_DIR / f"boltz_results_{stem}" / "predictions" / stem / f"confidence_{stem}_model_0.json"
        if not conf.exists():
            continue
        data = json.load(open(conf, encoding="utf-8"))
        row = {"stem": stem, "target": record["target"],
               "arm": record["arm"], "binding_score": record["binding_score"]}
        for metric in METRICS:
            row[metric] = data.get(metric)
        rows.append(row)
    with OUT.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"collected {len(rows)}/200 Boltz-2 confidence rows -> {OUT}")


if __name__ == "__main__":
    main()
