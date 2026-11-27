#!/usr/bin/env python3
"""Re-collect Chai-1 confidence metrics from existing prediction outputs.

用途：run_pae_v2_chai_batch_v1.py 的 collect_scores 把 shape-(1,) 的全局标量
（iptm/ptm/aggregate_score）误存成了 *_mean。本脚本从 pred_*/scores.model_*.npz
重新收集，重建 chai1_results.jsonl（幂等；只读已有推理产物，不重跑）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "results/pae_v2_confcal_v1/panel.json"
BASE = ROOT / "results/pae_v2_confcal_v1/chai1"
OUT = BASE / "chai1_results.jsonl"

SCALARS = ["aggregate_score", "ptm", "iptm"]  # 全局标量（shape-(1,)）
ARRAYS = ["per_chain_ptm", "per_chain_pair_iptm"]  # 存均值作次级参考


def collect(work_dir: Path) -> dict:
    scores = {}
    for npz_path in sorted(work_dir.glob("scores.model_*.npz")):
        data = np.load(npz_path)
        for name in SCALARS:
            if name in data.files:
                scores[name] = float(np.asarray(data[name]).reshape(-1)[0])
        for name in ARRAYS:
            if name in data.files:
                scores[f"{name}_mean"] = float(np.asarray(data[name]).mean())
        if "has_inter_chain_clashes" in data.files:
            scores["has_inter_chain_clashes"] = bool(
                np.asarray(data["has_inter_chain_clashes"]).reshape(-1)[0])
        break  # 单 diffusion sample：只有一个 model_idx
    return scores


def main() -> None:
    panel = json.load(open(PANEL, encoding="utf-8"))
    labels = {}
    for target, td in panel["targets"].items():
        for record in td["records"]:
            labels[record["stem"]] = {"target": target, "arm": record["arm"],
                                      "binding_score": record["binding_score"]}
    rows = []
    for stem, record in labels.items():
        work_dir = BASE / f"pred_{stem}"
        if not work_dir.exists():
            continue
        scores = collect(work_dir)
        if not scores:
            continue
        rows.append({
            "stem": stem, "target": labels[stem]["target"], "arm": labels[stem]["arm"],
            "binding_score": labels[stem]["binding_score"],
            **scores, "success": True,
        })
    with OUT.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"re-collected {len(rows)}/200 Chai rows -> {OUT}")
    if rows:
        print("sample:", json.dumps({k: rows[0][k] for k in ('stem', 'iptm', 'ptm', 'aggregate_score')}))


if __name__ == "__main__":
    main()
