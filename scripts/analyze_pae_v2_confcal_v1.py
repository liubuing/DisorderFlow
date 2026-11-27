#!/usr/bin/env python3
"""PAE-v2 confcal analysis per the frozen preregistration rules.

用途：读三臂结果（boltz2/af2/chai1 的 *_results.jsonl），按
results/pae_v2_confcal_v1/preregistration.json 的主终点规则计算：
- 每模型 pooled AUROC（binder vs non-binder）+ 靶点聚类 bootstrap 95% CI（B=2000）
- 每靶点 AUROC
- 模型间分数 Spearman
输出 results/pae_v2_confcal_v1/decision.json + 控制台摘要。
只实现预注册规则，不做规则外探索（探索另行预注册）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/pae_v2_confcal_v1"

MODEL_METRICS = {
    "boltz2": ["iptm", "ptm", "complex_plddt", "complex_iplddt", "confidence_score"],
    "af2": ["iptm", "ptm", "plddt", "interface_pae", "max_pae"],
    "chai1": ["iptm", "ptm", "pde", "plddt"],
}
# 预注册主指标：每模型的界面置信度首选字段（方向：高=更可能结合）
PRIMARY_METRIC = {"boltz2": "iptm", "af2": "iptm", "chai1": "iptm"}
# interface_pae / max_pae / pde 方向为低=好，分析时取负号


def load_arm(name: str) -> list[dict]:
    path = BASE / name / f"{name}_results.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("success", True):
                rows.append(row)
    return rows


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC（并列取平均秩）：AUROC = (R_pos − n_pos(n_pos+1)/2)/(n_pos·n_neg)。"""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)  # Mann-Whitney 需 1 基秩
    # 处理并列：平均秩
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r_pos = ranks[labels == 1].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def direction_adjusted(row: dict, metric: str) -> float | None:
    value = row.get(metric)
    if value is None:
        return None
    sign = -1.0 if metric in ("interface_pae", "max_pae", "pde", "complex_ipae",
                              "complex_pde", "complex_ipde") else 1.0
    return sign * float(value)


def pooled_auroc(rows: list[dict], metric: str) -> float:
    pairs = [(direction_adjusted(r, metric), 1 if r["arm"] == "binders" else 0)
             for r in rows if direction_adjusted(r, metric) is not None]
    scores = np.asarray([p[0] for p in pairs])
    labels = np.asarray([p[1] for p in pairs])
    return auroc(scores, labels)


def cluster_bootstrap(rows: list[dict], metric: str, b: int = 2000, seed: int = 2309) -> tuple[float, float]:
    targets = sorted({r["target"] for r in rows})
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(b):
        picked = rng.choice(len(targets), size=len(targets), replace=True)
        sample_rows = [r for idx in picked for r in rows if r["target"] == targets[idx]]
        stats.append(pooled_auroc(sample_rows, metric))
    return float(np.nanpercentile(stats, 2.5)), float(np.nanpercentile(stats, 97.5))


def spearman(x: list[float], y: list[float]) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx = (rx - rx.mean()) / (rx.std() + 1e-12)
    ry = (ry - ry.mean()) / (ry.std() + 1e-12)
    return float((rx * ry).mean())


def main() -> None:
    decision = {"schema_version": 1, "line": "pae_v2_confcal_v1", "models": {}}
    primary_by_model = {}
    for model in ("boltz2", "af2", "chai1"):
        rows = load_arm(model)
        if not rows:
            decision["models"][model] = {"status": "missing"}
            continue
        metric = PRIMARY_METRIC[model]
        pooled = pooled_auroc(rows, metric)
        lo, hi = cluster_bootstrap(rows, metric)
        per_target = {}
        for target in sorted({r["target"] for r in rows}):
            t_rows = [r for r in rows if r["target"] == target]
            per_target[target] = pooled_auroc(t_rows, metric)
        n_pass = sum(1 for v in per_target.values() if v > 0.6)
        if pooled >= 0.70 and lo > 0.60 and n_pass >= 3:
            outcome = "discrimination_established"
        elif pooled > 0.55:
            outcome = "descriptive"
        else:
            outcome = "null"
        decision["models"][model] = {
            "status": "ok", "primary_metric": metric, "n": len(rows),
            "pooled_auroc": round(pooled, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "per_target_auroc": {k: round(v, 4) for k, v in per_target.items()},
            "targets_gt_0.6": n_pass, "outcome": outcome,
        }
        primary_by_model[model] = {r["stem"]: direction_adjusted(r, metric) for r in rows}

    # 模型间 Spearman（主指标，逐 stem 对齐）
    stems = set.intersection(*[set(m.keys()) for m in primary_by_model.values()]) if len(primary_by_model) == 3 else set()
    if len(stems) >= 10:
        pairs = {}
        names = sorted(primary_by_model)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                xs = [primary_by_model[names[i]][s] for s in sorted(stems)]
                ys = [primary_by_model[names[j]][s] for s in sorted(stems)]
                pairs[f"{names[i]}_{names[j]}"] = round(spearman(xs, ys), 4)
        decision["inter_model_spearman_primary"] = pairs

    decision["prereg_rule_note"] = "primary rule: pooled AUROC>=0.70 AND CI lower>0.60 AND >=3/4 targets>0.6 -> discrimination_established; 0.55-0.70 -> descriptive; else null"
    out = BASE / "decision.json"
    out.write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, ensure_ascii=False))
    print(f"decision -> {out}")


if __name__ == "__main__":
    main()
