#!/usr/bin/env python3
"""Build the PAE-v2 confcal panel deterministically from the frozen preregistration.

用途：按 results/pae_v2_confcal_v1/preregistration.json 的资格规则与臂定义，
从 AbBiBench CSV + structural_manifest 构建确定性面板（binder/non-binder 臂），
并为每个预测对象生成三模型共用的输入包（序列 + 仅查询 a3m）。
产物：results/pae_v2_confcal_v1/panel.json（含 sha256 血缘）+ inputs/ 目录。
资格规则与臂定义在预注册中冻结，本脚本只执行，不做任何选择自由度。
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "results/pae_v2_confcal_v1/preregistration.json"
OUT_DIR = ROOT / "results/pae_v2_confcal_v1"
INPUT_DIR = OUT_DIR / "inputs"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest_instances():
    manifest = json.load(open(ROOT / "data/abbibench_structural_audit_v1/structural_manifest.json", encoding="utf-8"))
    return {record["instance"]: record for record in manifest["records"]}


def build_target_panel(target: str, instance: dict, n_per_arm: int) -> dict:
    rows = list(csv.DictReader(open(ROOT / f"data/abbibench_raw_v1/{target}.csv", encoding="utf-8")))
    parsed = []
    for row in rows:
        score_text = row["binding_score"].strip()
        try:
            score = float(score_text)
        except ValueError:
            continue
        heavy = row["heavy_chain_seq"].strip()
        light = row["light_chain_seq"].strip()
        parsed.append({"score": score, "heavy": heavy, "light": light})
    # 去重（预注册：按 (heavy, light) 全序列）
    seen = {}
    for entry in parsed:
        key = (entry["heavy"], entry["light"])
        if key not in seen:
            seen[key] = entry
    entries = sorted(seen.values(), key=lambda e: (-e["score"], e["heavy"], e["light"]))
    binders = entries[:n_per_arm]
    non_binders = entries[::-1][:n_per_arm]  # 升序取后 25（降序列表反转取前 25）
    return {"binders": binders, "non_binders": non_binders, "n_deduped": len(entries)}


def write_inputs(target: str, instance: dict, arm_records: list[dict]) -> list[dict]:
    """Write per-prediction sequence bundles + query-only a3m files."""
    target_dir = INPUT_DIR / target
    target_dir.mkdir(parents=True, exist_ok=True)
    antigen_chains = instance["antigen_chains"]
    antigen_seqs = [instance["sequences"][chain] for chain in antigen_chains]
    records = []
    for record in arm_records:
        stem = f"{target}_{record['arm']}_{record['rank']:02d}"
        bundle = {
            "target": target,
            "arm": record["arm"],
            "rank": record["rank"],
            "binding_score": record["score"],
            "heavy_seq": record["heavy"],
            "light_seq": record["light"],
            "antigen_chains": [
                {"chain": chain, "sequence": seq}
                for chain, seq in zip(antigen_chains, antigen_seqs)
            ],
        }
        payload = json.dumps(bundle, indent=1) + "\n"
        path = target_dir / f"{stem}.json"
        path.write_text(payload, encoding="utf-8", newline="\n")
        # Boltz-2 仅查询 a3m（重链/轻链/各抗原链）
        for chain_id, seq in [("H", record["heavy"]), ("L", record["light"])] + [
            (f"A{i + 1}", seq) for i, seq in enumerate(antigen_seqs)
        ]:
            (target_dir / f"{stem}_msa_{chain_id}.a3m").write_text(
                f">{stem}_{chain_id}\n{seq}\n", encoding="utf-8", newline="\n")
        records.append({
            "stem": stem,
            "arm": record["arm"],
            "binding_score": record["score"],
            "json": str(path.relative_to(ROOT)),
            "json_sha256": sha256_bytes(payload.encode("utf-8")),
        })
    return records


def main() -> None:
    prereg = json.load(open(PREREG, encoding="utf-8"))
    if prereg.get("status") != "frozen_before_scoring":
        raise SystemExit("preregistration is not frozen")
    instances = load_manifest_instances()
    n_per_arm = prereg["arms"]["per_target"]
    panel = {"schema_version": 1, "prereg_sha256": sha256_bytes(PREREG.read_bytes()), "targets": {}}
    for spec in prereg["targets"]:
        target = spec["target"]
        instance = instances[spec["instance"]]
        arms = build_target_panel(target, instance, n_per_arm)
        records = []
        for arm_name in ("binders", "non_binders"):
            arm_rows = []
            for rank, entry in enumerate(arms[arm_name], start=1):
                arm_rows.append({"arm": arm_name, "rank": rank, "score": entry["score"],
                                 "heavy": entry["heavy"], "light": entry["light"]})
            records.extend(write_inputs(target, instance, arm_rows))
        panel["targets"][target] = {
            "instance": spec["instance"],
            "antigen_chains": spec["antigen_chains"],
            "n_deduped": arms["n_deduped"],
            "n_predictions": len(records),
            "records": records,
        }
        print(f"{target}: deduped {arms['n_deduped']}, predictions {len(records)}")
    total = sum(t["n_predictions"] for t in panel["targets"].values())
    panel["total_predictions"] = total
    payload = json.dumps(panel, indent=2, ensure_ascii=False) + "\n"
    (OUT_DIR / "panel.json").write_text(payload, encoding="utf-8", newline="\n")
    print(f"panel -> {OUT_DIR / 'panel.json'} | total predictions {total} | "
          f"sha256 {sha256_bytes(payload.encode('utf-8'))[:16]}")


if __name__ == "__main__":
    main()
