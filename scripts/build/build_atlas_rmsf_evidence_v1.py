#!/usr/bin/env python3
"""Build ATLAS MD-RMSF evidence JSONL for the disorder supervision set.

用途：把本地缓存的 ATLAS 3×100 ns MD 轨迹（flex_a2 审计只读缓存）中的逐残基
RMSF 转成无序监督证据，按子串匹配并入现有 disprot_afdb_balanced_v1 划分：
- 值域：tanh(RMSF / 2.0 Å)，与 AF2-seed RMSF 标签同一变换，常数写入审计；
- 来源：`atlas_md_rmsf`（物理测量档，权重见 SOURCE_CONFIDENCE）；
- 每条记录携带 atlas PDB/offset/证据码，血缘可查。
只做标签基础设施，不做任何训练或设计主张。

Background: AF2-seed RMSF labels failed the V5.1 NMR calibration gate
(median Spearman 0.217 < 0.30, verdict rank_only, see
data/confidence_conformation_v5/rmsf_calibration.md), while ATLAS MD RMSF
passed against both AF2 pLDDT (n=1938, median rho=0.730,
results/flex_a2_atlas_plddt_audit_v2/summary.json) and NMR ensembles
(median rho=0.725, results/flex_a2_atlas_nmr_audit_v2/summary.json).
ATLAS tracks are reused READ-ONLY from the frozen flex_a2 audit cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PARSABLE = ROOT / "data/flex_atlas_v1/atlas_parsable.zip"
TRACKS = ROOT / "results/flex_a2_atlas_plddt_audit_v1/tracks"
RMSF_SCALE = 2.0  # Å; 与 AF2-seed 标签的 tanh(RMSF/2) 变换保持一致（任意常数，写入审计）
SOURCE = "atlas_md_rmsf"
EVIDENCE_CODE = "ATLAS_MD_3x100ns_rmsf_track"
RMSF_PATTERN = re.compile(r"value:\s*([0-9.]+)\s*±")


def load_atlas_library():
    """Read the parsable index: {pdb_chain: sequence}."""
    with zipfile.ZipFile(PARSABLE) as bundle:
        rows = bundle.read(
            "ATLAS_parsable_latest/2023_03_09_ATLAS_info.tsv"
        ).decode("utf-8", errors="replace").splitlines()
    header = rows[0].split("\t")
    pdb_col, seq_col = header.index("PDB"), header.index("sequence")
    library = {}
    for line in rows[1:]:
        cells = line.split("\t")
        if len(cells) > seq_col and cells[seq_col]:
            library[cells[pdb_col]] = cells[seq_col]
    return library


def load_rmsf(pdb_chain: str) -> np.ndarray | None:
    """Extract the raw per-residue RMSF (Å) from the cached ATLAS track.

    注意：track 的 `value` 字段是查看器归一化值，不是物理量；原始 RMSF 在
    `featureId` 字符串里（"value: 1.17 ± 0.01 Å"），必须从那里解析。
    """
    path = TRACKS / f"{pdb_chain}.js"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.match(r"^window\.trackData\s*=\s*(.*)$", text, flags=re.S)
    if match is None:
        return None
    data = json.loads(match.group(1).strip().rstrip(";"))
    track = data.get("rmsfTrack", [])
    if not track:
        return None
    begins = [entry["begin"] for entry in track]
    if begins != list(range(1, len(track) + 1)):
        return None  # 非连续编号的轨迹不可信，跳过
    parsed = []
    for entry in track:
        hit = RMSF_PATTERN.search(str(entry.get("featureId", "")))
        if hit is None:
            return None  # 解析失败的残基整条丢弃，避免半条物理标签
        parsed.append(float(hit.group(1)))
    values = np.asarray(parsed, dtype=np.float32)
    if not np.isfinite(values).all() or np.any(values < 0):
        return None
    return values


def supervision_ids(path: Path) -> dict[str, dict]:
    """Unique id -> representative record (sequence + cluster_id) per split."""
    seen: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record["id"])
            if sample_id not in seen:
                seen[sample_id] = {
                    "sequence": str(record["sequence"]).upper(),
                    "cluster_id": str(record["cluster_id"]),
                }
    return seen


def build_split(split: str, input_path: Path, library: dict[str, str]) -> tuple[list[dict], dict]:
    """Match one split's sequences against the ATLAS library; emit JSONL records."""
    records: list[dict] = []
    stats = {
        "split": split,
        "n_sequences": 0,
        "n_matched": 0,
        "n_records": 0,
        "n_supervised_residues": 0,
        "mean_rmsf": None,
        "multi_hit_ids": 0,
    }
    rmsf_all: list[float] = []
    seen = supervision_ids(input_path)
    stats["n_sequences"] = len(seen)
    for sample_id, meta in sorted(seen.items()):
        sequence = meta["sequence"]
        hits = []
        for pdb_chain, atlas_seq in library.items():
            if len(atlas_seq) < 30:
                continue
            offset = sequence.find(atlas_seq)
            if offset >= 0:
                hits.append((pdb_chain, offset))
        if not hits:
            continue
        if len(hits) > 1:
            stats["multi_hit_ids"] += 1
        pdb_chain, offset = hits[0]  # 首个命中；多命中计入审计
        rmsf = load_rmsf(pdb_chain)
        if rmsf is None or len(rmsf) != len(library[pdb_chain]):
            continue
        # 证据契约：values/mask 必须对齐全长序列；mask 仅在匹配段为 True
        span = np.tanh(rmsf / RMSF_SCALE).astype(np.float32)
        values = np.zeros(len(sequence), dtype=np.float32)
        values[offset:offset + len(span)] = span
        mask = np.zeros(len(sequence), dtype=bool)
        mask[offset:offset + len(span)] = True
        records.append({
            "id": sample_id,
            "sequence": sequence,
            "values": [round(float(v), 6) for v in values],
            "mask": mask.tolist(),
            "source": SOURCE,
            "cluster_id": meta["cluster_id"],
            "evidence_codes": [EVIDENCE_CODE],
            "atlas_pdb_chain": pdb_chain,
            "sequence_offset": offset,
            "rmsf_scale_a": RMSF_SCALE,
            "rmsf_mean_a": round(float(rmsf.mean()), 4),
        })
        stats["n_matched"] += 1
        stats["n_records"] += 1
        stats["n_supervised_residues"] += int(mask.sum())
        rmsf_all.extend(float(v) for v in rmsf)
        stats.setdefault("n_full_length", 0)
        stats["n_full_length"] += int(len(span) == len(sequence))
    if rmsf_all:
        stats["mean_rmsf"] = round(float(np.mean(rmsf_all)), 4)
    return records, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path,
                        help="split JSONL evidence files (disprot_afdb_balanced_v1)")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    library = load_atlas_library()
    out_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_stats = []
    for input_path in args.inputs:
        split = input_path.stem  # train / dev
        records, stats = build_split(split, input_path if input_path.is_absolute() else ROOT / input_path, library)
        output = out_dir / f"{split}.jsonl"
        with output.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        stats["output"] = str(output)
        stats["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        all_stats.append(stats)
        print(json.dumps(stats))

    audit = {
        "schema_version": 1,
        "source": SOURCE,
        "rmsf_scale_a": RMSF_SCALE,
        "atlas_library_entries": len(library),
        "tracks_cache": str(TRACKS),
        "evidence_codes": [EVIDENCE_CODE],
        "transform": "tanh(RMSF / 2.0 A), same constant family as AF2-seed labels",
        "confidence_weight": 0.65,
        "confidence_note": "physical-measurement tier, same tier as nmr_ensemble_proxy/missing_density_proxy",
        "splits": all_stats,
        "claims_boundary": "label infrastructure only; no training, no model result, no design claim",
    }
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="ascii")
    print(f"audit -> {out_dir / 'audit.json'}")


if __name__ == "__main__":
    main()
