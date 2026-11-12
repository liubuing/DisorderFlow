#!/usr/bin/env python
"""Add extra antigen-swap donors to each precomputed feature file.

The first donor (`ag_swap_aa`) already exists. This script adds up to
`--donors` additional donor sequences per record, each from a different
antigen cluster, and writes them back into the per-record .npz as
`ag_swap_aa_2`, `ag_swap_aa_3`, ... together with `swap_donor_ids`.

Why: a single donor gives a noisy per-record contrastive signal. Multiple
donors turn the antigen term into a proper ranking objective.

Outputs:
  data/antigen_swap_v1/features/features/<id>.npz  (updated in place)
  data/antigen_swap_v1/swap_donors.json            (audit)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_antigen_swap_dataset import align_antigen_sequence  # noqa: E402

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def identity(a: str, b: str) -> float:
    return sum(x == y for x, y in zip(a, b)) / max(1, min(len(a), len(b)))


def pick_donors(entry, pool, k, length_tolerance=0.25):
    target = entry["antigen_sequence"]
    candidates = []
    for other in pool:
        if other["id"] == entry["id"]:
            continue
        if other["cluster"] == entry["antigen_cluster"]:
            continue
        if abs(len(other["sequence"]) - len(target)) > max(
                1, int(len(target) * length_tolerance)):
            continue
        candidates.append(other)
    # hard negatives first: similar length, then donors with moderate identity
    candidates.sort(key=lambda o: (abs(len(o["sequence"]) - len(target)),
                                   abs(identity(target, o["sequence"]) - 0.5)))
    chosen = []
    for other in candidates:
        if identity(target, other["sequence"]) > 0.98:
            continue
        if any(identity(other["sequence"], c["sequence"]) > 0.98 for c in chosen):
            continue
        chosen.append(other)
        if len(chosen) >= k:
            break
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/antigen_swap_v1/manifest.json")
    parser.add_argument("--features", default="data/antigen_swap_v1/features/features")
    parser.add_argument("--donors", type=int, default=3)
    parser.add_argument("--out", default="data/antigen_swap_v1/swap_donors.json")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pool = [{"id": e["id"], "cluster": e["antigen_cluster"],
             "sequence": e["antigen_sequence"]} for e in manifest]
    audit = {}
    missing = 0
    for entry in manifest:
        npz_path = Path(args.features) / f"{entry['id']}.npz"
        if not npz_path.is_file():
            missing += 1
            continue
        donors = pick_donors(entry, pool, args.donors)
        data = dict(np.load(npz_path))
        audit[entry["id"]] = []
        for index, donor in enumerate(donors, start=2):
            threaded = align_antigen_sequence(entry["antigen_sequence"], donor["sequence"])
            data[f"ag_swap_aa_{index}"] = np.asarray(
                [ALPHABET.index(aa) for aa in threaded], dtype=np.int8)
            audit[entry["id"]].append({
                "donor_id": donor["id"],
                "identity": round(identity(entry["antigen_sequence"], threaded), 3),
            })
        # always write, even when no extra donor exists
        np.savez_compressed(npz_path, **data)
    Path(args.out).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    counts = [len(v) for v in audit.values()]
    print(f"records {len(audit)}, missing npz {missing}, "
          f"extra donors per record mean {np.mean(counts):.2f} min {min(counts)} max {max(counts)}")


if __name__ == "__main__":
    main()
