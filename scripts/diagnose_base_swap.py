#!/usr/bin/env python
"""Measure frozen ProteinMPNN's own antigen-swap discrimination.

The ASCA evaluation swapped only the adapter's antigen input while keeping
the base logits fixed from the native-antigen run. But ProteinMPNN parses the
full complex (H+L+P), so its H3 conditional probabilities already condition on
the antigen sequence. This script measures that directly:

  native PDB  -> CE(native H3 | native antigen)
  donor PDB   -> CE(native H3 | donor antigen threaded on the same backbone)

dCE = CE(donor) - CE(native). Positive means the frozen base prefers the
correct antigen, i.e. it carries antigen-specific signal without any adapter.

Only the donor run is new; the native logits are read from the precomputed
feature npz.

Usage:
  python scripts/diagnose_base_swap.py --split test
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from precompute_antigen_swap_features import parse_pdb, run_mpnn  # noqa: E402
from build_antigen_swap_dataset import AA1_TO_3, align_antigen_sequence  # noqa: E402

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def write_donor_pdb(native_pdb: Path, donor_sequence: str, out_pdb: Path,
                    antigen_chain: str = "P"):
    """Copy a backbone PDB, swapping antigen residue names to the donor sequence."""
    lines = native_pdb.read_text(encoding="ascii").splitlines()
    residue_index = -1
    last_residue = None
    out = []
    for line in lines:
        if line.startswith("ATOM") and line[21] == antigen_chain:
            residue = line[22:27]
            if residue != last_residue:
                residue_index += 1
                last_residue = residue
            if residue_index >= len(donor_sequence):
                raise ValueError(f"{native_pdb.name}: donor shorter than antigen chain")
            resname = AA1_TO_3[donor_sequence[residue_index]]
            line = line[:17] + f"{resname:>3s}" + line[20:]
        out.append(line)
    if residue_index + 1 != len(donor_sequence):
        raise ValueError(
            f"{native_pdb.name}: donor {len(donor_sequence)} vs chain {residue_index + 1}")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(out) + "\n", encoding="ascii")


def cluster_bootstrap(values, clusters, n_boot=3000, seed=20261112):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for value, cluster in zip(values, clusters):
        by[cluster].append(value)
    keys = list(by)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        sample = [v for k in pick for v in by[keys[k]]]
        means.append(float(np.mean(sample)))
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/antigen_swap_v1/manifest.json")
    parser.add_argument("--features", default="data/antigen_swap_v1/features")
    parser.add_argument("--split", default="test")
    parser.add_argument("--mode", choices=("donor", "permute", "homolog"),
                        default="donor")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if not args.out:
        args.out = f"data/antigen_swap_v1/base_swap_{args.split}_{args.mode}.json"

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries = [e for e in manifest if e["split"] == args.split]
    if args.limit:
        entries = entries[: args.limit]
    cluster_members = defaultdict(list)
    for entry in manifest:
        cluster_members[entry["antigen_cluster"]].append(entry)
    feat_dir = Path(args.features)
    work = feat_dir / "base_swap" / args.split
    work.mkdir(parents=True, exist_ok=True)

    records = []
    for index, entry in enumerate(entries, start=1):
        try:
            native_pdb = (Path(args.manifest).parent / entry["pdb"]).resolve()
            if args.mode == "donor":
                donor_seq = entry["antigen_swap"]["sequence"]
            elif args.mode == "permute":
                letters = list(entry["antigen_sequence"])
                random.Random(zlib.crc32(entry["id"].encode())).shuffle(letters)
                donor_seq = "".join(letters)
            else:
                partner = next(
                    (other for other in sorted(cluster_members[entry["antigen_cluster"]],
                                               key=lambda item: item["id"])
                     if other["id"] != entry["id"]), None)
                if partner is None:
                    raise ValueError("no same-cluster partner")
                donor_seq = align_antigen_sequence(
                    entry["antigen_sequence"], partner["antigen_sequence"])
            donor_pdb = work / f"{entry['id']}_{args.mode}.pdb"
            # the exporter writes chains H/L/P regardless of the source chain ids
            write_donor_pdb(native_pdb, donor_seq, donor_pdb, "P")
            chains = parse_pdb(donor_pdb)
            donor_entry = dict(entry)
            donor_entry["id"] = f"{entry['id']}_{args.mode}"
            donor_entry["pdb"] = str(donor_pdb)
            donor_logits = run_mpnn(donor_entry, feat_dir, chains)

            native = np.load(feat_dir / "features" / f"{entry['id']}.npz")
            native_logits = torch.tensor(native["base_logits"], dtype=torch.float32)
            native_aa = torch.tensor(native["native_aa"], dtype=torch.long)
            donor_logits = torch.tensor(donor_logits, dtype=torch.float32)
            ce_native = F.cross_entropy(native_logits, native_aa).item()
            ce_donor = F.cross_entropy(donor_logits, native_aa).item()
            # skip pairs whose donor sequence is identical to the native antigen
            swap_changed = donor_seq != entry["antigen_sequence"]
            records.append({
                "id": entry["id"],
                "antigen_cluster": entry["antigen_cluster"],
                "n_h3": int(len(native_aa)),
                "ce_native": ce_native,
                "ce_donor": ce_donor,
                "dce": (ce_donor - ce_native) if swap_changed else None,
                "swap_changed": swap_changed,
            })
            print(f"[{index}/{len(entries)}] {entry['id']} "
                  f"CE {ce_native:.3f} donor {ce_donor:.3f} "
                  f"dCE {ce_donor - ce_native:+.4f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[{index}/{len(entries)}] {entry['id']} skip: {exc}", flush=True)

    valid = [r for r in records if r["dce"] is not None]
    clauses = [r["antigen_cluster"] for r in valid]
    values = [r["dce"] for r in valid]
    report = {
        "split": args.split,
        "mode": args.mode,
        "n_records": len(records),
        "n_valid_swap": len(valid),
        "ce_native": float(np.mean([r["ce_native"] for r in records])),
        "ce_donor": float(np.mean([r["ce_donor"] for r in records])),
        "dce_mean": float(np.mean(values)),
        "dce_median": float(np.median(values)),
        "sign_accuracy": float(np.mean([v > 0 for v in values])),
        "dce_ci": cluster_bootstrap(values, clauses),
        "sign_ci": cluster_bootstrap([1.0 if v > 0 else 0.0 for v in values], clauses),
        "records": records,
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
