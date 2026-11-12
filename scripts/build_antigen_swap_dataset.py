#!/usr/bin/env python
"""Build the ASCA antigen-swap dataset from SAbDab2 LMDB splits.

For each antibody-antigen complex:
  - export a backbone PDB with chains H, L, P (antigen)
  - mark H3 residues (cdr_flag == 3) and H3-antigen contacts (CA <= 8 A)
  - build an antigen-sequence-swap negative from a different antigen cluster
  - build a CDR-swap negative from a different H3 cluster
  - split by antigen cluster (70/15/15), never by record

Output:
  <out>/pdb/<id>.pdb
  <out>/manifest.json      full per-record records
  <out>/pairs.jsonl        one line per positive + its two negatives
  <out>/split.json         cluster -> split
  <out>/audit.json         counts and sanity checks

This is a research dataset builder. It does not train or evaluate a model.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import lmdb
import numpy as np
from Bio.Align import PairwiseAligner

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
ATOM_NAMES = ["N", "CA", "C", "O", "CB"]


def read_lmdb(path: Path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            yield key.decode(), pickle.loads(value)
    env.close()


def chain_sequence(chain) -> str:
    return "".join(ALPHABET[int(i)] for i in chain["aa"])


def h3_indices(record) -> list[int]:
    flags = np.asarray(record["heavy"]["cdr_flag"])
    indices = [i for i, flag in enumerate(flags) if int(flag) == 3]
    expected = record.get("cdr_h3_sequence", "")
    if len(indices) != len(expected):
        # fallback: locate the annotated H3 substring in the VH sequence
        start = record["vh_sequence"].find(expected)
        if start >= 0:
            indices = list(range(start, start + len(expected)))
    return indices


def ca_coords(chain):
    pos = np.asarray(chain["pos_heavyatom"], dtype=float)
    mask = np.asarray(chain["mask_heavyatom"], dtype=bool)
    return pos[:, 1, :], mask[:, 1]


def contact_pairs(heavy, antigen, indices, cutoff=8.0):
    h_pos, h_mask = ca_coords(heavy)
    a_pos, a_mask = ca_coords(antigen)
    pairs = []
    for i in indices:
        if not h_mask[i]:
            continue
        distance = np.linalg.norm(a_pos - h_pos[i], axis=1)
        for j in np.where(a_mask & (distance <= cutoff))[0]:
            pairs.append([int(i), int(j)])
    return pairs


def write_pdb(record, path: Path):
    """Write H/L/P backbone atoms (N, CA, C, O, CB)."""
    lines = []
    serial = 1
    for chain_id, key in (("H", "heavy"), ("L", "light"), ("P", "antigen")):
        chain = record[key]
        sequence = chain_sequence(chain)
        pos = np.asarray(chain["pos_heavyatom"], dtype=float)
        mask = np.asarray(chain["mask_heavyatom"], dtype=bool)
        for i, aa in enumerate(sequence):
            for slot, atom_name in enumerate(ATOM_NAMES):
                if slot >= pos.shape[1] or not mask[i, slot]:
                    continue
                x, y, z = pos[i, slot]
                lines.append(
                    f"ATOM  {serial:5d} {atom_name:^4s} {AA1_TO_3[aa]:>3s} "
                    f"{chain_id:1s}{i + 1:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {atom_name[0]:>2s}\n")
                serial += 1
        lines.append("TER\n")
    lines.append("END\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="ascii")


def align_antigen_sequence(acceptor: str, donor: str) -> str:
    """Thread donor identities onto acceptor positions; keep acceptor length."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(acceptor, donor)[0]
    out = list(acceptor)
    for (a0, a1), (d0, d1) in zip(alignment.aligned[0], alignment.aligned[1]):
        for offset in range(min(a1 - a0, d1 - d0)):
            out[a0 + offset] = donor[d0 + offset]
    return "".join(out)


def select_donor(entry, pool, key, length_tolerance=0.25):
    """Pick a donor from a different cluster with a similar length."""
    target_len = len(entry[key])
    candidates = [
        other for other in pool
        if other["cluster"] != entry["cluster"]
        and abs(len(other[key]) - target_len) <= max(1, int(target_len * length_tolerance))
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda other: abs(len(other[key]) - target_len))


def split_clusters(clusters, seed=20261112):
    rng = random.Random(seed)
    names = sorted(clusters)
    rng.shuffle(names)
    n = len(names)
    n_train = max(1, int(round(n * 0.70)))
    n_val = max(1, int(round(n * 0.15))) if n >= 3 else 0
    train = set(names[:n_train])
    val = set(names[n_train:n_train + n_val])
    test = set(names[n_train + n_val:])
    return {"train": train, "val": val, "test": test}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lmdb", action="append", required=True,
                        help="SAbDab2 LMDB path; repeat for multiple splits")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--min-contacts", type=int, default=3)
    parser.add_argument("--cutoff", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()

    out = Path(args.out)
    (out / "pdb").mkdir(parents=True, exist_ok=True)

    entries = []
    for lmdb_path in args.lmdb:
        for record_id, record in read_lmdb(Path(lmdb_path)):
            try:
                h3 = h3_indices(record)
                if not (5 <= len(h3) <= 20):
                    continue
                contacts = contact_pairs(record["heavy"], record["antigen"], h3, args.cutoff)
                if len(contacts) < args.min_contacts:
                    continue
                antigen_seq = chain_sequence(record["antigen"])
                if not (5 <= len(antigen_seq) <= 500):
                    continue
                entry = {
                    "id": record_id,
                    "pdb_id": record.get("pdb_id"),
                    "source_lmdb": str(lmdb_path),
                    "split": None,
                    "antigen_cluster": record.get("antigen_sequence_cluster_id"),
                    "h3_cluster": record.get("cdr_h3_sequence_cluster_id"),
                    "heavy_chain": record["heavy"].get("chain_id", "H"),
                    "light_chain": record["light"].get("chain_id", "L"),
                    "antigen_chain": record["antigen"].get("chain_id", "P"),
                    "vh_sequence": record["vh_sequence"],
                    "vl_sequence": record["vl_sequence"],
                    "antigen_sequence": antigen_seq,
                    "h3_sequence": "".join(ALPHABET[int(record["heavy"]["aa"][i])] for i in h3),
                    "h3_indices": h3,
                    "contacts": contacts,
                    "n_contacts": len(contacts),
                    "pdb": f"pdb/{record_id}.pdb",
                }
                write_pdb(record, out / entry["pdb"])
                entries.append(entry)
            except Exception as exc:  # noqa: BLE001
                print(f"skip {record_id}: {type(exc).__name__}: {exc}")
            if args.max_records and len(entries) >= args.max_records:
                break
        if args.max_records and len(entries) >= args.max_records:
            break

    # antigen-swap and CDR-swap negatives
    antigen_pool = [{"id": e["id"], "cluster": e["antigen_cluster"],
                     "seq": e["antigen_sequence"]} for e in entries]
    h3_pool = [{"id": e["id"], "cluster": e["h3_cluster"],
                "seq": e["h3_sequence"]} for e in entries]
    for entry in entries:
        donor = select_donor(
            {"cluster": entry["antigen_cluster"], "seq": entry["antigen_sequence"]},
            [{"id": o["id"], "cluster": o["cluster"], "seq": o["seq"]} for o in antigen_pool],
            "seq")
        if donor and donor["id"] != entry["id"]:
            entry["antigen_swap"] = {
                "donor_id": donor["id"],
                "sequence": align_antigen_sequence(entry["antigen_sequence"], donor["seq"]),
            }
        else:
            entry["antigen_swap"] = None
        cdr = select_donor(
            {"cluster": entry["h3_cluster"], "seq": entry["h3_sequence"]},
            [{"id": o["id"], "cluster": o["cluster"], "seq": o["seq"]} for o in h3_pool],
            "seq", length_tolerance=0.34)
        if cdr and cdr["id"] != entry["id"]:
            donor_seq = cdr["seq"]
            if len(donor_seq) < len(entry["h3_sequence"]):
                donor_seq += entry["h3_sequence"][len(donor_seq):]
            entry["cdr_swap"] = {
                "donor_id": cdr["id"],
                "sequence": donor_seq[: len(entry["h3_sequence"])],
            }
        else:
            entry["cdr_swap"] = None

    # split by antigen cluster
    clusters = {e["antigen_cluster"] for e in entries}
    split = split_clusters(clusters, args.seed)
    for entry in entries:
        for name, members in split.items():
            if entry["antigen_cluster"] in members:
                entry["split"] = name
                break

    kept = [e for e in entries if e["antigen_swap"] and e["cdr_swap"]]
    with (out / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(kept, handle, indent=2, ensure_ascii=False)
    with (out / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for entry in kept:
            handle.write(json.dumps({
                "id": entry["id"], "split": entry["split"],
                "pdb": entry["pdb"],
                "h3_indices": entry["h3_indices"],
                "positive_h3": entry["h3_sequence"],
                "antigen_sequence": entry["antigen_sequence"],
                "antigen_swap": entry["antigen_swap"],
                "cdr_swap": entry["cdr_swap"],
                "contacts": entry["contacts"],
            }, ensure_ascii=False) + "\n")
    with (out / "split.json").open("w", encoding="utf-8") as handle:
        json.dump({k: sorted(v) for k, v in split.items()}, handle, indent=2)

    by_split = defaultdict(int)
    by_cluster = defaultdict(set)
    for entry in kept:
        by_split[entry["split"]] += 1
        by_cluster[entry["split"]].add(entry["antigen_cluster"])
    audit = {
        "records_total": len(entries),
        "records_kept": len(kept),
        "by_split": dict(by_split),
        "clusters_by_split": {k: len(v) for k, v in by_cluster.items()},
        "n_antigen_clusters": len(clusters),
        "n_h3_clusters": len({e["h3_cluster"] for e in kept}),
        "mean_contacts": float(np.mean([e["n_contacts"] for e in kept])) if kept else None,
        "min_contacts": min((e["n_contacts"] for e in kept), default=None),
        "max_contacts": max((e["n_contacts"] for e in kept), default=None),
        "antigen_swap_distinct": all(
            e["antigen_swap"]["donor_id"] != e["id"] for e in kept),
        "cdr_swap_distinct": all(e["cdr_swap"]["donor_id"] != e["id"] for e in kept),
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
