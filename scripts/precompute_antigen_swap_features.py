#!/usr/bin/env python
"""Precompute frozen-ProteinMPNN features for the ASCA adapter.

For each manifest entry:
  - run ProteinMPNN conditional probabilities with H3 as the only design region
  - save per-H3 base logits (20 AA)
  - save H3 CA and antigen CA coordinates, antigen identities, contact matrix
  - save the antigen-swap and CDR-swap sequences as AA indices

Output: <out>/features/<id>.npz and <out>/index.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser

ROOT = Path(__file__).resolve().parents[1]
MPNN = ROOT / "ProteinMPNN" / "protein_mpnn_run.py"
WEIGHTS = ROOT / "ProteinMPNN" / "vanilla_model_weights"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def one(letter: str) -> int:
    return ALPHABET.index(letter)


def parse_pdb(path: Path):
    structure = PDBParser(QUIET=True).get_structure(path.stem, str(path))
    model = next(structure.get_models())
    chains = {}
    for chain_id in ("H", "L", "P"):
        residues = [r for r in model[chain_id] if r.id[0] == " "]
        seq = "".join(AA3.get(r.resname.upper(), "X") for r in residues)
        coords = np.asarray([r["CA"].coord for r in residues if "CA" in r], dtype=np.float32)
        chains[chain_id] = {"seq": seq, "ca": coords, "n": len(residues)}
    return chains


def run_mpnn(entry, out_dir: Path, chains):
    pdb = Path(entry["pdb"])
    if not pdb.is_absolute():
        pdb = ROOT / pdb
    stem = pdb.stem
    fixed = {
        "H": [i + 1 for i in range(chains["H"]["n"]) if i not in set(entry["h3_indices"])],
        "L": list(range(1, chains["L"]["n"] + 1)),
        "P": list(range(1, chains["P"]["n"] + 1)),
    }
    work = out_dir / "mpnn" / stem
    work.mkdir(parents=True, exist_ok=True)
    fixed_path = work / "fixed.jsonl"
    fixed_path.write_text(json.dumps({stem: fixed}) + "\n", encoding="ascii")
    result = work / "conditional_probs_only" / f"{stem}.npz"
    if not result.exists():
        command = [
            sys.executable, str(MPNN),
            "--pdb_path", pdb.as_posix(),
            "--pdb_path_chains", "H",
            "--fixed_positions_jsonl", fixed_path.as_posix(),
            "--path_to_model_weights", WEIGHTS.as_posix(),
            "--model_name", "v_48_020",
            "--conditional_probs_only", "1",
            "--conditional_probs_only_backbone", "0",
            "--num_seq_per_target", "1",
            "--batch_size", "1",
            "--seed", "2309",
            "--suppress_print", "1",
            "--out_folder", work.as_posix(),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=300)
        if completed.returncode or not result.exists():
            raise RuntimeError(f"ProteinMPNN failed for {stem}: {completed.stderr[-800:]}")
    data = np.load(result)
    log_p = data["log_p"][0]
    rows = np.where(data["design_mask"] > 0)[0]
    if len(rows) != len(entry["h3_indices"]):
        raise RuntimeError(f"{stem}: design rows {len(rows)} != H3 {len(entry['h3_indices'])}")
    return log_p[rows, :20].astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/antigen_swap_v1/manifest.json")
    parser.add_argument("--out", default="data/antigen_swap_v1/features")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest:
        entry["pdb"] = str((manifest_path.parent / entry["pdb"]).resolve())
    if args.limit:
        manifest = manifest[: args.limit]
    out = Path(args.out)
    (out / "features").mkdir(parents=True, exist_ok=True)
    index = []
    for i, entry in enumerate(manifest):
        try:
            pdb_path = Path(entry["pdb"])
            if not pdb_path.is_absolute():
                pdb_path = ROOT / pdb_path
            chains = parse_pdb(pdb_path)
            base = run_mpnn(entry, out, chains)
            h3_ca = chains["H"]["ca"][entry["h3_indices"]]
            ag_ca = chains["P"]["ca"]
            ag_seq = chains["P"]["seq"]
            if len(ag_seq) != len(entry["antigen_sequence"]):
                raise RuntimeError("antigen sequence length mismatch")
            distance = np.linalg.norm(h3_ca[:, None, :] - ag_ca[None, :, :], axis=-1)
            contacts = (distance <= 8.0).astype(np.float32)
            ag_aa = np.asarray([one(aa) for aa in ag_seq], dtype=np.int8)
            ag_swap = np.asarray([one(aa) for aa in entry["antigen_swap"]["sequence"]], dtype=np.int8)
            cdr_swap = np.asarray([one(aa) for aa in entry["cdr_swap"]["sequence"]], dtype=np.int8)
            native = np.asarray([one(aa) for aa in entry["h3_sequence"]], dtype=np.int8)
            np.savez_compressed(
                out / "features" / f"{entry['id']}.npz",
                base_logits=base,
                h3_ca=h3_ca,
                ag_ca=ag_ca,
                distance=distance.astype(np.float32),
                contacts=contacts,
                ag_aa=ag_aa,
                ag_swap_aa=ag_swap,
                cdr_swap_aa=cdr_swap,
                native_aa=native,
            )
            index.append({"id": entry["id"], "split": entry["split"],
                          "npz": f"features/{entry['id']}.npz",
                          "n_h3": len(native), "n_ag": len(ag_aa)})
            print(f"[{i+1}/{len(manifest)}] {entry['id']} ok "
                  f"(H3 {len(native)}, Ag {len(ag_aa)})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[{i+1}/{len(manifest)}] {entry['id']} skip: {exc}", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"done: {len(index)}/{len(manifest)}")


if __name__ == "__main__":
    main()
