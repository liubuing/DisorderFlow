#!/usr/bin/env python
"""Antigen-swap score for the trastuzumab H3 variant library.

For each 11-aa CDR-H3 variant on the 1N8Z scaffold:
  NLL_native = NLL(variant H3 | native HER2)
  NLL_perm   = NLL(variant H3 | composition-matched permuted HER2)
  delta      = NLL_perm - NLL_native

A variant whose likelihood depends on the correct antigen placement has
delta > 0. We correlate delta (and NLL_native) with the Binder label.

The native per-variant ProteinMPNN runs already exist under
results/hf_aux_benchmark_v1/abcdr_binding/trast_h3; only the permuted-antigen
runs are new.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "hf_aux_benchmark_v1"))
import abcdr_trast_h3_v1 as base  # noqa: E402
from abcdr_trast_h3_v1 import (  # noqa: E402
    ALPHABET, DATA, H3_LEN, H3_START, OUT, PDB, WORK,
    chain_residues, standard_aa,
)

SWAP_OUT = ROOT / "results/hf_aux_benchmark_v1/abcdr_binding/trast_h3_antigen_swap"
SWAP_WORK = SWAP_OUT / "work"
base.WORK = SWAP_WORK  # route the reused MPNN runner to the new work dir
AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def permute_chain(structure, chain_id: str, seed: int) -> str:
    """Composition-matched permutation of one chain's residue identities."""
    model = next(structure.get_models())
    residues = [r for r in model[chain_id]
                if r.id[0] == " " and standard_aa(r) is not None]
    sequence = [standard_aa(r) for r in residues]
    permuted = list(sequence)
    random.Random(seed).shuffle(permuted)
    for residue, aa in zip(residues, permuted):
        residue.resname = AA1_TO_3[aa]
    return "".join(permuted)


def nll(logp: dict, sequence: str, indices) -> float:
    return -sum(float(logp[i][ALPHABET.index(aa)])
                for i, aa in zip(indices, sequence)) / len(sequence)


def main():
    SWAP_OUT.mkdir(parents=True, exist_ok=True)
    SWAP_WORK.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    frame = pd.read_csv(DATA)
    frame = frame[frame.CDRH3.str.len() == H3_LEN].reset_index(drop=True)
    if args.limit:
        frame = frame.head(args.limit)
    structure = PDBParser(QUIET=True).get_structure("1n8z", str(PDB))
    # permute HER2 (chain A) once; the light chain C is unchanged
    permuted_sequence = permute_chain(structure, "A", seed=20261112)
    print(f"variants {len(frame)}; permuted HER2 chain A length {len(permuted_sequence)}",
          flush=True)

    h3_indices = list(range(H3_START + 1, H3_START + 1 + H3_LEN))
    rows = []
    for index, record in frame.iterrows():
        variant = record.CDRH3
        name = f"trast_{index:04d}"
        native_npz = WORK / f"{name}_complex/conditional_probs_only/{name}_complex.npz"
        if not native_npz.exists():
            print(f"{index} missing native run", flush=True)
            continue
        complex_pdb = SWAP_WORK / name / f"{name}_complex_permag.pdb"
        lengths = base.write_structure(structure, variant, complex_pdb, ("B", "A", "C"))
        try:
            perm_logp = base.run_mpnn(
                f"{name}_permag", complex_pdb, "B",
                {"B": [], "A": list(range(1, lengths["A"] + 1)),
                 "C": list(range(1, lengths["C"] + 1))})
        except Exception as exc:  # noqa: BLE001
            print(f"{index} mpnn failed: {exc}", flush=True)
            continue

        native = np.load(native_npz)
        native_logp = native["log_p"][0]
        rows_native = np.where(native["design_mask"] > 0)[0]
        native_map = {i + 1: native_logp[row]
                      for i, row in enumerate(rows_native)}
        nll_native = nll(native_map, variant, h3_indices)
        nll_perm = nll(perm_logp, variant, h3_indices)
        rows.append({
            "h3": variant,
            "binder": float(record.Binder),
            "nll_native": float(nll_native),
            "nll_perm": float(nll_perm),
            "delta": float(nll_perm - nll_native),
        })
        print(f"{index} {variant} Binder={record.Binder:.3f} "
              f"NLL {nll_native:.4f} perm {nll_perm:.4f} "
              f"d={nll_perm - nll_native:+.4f}", flush=True)

    scores = pd.DataFrame(rows)
    scores.to_csv(SWAP_OUT / "scores.csv", index=False)
    summary = {"n": int(len(scores))}
    for score in ("delta", "nll_native", "nll_perm"):
        rho, p = spearmanr(scores[score], scores["binder"])
        summary[score] = {"rho": float(rho), "p": float(p)}
    (SWAP_OUT / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
