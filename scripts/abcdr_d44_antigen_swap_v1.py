#!/usr/bin/env python
"""Antigen-swap scores for the D44 single-mutation benchmark.

Reuses the existing D44.1 / 1MLC complex and per-mutation table. Only two new
ProteinMPNN runs are needed (heavy and light chain designable on a
composition-matched permuted lysozyme), because single mutations can be scored
analytically from the per-position log-probability matrix.

For each mutation:
  dlogp_native = logP(mut) - logP(wt) | native lysozyme
  dlogp_perm   = logP(mut) - logP(wt) | permuted lysozyme
  dils_swap    = dlogp_native - dlogp_perm

dils_swap > 0 means the mutation is more favored when the correct antigen
sequence is present.
"""
from __future__ import annotations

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
import abcdr_d44_v1 as base  # noqa: E402
from abcdr_d44_v1 import ALPHABET, DATA, PDB, standard_aa  # noqa: E402

SWAP_OUT = ROOT / "results/hf_aux_benchmark_v1/abcdr_binding/d44_antigen_swap"
SWAP_WORK = SWAP_OUT / "work"
AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def permute_chain(structure, chain_id: str, seed: int) -> str:
    model = next(structure.get_models())
    residues = [r for r in model[chain_id]
                if r.id[0] == " " and standard_aa(r) is not None]
    sequence = [standard_aa(r) for r in residues]
    permuted = list(sequence)
    random.Random(seed).shuffle(permuted)
    for residue, aa in zip(residues, permuted):
        residue.resname = AA1_TO_3[aa]
    return "".join(permuted)


def main():
    SWAP_OUT.mkdir(parents=True, exist_ok=True)
    SWAP_WORK.mkdir(parents=True, exist_ok=True)
    native_work = base.WORK
    base.WORK = SWAP_WORK

    # rebuild the same renumbered complex, then permute lysozyme (chain E)
    structure = PDBParser(QUIET=True).get_structure("d44", str(PDB))
    permuted = permute_chain(structure, "E", seed=20261112)
    complex_pdb = SWAP_WORK / "d44_complex_permag" / "d44_complex_permag.pdb"
    lengths = base.write_renumbered(structure, ["B", "A", "E"], complex_pdb)
    print(f"permuted lysozyme length {len(permuted)}", flush=True)

    h_perm = base.run_mpnn(
        "d44_H_complex_permag", complex_pdb, "B",
        {"B": [], "A": list(range(1, lengths["A"] + 1)),
         "E": list(range(1, lengths["E"] + 1))})
    l_perm = base.run_mpnn(
        "d44_L_complex_permag", complex_pdb, "A",
        {"A": [], "B": list(range(1, lengths["B"] + 1)),
         "E": list(range(1, lengths["E"] + 1))})

    native_h = np.load(
        native_work / "d44_H_complex/conditional_probs_only/d44_complex.npz")
    native_l = np.load(
        native_work / "d44_L_complex/conditional_probs_only/d44_complex.npz")
    maps = {}
    for chain, payload in (("H", native_h), ("L", native_l)):
        log_p = payload["log_p"][0]
        rows = np.where(payload["design_mask"] > 0)[0]
        maps[chain] = {i + 1: log_p[row] for i, row in enumerate(rows)}

    frame = pd.read_csv(DATA)
    heavy = frame.Heavy_Sequence.value_counts().index[0]
    light = frame.Light_Sequence.value_counts().index[0]
    rows = []
    for _, record in frame.iterrows():
        for chain, sequence, reference, perm_logp in (
                ("H", record.Heavy_Sequence, heavy, h_perm),
                ("L", record.Light_Sequence, light, l_perm)):
            if sequence == reference or len(sequence) != len(reference):
                continue
            diffs = [(i, reference[i], sequence[i]) for i in range(len(reference))
                     if reference[i] != sequence[i]]
            if len(diffs) != 1:
                continue
            index, wt, mut = diffs[0]
            wi, mi = ALPHABET.index(wt), ALPHABET.index(mut)
            native_logp = maps[chain][index + 1]
            d_native = float(native_logp[mi] - native_logp[wi])
            d_perm = float(perm_logp[index + 1][mi] - perm_logp[index + 1][wi])
            rows.append({
                "chain": chain, "position": index + 1, "wt": wt, "mut": mut,
                "binder": float(record.Binder),
                "dlogp_native": d_native,
                "dlogp_perm": d_perm,
                "dils_swap": d_native - d_perm,
                "blosum62": float(base.BLOSUM[wt, mut]),
            })
    scores = pd.DataFrame(rows)
    scores.to_csv(SWAP_OUT / "scores.csv", index=False)
    summary = {"n": int(len(scores))}
    for score in ("dlogp_native", "dlogp_perm", "dils_swap", "blosum62"):
        rho, p = spearmanr(scores[score], scores["binder"])
        summary[score] = {"rho": float(rho), "p": float(p)}
        print(score, "rho", round(float(rho), 3), "p", round(float(p), 5), flush=True)
    summary["by_chain"] = {
        chain: {score: float(spearmanr(group[score], group["binder"]).statistic)
                for score in ("dlogp_native", "dils_swap", "blosum62")}
        for chain, group in scores.groupby("chain")
    }
    (SWAP_OUT / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
