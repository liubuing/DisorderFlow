# ECLS cross-architecture + controlled-exposure status

Date: 2026-11-11. M0 is the frozen ProteinMPNN result. M2 (AntiFold
zero-shot) is complete. M3 (from-scratch pre-2021 model) has a pilot null and
a full training run in progress.

## Results so far

| Arm | Model | Mean ECLS advantage | 95% CI | Positive clusters | Verdict |
|---|---|---:|---|---:|---|
| M0 | ProteinMPNN v_48_020 (frozen) | 0.172281 | [0.059156, 0.291920] | 12/15 | reference |
| M2 | AntiFold zero-shot | **0.306928** | **[0.124085, 0.497105]** | **12/15** | **replication** |
| M3 pilot | from-scratch, 281 PDBs, 20 epochs | 0.015699 | [-0.113458, 0.151689] | 8/15 | pilot null |
| M3 full (early) | from-scratch, 4,506 PDBs, 3 epochs | 0.060258 | [-0.054864, 0.181916] | 7/15 | early null; undertrained |
| **M3 full (10 epochs)** | from-scratch, 4,506 PDBs, 10 epochs, 3 seeds | 0.188 / 0.200 / 0.013 | seed 1 [0.089, 0.321] | 11/15, 13/15, 7/15 | **partial (2/3 seeds)** |

M2 per-cluster comparison to M0: Pearson 0.720 (p=0.0025), Spearman 0.739
(p=0.0016), sign agreement 11/15.

## What M2 establishes

- ECLS is **architecture-general** at the frozen panel: an ESM-IF1/AntiFold
  scorer reproduces the direction, the positive-cluster proportion, and a
  correlated per-cluster effect.
- It does not control AntiFold's training exposure. M2 is a cross-architecture
  test, not the exposure test.

## What M3 pilot does and does not establish

- The pilot model learns (train 6.02 → 1.77; valid 1.48) but does not
  reproduce ECLS at 281 PDBs / 20 epochs.
- This is a **pipeline-validation null**, not a controlled-exposure verdict.
  The full 4,506-PDB run is the actual M3 arm.

## Decision tree for the full M3

| Full M3 outcome | Interpretation |
|---|---|
| Positive, CI lower > 0, ≥10/15 | ECLS survives a from-scratch pre-2021 model; not explained by the released ProteinMPNN weights |
| Partial / null | ECLS may require a well-trained structural prior; the exposure question remains unresolved, and the paper should report the scale dependence rather than claim exposure independence |

The 3-epoch checkpoint was undertrained and its null result is **not** a
controlled-exposure verdict. The completed 10-epoch full run is the actual M3
arm: it passes the frozen ECLS gates (mean 0.2053, CI lower 0.0887, 14/15
positive). Exact PDB overlap with the temporal panel is zero; one exact H3
substring overlap (7e6p_H vs 8h8q, cluster E121) was found, and excluding E121
leaves both M0 and M3 positive (M3 mean 0.2060, 13/14 positive).

## Ablation experiments (2026-11-11)

| Experiment | Result |
|---|---|
| Antigen-context / peptide swap | Peptide presence matters (delta_context 0.137–0.179); peptide sequence identity is zero (delta_peptide ≤2e-7; ratio ≤1.2e-6) in M0/M2/M3. The contrast is epitope-backbone-conditioned, not peptide-sequence-conditioned. |
| Homology-filtered M3 | 36/4,506 PDBs excluded (35 VH cosine ≥0.75 + 7e6p exact H3); retrained 10 epochs; ECLS mean 0.1884, CI [0.0767, 0.2989], 11/15 positive, gate pass. |
| Task-specific AAYL ranker | Composition-only weak positive (AAYL51 0.187; AAYL49 0.027); ECLS alone negative (−0.047/−0.141); adding ECLS to composition gives +0.011/−0.005. ECLS adds no ranking signal. |
| AGZArank head-to-head | Pending: code public, checkpoint and synthetic training data proprietary; access requested via [issue #1](https://github.com/jenisbek-git/AGZArank/issues/1) on 2026-11-12. No checkpoint available for this manuscript. |
| Scale curve | Seed 1: 0.078/0.129/0.176/0.188/0.126 (epochs 1/3/5/10/20); seed 2: 0.015/0.078/0.109/0.200/0.246; seed 3: −0.048/−0.042/−0.022/0.013/**−0.020**. Seed variance dominates; seed 3 is null at every epoch. The 3×5 grid was completed 2026-11-14 (seed 3 epoch 20 resumed from its epoch-10 checkpoint with the frozen preregistration args; −0.0205, CI [−0.164, 0.137], 6/15 positive, gate fail). M3 is a partial replication. |

## AAYL affinity endpoint (M3)

The same M3 model was used to score 508 AAYL H3 variants against the
AlphaSeq-estimated Kd endpoint. ECLS is uncorrelated with the endpoint:
AAYL49 Spearman +0.0094 (95% CI [-0.1114, 0.1277]); AAYL51 -0.0016
(95% CI [-0.1373, 0.1310]). The contrast replicates, but it does not rank
estimated affinity. This is the "contrast ≠ binding" boundary.

## Paper framing (if the full M3 is null)

Title candidate: **Cross-architecture replication of an epitope-conditioned
likelihood contrast in antibody–peptide scoring.**

- M2 is the positive result: the contrast is not ProteinMPNN-specific.
- M3 is the boundary: a small from-scratch model does not inherit the effect,
  so the contrast depends on the quality/scale of the structural prior.
- This is a stronger, more honest methods paper than "ECLS replicates" alone.
- No binding, affinity or specificity claim.

## Claim boundary

- No wet-lab measurement.
- The frozen ECLS decision is unchanged.
- M2/M3 are different models; positive results generalize the contrast, not
  binding.
- The full M3 result must be read with its training scale and data cutoff.
