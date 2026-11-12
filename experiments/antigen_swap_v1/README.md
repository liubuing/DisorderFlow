# ASCA v1 — Antigen-Swap Contrastive Adapter

Status: **completed (2026-11-12)**. Outcome: the adapter's recovery gain is
sequence-only (a no-antigen control matches it) and the adapter adds no stable
antigen-specific signal. The frozen complex-aware ProteinMPNN base itself
carries family-level antigen signal (donor swap sign 0.718), which the adapter
does not improve.

## Why this experiment exists

The 2026-11 ECLS/dils audit produced a clear split:

- native vs composition-matched shuffle is robustly separated by ECLS
  (408 SAbDab2-Epi rows, 98% positive, cluster CI [0.606, 0.703]);
- but ECLS/dils does **not** rank mutation effects (AB-bind rho -0.167,
  D44 -0.012, trastuzumab H3 -0.117) or design variants.

The frozen ProteinMPNN H3 conditional distribution is antigen-agnostic: it
cannot express "this H3 fits this antigen". ASCA tests whether a small,
explicitly antigen-conditioned correction on top of frozen ProteinMPNN can
learn that missing signal, without retraining or fine-tuning the backbone.

This is a **dry-lab** experiment. There are no binding or affinity labels in
the training set, and no claim about predicting binding is made.

## Data

Source: SAbDab2 LMDB complexes (same corpus as the ECLS panel).

Inclusion: H3 length 5-20 (IMGT `cdr_flag == 3`), >= 3 H3-antigen CA contacts
at 8 A, antigen length 5-500.

| item | value |
|---|---|
| records kept | 783 |
| train / val / test | 544 / 95 / 144 |
| antigen clusters | 361 |
| H3 clusters | 262 |
| mean H3-antigen contacts | 11.5 |
| split unit | antigen sequence cluster (70/15/15) |

Negatives per record:

- **antigen swap**: thread a donor antigen sequence (different antigen cluster,
  similar length, global alignment) onto the acceptor antigen backbone, keeping
  the native geometry. Mean identity to native 0.53; 2.7% of pairs are
  sequence-identical and are masked out of the contrastive term.
- **CDR swap**: replace the H3 with a donor H3 from a different H3 cluster.
  Mean identity 0.16.

No record-level leakage: train/val/test are separated by antigen cluster, and
the donor pools are drawn across clusters.

## Features (frozen)

For each complex, ProteinMPNN v_48_020 conditional probabilities with H3 as the
only design region, all other positions fixed. Saved per record:

- `base_logits` [N_H3, 20]
- `distance` [N_H3, N_ag] (CA-CA)
- `contacts` [N_H3, N_ag] (distance <= 8 A)
- `ag_aa`, `ag_swap_aa`, `cdr_swap_aa`, `native_aa`

## Model

`modules/antigen_adapter.py`: 4-head cross-attention from H3 positions
(query = linear(base logits)) to antigen residues (key/value = AA embedding),
with a distance pair bias in the attention logits. A zero-initialized delta
head outputs the 20-AA correction; at step 0 the adapter reproduces frozen
ProteinMPNN exactly. A contact head scores every H3-antigen pair.

## Losses

```
L = CE(native H3)
  + 0.2 * BCE(contacts, pos_weight=5)
  + 0.2 * mean_valid relu(0.5 - (CE_swap - CE_native))
  + 0.05 * relu(0.5 - (CE_cdr - CE_native))
```

The antigen term is the core signal: native H3 must be more likely under the
correct antigen than under a donor antigen threaded onto the same backbone.

## Evaluation protocol

Headline split: **test**, held out by antigen cluster. Reported with
cluster-bootstrap 95% CIs (2000 resamples over antigen clusters).

1. Native H3 recovery: CE and accuracy vs frozen base logits (perplexity).
2. Antigen-swap discrimination: dCE = CE(swap) - CE(correct), sign accuracy.
3. Same-composition identity shuffle control: permute antigen identities across
   positions. If the adapter's gain survives identity permutation, it is using
   composition rather than antigen-specific placement.
4. CDR-swap dCE.
5. Contact AUPRC / AUROC / precision@10, against the contact prevalence.
6. Correlation of swap dCE with the number of H3-antigen contacts.

## Results (test = 144 complexes / 54 antigen clusters, held out)

Cluster-bootstrap 95% CIs in brackets. `identity gain` is CE(permuted
antigen) - CE(correct antigen), i.e. the part of the correction that depends
on which residue sits where.

| model | CE | CE gain | swap dCE | swap sign | identity gain |
|---|---|---|---|---|---|
| frozen ProteinMPNN | 1.675 | — | 0 | 0.50 (by construction) | 0 |
| ASCA v1 (1 natural donor, CE-selected) | 1.541 | 0.134 [0.079, 0.216] | 0.070 | 0.556 [0.455, 0.695] | 0.025 [-0.011, 0.072] |
| ASCA v2 (4 natural donors) | 1.625 | 0.050 [-0.107, 0.198] | 0.126 | 0.577 [0.486, 0.682] | 0.096 [0.010, 0.176] |
| ASCA v4 (natural + 2 permuted negatives) | 1.522 | 0.153 [0.054, 0.243] | 0.023 | 0.521 [0.427, 0.647] | -0.008 [-0.035, 0.013] |
| **no-antigen control** (context zeroed) | 1.513 | **0.162 [0.103, 0.220]** | 0.000 | 0.000 | 0.000 |

Paired by complex, against the no-antigen control:

- v1 - control: CE gain difference **-0.028 [-0.079, 0.042]**
- v4 - control: CE gain difference **-0.009 [-0.055, 0.029]**

Training-set behaviour explains the failure mode: v2 reaches train CE 0.713
(78% H3 recovery vs 52% base) and train swap sign 0.944, while held-out swap
sign is 0.577. The capacity is spent memorising the 544 training complexes.
Strong regularisation (v3a, dim 32, dropout 0.2, weight decay 1e-2) removes
the overfitting but also collapses the antigen hinge (val dCE ~0.0004).

An earlier aggregate-hinge variant (before the per-record refactor) gave test
swap sign 0.641 [0.522, 0.748]; the reproduced per-record version gives 0.556
[0.455, 0.695]. The spread across four objectives (0.52-0.64, CIs usually
touching 0.50) is the main result: the adapter's own antigen signal is fragile.

## Frozen-base swap diagnostic (added 2026-11-12)

The ASCA evaluation swapped only the adapter's antigen input; the base logits
were always computed with the native antigen. But ProteinMPNN parses the full
complex (H+L+P) — `--pdb_path_chains H` only selects the design chain — so its
H3 likelihood already depends on the antigen sequence. We therefore re-ran the
frozen base with a donor/permuted antigen on the same backbone
(`scripts/diagnose_base_swap.py`). Test split, cluster bootstrap:

| antigen swap | n | dCE | sign accuracy |
|---|---|---|---|
| donor from a different cluster | 142 | +0.033 [0.017, 0.053] | 0.718 [0.633, 0.810] |
| composition-matched permutation | 143 | +0.068 [0.044, 0.100] | 0.748 [0.669, 0.824] |
| same-cluster homolog | 39 | +0.023 [-0.005, 0.038] | 0.513 [0.226, 0.667] |

The frozen base already prefers the correct antigen over a donor or a
composition-matched permutation, with no training. The same-cluster homolog
control is null, so the signal is family-level / sequence-structure
self-consistency, not fine discrimination between close homologs.

Paired against the adapter on the donor test set: base sign 0.718; v1 0.556
(base-only correct 26.8%, adapter-only 10.6%); v4 0.521 (base-only 37.3%,
adapter-only 17.6%). The adapter delta is essentially uncorrelated with the
base signal (Pearson 0.16 for v1, 0.01 for v4) and adds no stable value.

**Consequence:** the system-level antigen signal comes from the frozen base,
not from ASCA. Future evaluations must re-run the base under the swapped
antigen; keeping base logits fixed, as the adapter benchmark did, hides the
base signal and unfairly asks a small adapter to learn it from scratch.

## Variant-ranking checks (added 2026-11-12)

**D44 / 1MLC (2,048 single mutations; Binder higher = stronger).**
`dlogp_native` is logP(mut) - logP(wt) on the native lysozyme complex;
`dlogp_perm` repeats it on a composition-matched permuted lysozyme;
`dils_swap = dlogp_native - dlogp_perm`.

| score | rho vs Binder | partial rho (control BLOSUM62) |
|---|---|---|
| dlogp_native | 0.319 | 0.223 |
| dlogp_perm | 0.325 | 0.226 |
| dils_swap | -0.101 | -0.085 |
| BLOSUM62 | 0.374 | — |

The frozen base ranks D44 mutations well, but the permuted-antigen control is
equally good and the swap difference is anti-correlated. The ranking is
generic mutation tolerance (sequence-structure compatibility), not antigen
recognition. This also explains the earlier `dils` null: subtracting the
stripped score removes the useful generic component without adding antigen
specificity.

**Trastuzumab / 1N8Z (152 11-aa H3 variants; Binder higher = stronger).**
The existing per-variant ProteinMPNN runs give `NLL_native`; a new
permuted-HER2 run gives `NLL_perm` (`scripts/abcdr_trast_antigen_swap_v1.py`).

| score | rho vs Binder | p |
|---|---|---|
| NLL_native | -0.017 | 0.84 |
| NLL_perm | 0.013 | 0.87 |
| delta = NLL_perm - NLL_native | 0.040 | 0.62 |

No ranking signal, consistent with the earlier ECLS advantage null
(rho -0.117, p=0.15). Multi-mutant H3 variants are not ranked by the frozen
base or by the antigen-swap delta.

## Interpretation

1. **Positive, useful:** frozen ProteinMPNN's H3 conditional distribution is
   miscalibrated. A tiny sequence-only correction improves H3 recovery CE by
   ~0.16 (perplexity 5.33 -> 4.53) on unseen antigen families. This is a
   deployable recalibration baseline and does not need antigen input.
2. **The adapter adds nothing:** the frozen complex-aware base already carries
   family-level antigen signal (donor sign 0.718, permutation sign 0.748), and
   the adapter's delta is uncorrelated with it. The cross-attention adapter is
   not an improved antigen-conditioned designer.
3. The contact head reaches AUROC ~0.66 / AUPRC ~0.12 against a 0.7%
   prevalence, but it is trained with direct contact labels and is not
   evidence that the sequence-correction path uses antigen identity.

## Why it likely failed

- Only 544 training complexes; antigen-specific compatibility is a
  high-variance function and the model memorises rather than generalises.
- One backbone per complex; the same antigen sequence appears on one geometry,
  so the model cannot separate sequence compatibility from structure.
- Attention pools ~100 antigen residues; identity differences wash out unless
  the pair bias is very sharp.
- No binding/affinity labels: the swap objective is a proxy, and donor
  antigens differ in composition as well as position (partly addressed by the
  permuted-negative arm, which did not rescue generalisation).

## What would be worth trying next

- Scale to thousands of complexes and split by both antigen and antibody
  cluster; add structure-based pair features (contact maps, surface
  hydrophobicity) instead of learned attention over identities.
- Use a pretrained antibody-antigen model (e.g. AbLang/ESM-IF style) as the
  frozen base rather than ProteinMPNN, which was not trained on complexes.
- Treat the contact head as a reranker for generated H3 candidates and test it
  with the existing ECLS/AF2 evaluation stack, rather than as a sequence
  likelihood correction.

## Pre-registered go/no-go

- **Pass**: test swap sign accuracy >= 0.60 with cluster-bootstrap CI lower
  bound > 0.50, and native CE not worse than base by more than 0.05.
- **Weak**: sign accuracy 0.53-0.60, or pass only on train/val.
- **Fail**: sign accuracy <= 0.53 on test, or gains vanish under the identity
  shuffle control. A fail is reported as a negative result; the adapter is not
  presented as an improved designer.

**Outcome:** fail. The reproduced v1 reaches 0.556 [0.455, 0.695]; v4 reaches
0.521 [0.427, 0.647]; the no-antigen control has zero swap signal by
construction while matching recovery gain. Only the earlier aggregate-hinge
variant cleared 0.60, and that result did not reproduce after the loss
refactor. The core hypothesis is **not supported**.

## Reproduce

```bash
python scripts/build_antigen_swap_dataset.py \
  --lmdb <sabdab2_train.lmdb> --lmdb <sabdab2_val.lmdb> \
  --lmdb <sabdab2_test.lmdb> --out data/antigen_swap_v1
python scripts/precompute_antigen_swap_features.py
python scripts/add_antigen_swap_donors.py          # 3 extra natural donors
python scripts/train_antigen_adapter.py            # v2 configuration
python scripts/evaluate_antigen_adapter.py

# sequence-only control (context zeroed)
python scripts/train_antigen_adapter.py --no-antigen --lambda-antigen 0 \
  --max-donors 1 --dim 32 --dropout 0.1 --weight-decay 1e-3 --select ce \
  --out data/antigen_swap_v1/adapter_noantigen.pt
python scripts/evaluate_antigen_adapter.py \
  --adapter data/antigen_swap_v1/adapter_noantigen.pt \
  --out data/antigen_swap_v1/eval_noantigen.json
```

Training and evaluation accept `--device cpu` because the adapter is small;
this is the recommended mode when the GPU is occupied.
