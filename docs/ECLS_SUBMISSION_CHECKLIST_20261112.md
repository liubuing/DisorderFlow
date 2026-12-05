# ECLS cross-architecture manuscript: submission checklist

> **SUPERSEDED (noted 2026-12-05).** This checklist was written for the
> standalone cross-architecture manuscript. That draft was integrated into
> the unified ECLS manuscript on 2026-11-17 and is not a separate
> submission, so the journal-choice, companion-disclosure and TODO items
> below no longer apply. The scientific-content rows remain an accurate
> index of the cross-architecture results, and the author-declaration items
> carry over to `release/ecls_v1/submission_metadata.json`.

Date: 2026-11-12. Local manuscript:
`publication/ecls_cross_arch_manuscript_draft_v1.md`.
Cover letter: `publication/ecls_cross_arch_cover_letter.md`.
Figures: `publication/figures/ecls_fig1..4_*.png/.pdf`.

## Scientific content

| Item | Status |
|---|---|
| M0 ProteinMPNN reference | frozen, 0.1723 [0.0592, 0.2919], 12/15 |
| M2 AntiFold cross-architecture | complete, 0.3069 [0.1241, 0.4971], 12/15 |
| M3 from-scratch, 3 seeds | complete; 0.188/0.200/0.013; 2/3 pass, 1 null |
| Antigen-context/peptide-identity ablation | complete; identity effect ~1e-8 in M0/M2/M3 |
| Homology-filtered M3 | complete; 0.1884 [0.0767, 0.2989], 11/15 |
| AAYL affinity endpoint | complete; +0.0094 / −0.0016, CIs span zero |
| Task-specific ranker | complete; composition weak, ECLS adds no signal |
| AGZArank head-to-head | pending: access requested via [issue #1](https://github.com/jenisbek-git/AGZArank/issues/1), 2026-11-12; no checkpoint for this manuscript |
| Epoch-20 seeds 2/3 | complete 2026-11-14: seed 2 0.246 (pass); seed 3 −0.0205, CI [−0.164, 0.137], 6/15 (null at every epoch). 3×5 scale-curve grid complete; epoch 20 is seed-dependent |

## Figures

- Fig 1: context vs identity (M0/M2/M3).
- Fig 2: three-seed scale curve; seed 3 null.
- Fig 3: AAYL task-specific ranker.
- Fig 4: per-antigen-cluster agreement.

All four are generated at 300 dpi with PDF counterparts.

## Manuscript structure

- Title, author placeholders, companion disclosure.
- Abstract with the 2/3 seed result.
- Introduction with Related Work (AGZArank, Janusz 2026, SimBinder-IF/ProteinDPO).
- Results 2.1–2.6.
- Discussion and Limitations (seed sensitivity, homology proxy, no wet lab).
- Methods 5.1–5.4.
- Figures 1–4 legends.
- Data availability.
- References with DOIs.
- TODO list.

## Pending before submission

1. Author list, affiliations, corresponding email, CRediT.
2. Funding, conflicts of interest, acknowledgements.
3. Manuscript/data license confirmation.
4. Journal choice and formatting: *Bioinformatics* (primary) or *PLOS
   Computational Biology* (alternative).
5. Supplementary tables: per-record scores, seed summary, homology exclusion
   list, AAYL per-family scores.
6. Optional: epoch-20 seed 3. AGZArank checkpoint request is filed (issue #1);
   add a head-to-head only if access is granted before submission.
7. Companion-manuscript disclosure wording checked against journal policy.

## Claim boundary (must remain)

- ECLS is a likelihood contrast, not binding/affinity/specificity.
- M2 is the robust cross-architecture result; M3 is partial and
  seed-dependent.
- Peptide identity is not read; peptide backbone presence is.
- No wet-lab measurement.
