# ECLS claim-to-evidence map

Updated 2026-09-28. Every inferential claim in the current main narrative is assigned an evidence class.

| Claim | Evidence | Status and limit |
|---|---|---|
| Mean native-versus-shuffle ECLS advantage is positive | h3_ecls_temporal_final_v1/final_decision.json and results.json; 31 structures / 15 clusters | Primary one-time final; 0.172281, CI [0.059156, 0.291920], 12/15 positive |
| Adaptation showed the effect | h3_ecls_adaptation_v1/results.json; 46 clusters | Exposed development, not independent confirmation |
| Universal ranking superiority is unestablished | h3_candidate_reranking_dev_v1/results.json; seven clusters | Mean NNR gain 0.055952; CI crosses zero; gate failed |
| Generator-aware retrieval exceeds random in development | h3_generator_calibration_v1/analysis.json | Exploratory; previously exposed development panel |
| Calibration superiority over complex NLL is unestablished | Same analysis | Gain 0.186508; CI [-0.001984, 0.329365] |
| Temporal result has post hoc sign-flip sensitivity support | h3_ecls_statistical_summary_v1/analysis.json | Supplementary analysis from saved results, not a new final |

No support is claimed for experimental binding, affinity, specificity, therapeutic efficacy, universal candidate ranking, exposure-free generalization or successful antibody design. PAE and historical platform results are outside the primary evidence. The stripped reference is not an experimental unbound structure; counterfactual shuffles are not measured non-binders.

The editorial title has changed; the frozen scientific endpoint and its original title remain in the unmodified scope registry as historical provenance.


## Secondary extensions adopted 17 November 2026

| Claim | Saved evidence | Status and limit |
|---|---|---|
| AntiFold reproduces the structural contrast | results/ecls_cross_arch_v1/decision_m2.json | Same 31 structures / 15 clusters; 0.306928 [0.124085, 0.497105]; training exposure not controlled |
| From-scratch reproduction is seed-dependent | decision_m3_seeds.json and all scale_curve.json files | Filtered arm only; epoch 10: 2/3 pass; epoch 20: 1/3 pass; 15/15 cells complete; no robust training-scale trend |
| M3 ECLS does not track the AAYL endpoint in this retrospective | decision_aayl_m3.json and aayl_m3/scores.json | 508 variants, two lineages, one antigen; +0.0094 / -0.0016; public assay-derived estimates, no new SPR/BLI |
| Peptide-identity shuffling has negligible effect under the tested inputs | recorded context ablation; ECLS_CROSS_ARCH_STATUS_20261111.md | Backbone-only input limitation; not biological sequence specificity |

These checks do not enlarge the primary inference unit count or modify the original frozen final. No universal architecture, training independence, binding, affinity prediction or designed-binder claim is made. The earlier cross-architecture draft is integrated, not submitted separately.
