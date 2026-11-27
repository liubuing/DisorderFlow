# Supplementary methods and results

*Peptide contributions to native H3 recognition and candidate ranking in antibody inverse folding · Bioinformatics Original Paper · 26 November 2026*

## S1 Structural mapping and inference

Official SAbDab2 VH_numerable_seq and CDRH3 annotations were mapped exactly to parsed heavy-chain coordinates. Insertion codes were retained during mapping. Heavy, light and peptide chain roles were explicit; light chains were retained when present. A record required an H3-peptide minimum heavy-atom distance no greater than 4.5 angstrom. Contiguous chain-local numbering was used for ProteinMPNN input masks.

The publication audit considered PDB identity, official antibody and antigen clusters, paired-antibody identity, VH, VL, exact H3 and peptide sequence. Near-duplicate identity/coverage thresholds were 0.90/0.90 for VH and VL, 0.80/0.80 for H3 and 0.70/0.80 for peptide. Later-split records connected to earlier records on any frozen exact, official-cluster or near-duplicate axis were excluded. 

The adaptation panel selected one representative per official antigen cluster. The temporal final contained 31 instances from 21 PDB entries aggregated into 15 antigen clusters after the documented ProteinMPNN training snapshot. The saved record identifiers and temporal cluster assignments accompany the portable results. Frozen split audits and model inputs remain separate source assets; date filtering is not proof of complete pretraining independence.

ProteinMPNN v_48_020 was used in backbone-only conditional-probability mode. Only heavy-chain H3 positions were scored, with mean negative natural log probability reported in nats per residue. Fab coordinates were identical between the complex and peptide-stripped contexts. The legacy field name apo_h3_nll denotes this stripped, complex-derived reference; it must not be interpreted as an experimental apo structure.

The frozen generator targeted up to 200 unique non-native composition-matched shuffles per record, capped by the available permutations. All 31 temporal records and 44 of 46 adaptation records had 200 controls. The remaining two adaptation records had five-residue H3 sequences with 119 possible non-native permutations; all 119 were used. Controls were seeded and deduplicated, not independent draws with replacement. ECLS equals complex NLL minus stripped-reference NLL, and native advantage equals mean shuffle ECLS minus native ECLS. Mean effects and confidence intervals operate on antigen-cluster means, with equal cluster weight. All fields retain the original recorded precision.

The original bootstrap used NumPy's default random generator, 10,000 samples with replacement and the 0.025/0.975 empirical quantiles. The fixed seed was 2281 for adaptation and 2309 for the temporal final. The final gates were median advantage at least 0.1, positive advantage in at least 70% of clusters, and a lower mean-interval bound above zero. The final decision records attempt one, terminal true and rerun_permitted false.

The supplied verifier operates solely on saved JSON scores. It checks record effects, cluster membership and equally weighted aggregates, then recomputes the bootstrap with those seeds. Six-decimal score rounding can produce sub-micro-unit differences when arithmetic is repeated: paired score and record-effect checks allow 3e-6, stored cluster means 1e-9 and final aggregates 1e-6. It also reconstructs the 63 development-pool ranks, the universal gain interval (seed 2467), and the exploratory calibrated intervals over random (2522) and complex NLL (2523), each with 10,000 resamples. Plotted cluster values and the endpoint table are checked against the saved evidence. The reanalysis uses saved scores.

**Table S1. Main endpoints.** Native advantage is measured in nats per H3 residue. Retrieval gain is a difference in normalized ranks. Confidence intervals resample antigen clusters.

| Endpoint | Clusters | Mean | 95% interval | Evidence class |
|---|---:|---:|---|---|
| Adaptation ECLS advantage | 46 | 0.217481 | [0.146050, 0.289555] | Exposed adaptation |
| Temporal ECLS advantage | 15 | 0.172281 | [0.059156, 0.291920] | One-time final |
| Universal rank gain over complex NLL | 7 | 0.055952 | [-0.191667, 0.271825] | Failed development gate |
| Calibrated rank gain over random | 7 | 0.353175 | [0.166667, 0.496032] | Exploratory |
| Calibrated rank gain over complex NLL | 7 | 0.186508 | [-0.001984, 0.329365] | Superiority unestablished |

**Table S2. All temporal antigen clusters.** Percentiles describe the position of native H3 among its composition-matched alternatives. Higher percentiles favor the native sequence.

| Cluster | Structures | Mean ECLS advantage | Native complex-NLL percentile | Native delta percentile |
|---|---:|---:|---:|---:|
| E121 | 1 | 0.340497 | 1.000 | 0.995 |
| E149 | 1 | -0.213232 | 0.985 | 0.025 |
| E167 | 2 | 0.147580 | 1.000 | 0.812 |
| E181 | 1 | -0.054341 | 1.000 | 0.000 |
| E19 | 8 | 0.019270 | 1.000 | 0.537 |
| E192 | 1 | 0.599457 | 1.000 | 0.995 |
| E213 | 1 | 0.112986 | 0.985 | 0.710 |
| E214 | 1 | -0.125489 | 0.995 | 0.055 |
| E27 | 1 | 0.078380 | 1.000 | 0.870 |
| E37 | 3 | 0.118699 | 0.998 | 0.680 |
| E57 | 2 | 0.388134 | 1.000 | 0.998 |
| E64 | 4 | 0.485506 | 0.999 | 0.961 |
| E73 | 2 | 0.471925 | 1.000 | 0.988 |
| E75 | 2 | 0.119542 | 1.000 | 0.815 |
| E91 | 1 | 0.095303 | 1.000 | 0.750 |

Exact sign flips on all 32,768 assignments gave two-sided P = 0.014221 for the temporal contrast. Omitting one cluster at a time gave means between 0.141769 and 0.199818. For the 46 adaptation clusters, one million sign flips with a plus-one correction gave P = 9.999990 × 10⁻⁷. Benjamini–Hochberg adjusted values for the two global tests were approximately 2.0 × 10⁻⁶ and 0.014221 for adaptation and temporal data, respectively. These tests followed the frozen decision.

## S2 Candidate pools and exploratory calibration

The seven-cluster development experiment used BFN, ProteinMPNN and ESM-IF. Each generated eight H3 candidates for three predetermined seeds. Fab and peptide coordinates were available to BFN and ProteinMPNN. ESM-IF received multichain coordinates without context-chain sequences. Invalid sequences and duplicates were recorded, with no ECLS-dependent filtering. BFN retained eight unique candidates per generator-seed pool; ProteinMPNN retained 2-8 (mean 5.43), and ESM-IF retained 1-2 (mean 1.48). No invalid or native-identical generated sequence occurred. The native sequence was inserted once.

Normalized native rank is 1 - (rank - 1)/(pool size - 1), with average ranks for ties. Results are averaged across seeds within generator and equally across generators within antigen cluster. A candidate or a seed does not create another biological replicate. Pool-size differences and the small ESM-IF pools remain limitations.

**Table S3. Normalized native rank (NNR) by candidate generator.** Each generator contributes three seeds per cluster. Gains subtract the full-complex rank from the ECLS rank.

| Generator | Mean ECLS NNR | Mean complex-NLL NNR | Mean gain | Gain 95% CI |
|---|---:|---:|---:|---|
| BFN | 0.845238 | 1.000 | -0.154762 | [-0.428571, -0.011905] |
| ESM-IF | 0.714286 | 1.000 | -0.285714 | [-0.571429, 0.000000] |
| ProteinMPNN | 0.608333 | 0.000 | 0.608333 | [0.333333, 0.857143] |
| Pooled (equal generators) | 0.722619 | — | 0.055952 | [-0.191667, 0.271825] |

The generator-calibrated contrast is complex NLL minus lambda times stripped-reference NLL. ProteinMPNN lambda was examined from 0 to 3 in steps of 0.05 on the 46 exposed adaptation clusters. The fixed selection rule chose the smallest coefficient with mean normalized native rank at least 0.95 and top-1 fraction at least 0.90, yielding 1.75. BFN and ESM-IF retained one because comparable generator-specific adaptation pools were unavailable.

The seven development clusters had already been evaluated at lambda one. Calibration is therefore exploratory. Mean generator-aware NNR was 0.853175; six of seven clusters exceeded 0.5. Leave-one-cluster-out means ranged from 0.828704 to 0.937500. The exact two-sided sign-flip P value for gain over random was 0.046875, while the comparison with complex NLL gave P=0.171875. ProteinMPNN's descriptive generator-level comparison with random had Benjamini-Hochberg q = 0.046875. Such adjustment does not correct the preceding adaptive choice of analysis.

## S3 Model dependence and direction of the affinity endpoint

AntiFold met all four prespecified conditions: a positive mean, a mean interval above zero, at least ten positive clusters and a mean between one-half and twice the ProteinMPNN reference value. Its mean was 1.78 times the reference. Both models scored the same 31 instances.

Filtered M3 used 4,470 pre-2021 training PDB entries after removing 35 by a VH triplet cosine-similarity cutoff of 0.75 and one by exact H3 identity. The network used three encoder and three decoder layers, 128 hidden dimensions, 48 neighbors and masked-residue NLL. Confidence intervals in Table S4 summarize cluster variation within each run.

**Table S4. All seed–epoch combinations of filtered M3.** Passing requires a median A of at least 0.1, at least 70% positive clusters and a mean confidence interval above zero.

| Seed | Epoch | Mean native advantage | 95% CI | Positive clusters | Gate |
|---|---:|---:|---|---:|---|
| 20261111 | 1 | 0.077774 | [-0.047806, 0.215125] | 8/15 | fail |
| 20261111 | 3 | 0.128717 | [0.010067, 0.260136] | 8/15 | fail |
| 20261111 | 5 | 0.175995 | [0.073902, 0.285267] | 11/15 | pass |
| 20261111 | 10 | 0.188379 | [0.076693, 0.298913] | 11/15 | pass |
| 20261111 | 20 | 0.125565 | [0.022847, 0.234966] | 10/15 | fail |
| 20261112 | 1 | 0.014823 | [-0.058679, 0.082921] | 8/15 | fail |
| 20261112 | 3 | 0.078230 | [0.006071, 0.150226] | 11/15 | fail |
| 20261112 | 5 | 0.109404 | [0.037536, 0.181424] | 11/15 | fail |
| 20261112 | 10 | 0.200147 | [0.097242, 0.313428] | 13/15 | pass |
| 20261112 | 20 | 0.245650 | [0.101032, 0.393997] | 12/15 | pass |
| 20261113 | 1 | -0.047832 | [-0.138876, 0.038219] | 6/15 | fail |
| 20261113 | 3 | -0.042419 | [-0.110053, 0.027247] | 6/15 | fail |
| 20261113 | 5 | -0.022002 | [-0.076408, 0.035151] | 6/15 | fail |
| 20261113 | 10 | 0.013169 | [-0.087817, 0.115031] | 7/15 | fail |
| 20261113 | 20 | -0.020475 | [-0.164312, 0.136758] | 6/15 | fail |

The [registered exploratory criterion](../../results/ecls_cross_arch_v1/preregistration.json) for the AAYL analysis used a positive correlation threshold. The [implemented analysis](../../scripts/ecls_aayl_m3_v1.py) correlates raw ECLS (lower is favorable) with 9 − median(log₁₀ Kd in nM) (higher is favorable). Agreement under these definitions corresponds to a negative correlation. The manuscript reports the signed estimates descriptively. AAYL used the earlier unfiltered checkpoint on one predicted parent geometry per lineage.

## Near-native controls and pairwise ordering

![Native advantage across control classes and within-lineage pair accuracy](../figures/ecls_control_gradient.png)

**Supplementary Figure S1. Structural native advantage and pair accuracy on measured variants.** Panel A plots each temporal cluster (teal; 15 antigen clusters, frozen hold-out) and each development component (orange; six previously inspected components) as small points, with the equally weighted mean and 95% interval as a diamond. Filled diamonds mark intervals excluding zero; open diamonds mark intervals including zero. The first interval is the stored 10,000-resample cluster bootstrap; the second is a descriptive component bootstrap, and its three scoring seeds are sensitivity checks rather than biological replicates. Panel B gives pair accuracy for six saved scores on non-overlapping replicate-range pairs (3,934 for AAYL49; 3,369 for AAYL51), with the 0.5 chance line dashed; sequence baselines use full training budgets. All values are saved-score analyses; no model inference was rerun. Controls probe fixed-backbone sequence compatibility, not binding specificity.

## S4 Provenance and use of editorial tools

The [primary decision](../../results/publication/h3_ecls_temporal_final_v1/final_decision.json), [temporal results](../../release/ecls_v1/prepared/temporal_results_portable.json), [candidate pools](../../release/ecls_v1/prepared/candidate_results.json), [calibration estimates](../../release/ecls_v1/prepared/calibration_analysis.json), [sensitivity analyses](../../release/ecls_v1/prepared/statistical_sensitivity.json) and [extension figure data](../../release/ecls_v1/extension_figure_source_data.json) accompany this local review edition. The archive supports recomputation from saved scores.

The [structural overview script](../../scripts/plot_ecls_structure_evidence.py) renders the scored backbone of the first eligible temporal record by identifier (7RQR, copy A/B). Its quantitative panels use the saved temporal and development scores. The [cluster retrieval script](../../scripts/plot_ecls_review_endpoints.py) draws Figure 4 from the archived uncalibrated ranks, averaging three seeds within each generator and cluster. Figure 1D reports the corresponding pooled estimates and cluster-bootstrap intervals. The [rank diagnostics](../../scripts/plot_ecls_rank_diagnostics.py) provide Figures 2 and 5. The [depth analyses](../../scripts/plot_ecls_depth_figures.py) provide the saved bin medians and intervals used for Figure 6 and the analyses in Supplementary Figure S1. The [review figure script](../../scripts/plot_ecls_review_endpoints.py) draws both affinity panels on common scales and checks their correlations against the variant-level scores. Figure 3 uses the archived model and seed results. Full-precision estimates appear in Tables S1–S4.

OpenAI Codex assisted with drafting, translation, literature comparison, scientific plotting, page proofs and numerical consistency checks. The authors are responsible for reviewing the sources, figures, text and disclosure under the [journal’s author guidelines](https://academic.oup.com/bioinformatics/pages/author-guidelines).
