# Peptide-context likelihood for native antibody H3 recognition and candidate ranking

*Structural Bioinformatics · Original Article · Author-review version, 21 November 2026*

## Abstract

**Motivation.** Recovering the antibody heavy-chain third complementarity-determining region (CDR-H3) observed in a complex is a common test of inverse folding. Does the peptide’s contribution to that preference help rank candidates?

**Results.** We held the antibody backbone fixed and measured the change in H3 negative log-likelihood upon adding the peptide, termed the epitope-conditioned likelihood shift (ECLS). In a one-time temporal evaluation of ProteinMPNN on 31 structures from 15 antigen clusters, native H3 gained more support than composition-matched shuffles in 12 clusters. The mean advantage was 0.172 nats per residue (95% cluster-bootstrap interval 0.059 to 0.292). AntiFold reproduced the average effect on the same structures. In seven development clusters, using ECLS to retrieve native H3 from generated candidates improved its normalized rank over full-complex likelihood by 0.056 on average (95% interval −0.192 to 0.272). Only one of three generators showed a gain. In 508 measured variants, an earlier model trained from scratch gave within-lineage correlations of 0.009 and −0.002 with assay-derived affinity. Peptide coordinates thus contributed to native recognition; ranking gains depended on the candidate generator and the endpoint.

**Keywords** antibody inverse folding, CDR-H3, structural bioinformatics, peptide antigens, candidate ranking

## 1 Introduction

Which sequence should be tested next? A deposited antibody–peptide complex gives one H3 sequence known to adopt the observed geometry. When a model assigns that sequence a high probability, the antibody backbone itself may account for much of the preference. Two further observations would make the result informative for selecting a candidate. Accounting for the backbone should improve the rank of native H3 among plausible alternatives, and a score intended to rank binding strength should agree with measurements within a candidate series.

Existing benchmarks provide a direct comparison. [Li et al. (2025)](#ref-li-y-2025) evaluated four inverse-folding models using, among other tests, 203 Fab and 61 single-domain antibody structures. They measured residue recovery with and without the antigen and assessed mutation effects separately. Removing the antigen changed AntiFold’s sequence-design similarity very little in that study. [Janusz et al. (2026)](#ref-janusz-2026) compared inverse-folding perplexities under different structural conditions and evaluated enrichment of experimentally labelled binders, including in HER2 antibody data. Together these studies motivate a narrower question. Given the same antibody coordinates and the same H3 sequence, how much does seeing the peptide change that sequence’s score relative to an alternative of identical composition?

ProteinMPNN ([Dauparas et al. 2022](#ref-dauparas-2022)), ESM-IF ([Hsu et al. 2022](#ref-hsu-2022)) and AntiFold ([Høie et al. 2025](#ref-hoie-2025)) assign sequence probabilities conditional on structure. Conversely, sequence repositories and antibody language models capture preferences even without complex coordinates ([Kovaltsuk et al. 2018](#ref-kovaltsuk-2018), [Olsen et al. 2022](#ref-olsen-2022)). We use the difference between two structural scores to isolate the contribution of the peptide input. First we compare the observed H3 with permutations of its own residues on structures held out by date. We then change the competitors to generated H3 sequences and ask whether using the difference improves retrieval over the full-complex score available to the same user. Finally, we change the label from native identity to measured binding strength. These comparisons distinguish the sources of a preference from the decisions that the preference can support.

## 2 Methods

### 2.1 Paired scoring and temporal evaluation

For a candidate H3 sequence *s*, we computed its mean negative natural log-likelihood (NLL) per H3 residue on the complete complex and on the same antibody coordinates after removing the peptide. We define the epitope-conditioned likelihood shift as **ECLS = NLL(complex) − NLL(peptide removed)**. A lower value means that adding the peptide gives the sequence greater relative support. For each structure, the native advantage **A = mean ECLS(shuffles) − ECLS(native)** measures how much more support the native sequence gains than its controls. Positive A favors native H3. Both scores use bound-state antibody geometry, including the light chain where present.

We used heavy-chain annotations and residue identifiers from the structural antibody database to map H3 onto coordinates, retaining insertion codes ([Dunbar et al. 2014](#ref-dunbar-2014), [Dunbar and Deane 2016](#ref-dunbar-deane-2016), [Capel et al. 2026](#ref-capel-2026)). Temporal eligibility followed the documented ProteinMPNN training snapshot of 2 August 2021 ([Dauparas 2022](#ref-dauparas-doc-2022)). Of 286 later records in the metadata, 103 remained after isolating earlier records by identifier, cluster and sequence similarity. We required a mapped H3 with a heavy atom within 4.5 Å of a peptide heavy atom. The 31 eligible instances came from 21 PDB entries and 15 antigen clusters. Twenty-one instances included a light chain. The 46 clusters previously used for adaptation remained development data (Supplementary Tables S1 and S2).

The frozen evaluation used ProteinMPNN v_48_020 in backbone-only conditional-probability mode. We compared each native H3 with 200 unique non-native permutations matched exactly for amino-acid counts. We averaged A within each antigen cluster and gave every cluster equal weight. A percentile confidence interval (CI) used 10,000 bootstrap resamples of the 15 clusters ([Efron 1979](#ref-efron-1979)). The one-time decision required a median A of at least 0.1, at least 70% positive clusters, and a lower 95% confidence limit above zero. Supplementary analyses examine sensitivity to individual clusters and report sign-flip tests and multiplicity adjustment ([Benjamini and Hochberg 1995](#ref-benjamini-1995), [Phipson and Smyth 2010](#ref-phipson-2010)).

We checked the same contrast using AntiFold without task-specific fitting and a ProteinMPNN-style network trained from scratch (M3). For the latter, VH similarity based on overlapping amino-acid triplets or an exact H3 match excluded 36 of 4,506 early training PDB entries. We evaluated three seeds on the same panel at epochs 1, 3, 5, 10 and 20. These runs measure model dependence on the same 15 clusters. The temporal cutoff and homology filter control training exposure for ProteinMPNN and M3; AntiFold’s pretraining history is unverified.

### 2.2 Native retrieval among generated alternatives

Seven development clusters provided sequences from a Bayesian flow network (BFN), ProteinMPNN and ESM-IF ([Dauparas et al. 2022](#ref-dauparas-2022), [Hsu et al. 2022](#ref-hsu-2022), [Graves et al. 2023](#ref-graves-2023)). Three seeds per generator and cluster gave 63 pools. After deduplication we inserted the native H3 once in each pool. ProteinMPNN scored exactly the same sequences by ECLS and by full-complex NLL. Given N sequences and native rank r, normalized native rank is **1 − (r − 1)/(N − 1)**. It ranges from 0 (last) to 1 (first), with average ranks for ties. We subtracted the baseline rank from the ECLS rank, averaged seeds within generator, then averaged generators equally within cluster. The prespecified criterion required a mean gain of at least 0.05, a positive gain for at least two generators and a lower 95% confidence limit above zero. Each pool contains one known native sequence; its generated alternatives have no measured binding labels.

### 2.3 Within-lineage ranking by measured binding strength

Variant datasets provide a different ranking endpoint ([Notin et al. 2023](#ref-notin-2023), [Zhao et al. 2025](#ref-zhao-2025)). We used public AlphaSeq-derived binding estimates from [Engelhart et al. (2022)](#ref-engelhart-2022) and AlphaFold 3 parent structures supplied through AbBiBench v2 ([Abramson et al. 2024](#ref-abramson-2024), [Zhao et al. 2025](#ref-zhao-2025)). AAYL49 and AAYL51 contributed 281 and 227 H3 variants, respectively, against one shared antigen. Each lineage used its predicted parent geometry and the earlier, unfiltered M3 checkpoint. We calculated Spearman’s ρ within each lineage between raw ECLS and 9 − median(log₁₀ Kd in nM). Lower ECLS and a higher assay endpoint are favorable, so agreement implies negative ρ. Because the registered exploratory threshold used the opposite sign, we report the signed correlations descriptively.

## 3 Results

### 3.1 Peptide coordinates favor native H3 over composition-matched permutations

On the temporal panel, 12 of 15 clusters had positive A. Mean native advantage was 0.172281 nats per residue (95% CI 0.059156 to 0.291920) and the median was 0.118699, satisfying all three criteria (Fig. 1). The largest cluster contributed eight structures but had a small mean advantage (0.019270). When clusters were omitted one at a time, the remaining means spanned 0.141769 to 0.199818. Equal cluster weighting keeps repeated structures of a single antigen from dominating the result.

![Paired peptide inputs and cluster effects](../figures/ecls_study_design.png)

**Figure 1. Peptide contribution on a fixed antibody backbone.** Panel A shows the complete and peptide-removed inputs for 7RQR, the first eligible record by identifier. Panel B shows the 15 cluster means. The diamond and horizontal line mark their equally weighted mean and 95% cluster-bootstrap interval. Positive values favor native H3 over composition-matched permutations.

Native H3 had a higher percentile under full-complex NLL than under ECLS in every cluster (Fig. 2). The medians of the 15 cluster percentiles were 1.000 and 0.8125, respectively. In cluster E181, native H3 had a full-complex percentile of 1.000, yet A was −0.054341. The primary result is an average contribution of peptide coordinates; in individual clusters, subtracting the backbone term can lower native retrieval.

![Paired native H3 percentiles for 15 temporal antigen clusters](../figures/ecls_native_percentiles.png)

**Figure 2. Native H3 rank among composition-matched shuffles.** Each row pairs full-complex NLL (circle) with ECLS (diamond). Percentiles are computed within each structure and averaged within antigen cluster. Higher values place native H3 closer to the top. The bottom row gives the median of the 15 cluster values for each score.

AntiFold gave a mean A of 0.306928 (95% CI 0.124085 to 0.497105) on the same structures, with 12 positive clusters. The two models agreed on the sign in 11 clusters, with Spearman’s ρ = 0.739 across cluster effects. M3 gave a less stable result (Fig. 3). Two of three filtered seeds passed all criteria at epoch 10 and one passed at epoch 20. One seed failed at every evaluated epoch. Supplementary Table S4 reports all 15 seed–epoch combinations. Both pretrained models show the average effect on the common panel; reproduction with the smaller model depended strongly on the training run.

![Model checks and seed trajectories](../figures/ecls_replication_seeds.png)

**Figure 3. Model dependence on the temporal panel.** Panel A gives cluster means and 95% intervals for ProteinMPNN, AntiFold and three filtered M3 seeds at epoch 10. Panel B follows the three seeds through all five evaluated epochs. Filled points satisfy all three criteria. The intervals describe cluster variation within each run.

### 3.2 Retrieval gains change direction with the candidate generator

The mean gain in normalized native rank across the seven development clusters was 0.055952 (95% CI −0.191667 to 0.271825). The estimate reached the prespecified minimum of 0.05, but only one generator improved and the interval included zero. The cross-generator test thus failed two of its three criteria (Fig. 4).

![Native rank and paired gain on common axes for all three generators](../figures/ecls_generator_rank_comparison.png)

**Figure 4. Native H3 retrieval across three candidate generators.** Panel A connects mean normalized native ranks on the same pools (1 = first). Panel B shows paired gains over full-complex NLL and 95% bootstrap intervals across seven antigen clusters. Rows below the horizontal divider give equal weight to the generators. Triangles denote exploratory calibration after development exposure. Both pooled intervals include zero.

The baseline ranks explain the different directions. Full-complex NLL ranked the native H3 first in the BFN and ESM-IF pools (both mean ranks 1.000), leaving no room for improvement. ECLS lowered the mean ranks to 0.845 and 0.714. In the ProteinMPNN pools the baseline placed native last (0.000), and ECLS raised its mean rank to 0.608. Figure 5 shows how often native H3 moved in each direction. It rose in 18 of 21 ProteinMPNN pools and stayed in place in three. In both BFN and ESM-IF pools, it fell in six and stayed in place in 15. Eleven ESM-IF pools contained only one unique alternative and ten contained two, so one reversal could account for a large normalized rank change (Supplementary Table S3).

![Unique alternatives and direction of native rank change by generator](../figures/ecls_pool_diagnostics.png)

**Figure 5. Candidate-pool diversity and changes in native H3 rank.** Panel A counts pools by the number of unique non-native alternatives. Blank cells indicate zero. Panel B counts pools in which native H3 ranked lower, equally or higher with ECLS than with full-complex NLL. Each generator contributed 21 pools from the same seven development clusters and three seeds per cluster. Pool counts are descriptive; the intervals in Figure 4 resample clusters.

Reweighting the peptide-removed term after development exposure gave a pooled gain of 0.353 over random retrieval (95% CI 0.167 to 0.496), but the gain over full-complex NLL was 0.187 (95% CI −0.002 to 0.329). The latter comparison measures what reweighting adds for a user who already computes complex likelihood; on the development data its interval includes zero.

### 3.3 ECLS shows little association with the measured ordering within either lineage

The early M3 score had a within-lineage Spearman’s ρ of +0.0094 for AAYL49 and −0.0016 for AAYL51 (Fig. 6). These estimates concern within-parent variant ordering, an endpoint the generated pools do not measure. We found little monotonic association in either lineage. All 508 measurements come from two parents against one antigen, scored with the early M3 checkpoint; they provide no cross-target replication and do not test AntiFold or the three filtered seeds.

![Within-lineage affinity and ECLS, binned flatness evidence](../figures/ecls_affinity_flatness_v2.png)

**Figure 6. Measured variation within two antibody lineages.** Faint points are individual H3 variants on their predicted parent backbones. The line and ribbon give the median AlphaSeq-derived endpoint in seven ECLS quantile bins with 95% variant-bootstrap intervals (2,000 resamples, seed 20260916); the dashed line marks each lineage's grand median. Panel titles report Spearman's ρ with intervals from the same resampling; both intervals include zero. Lower raw ECLS indicates more favorable structural scoring; a higher endpoint indicates stronger estimated binding. Endpoint: 9 − median(log10 Kd in nM). These are public assay-derived estimates on AF3-predicted backbones; no new SPR/BLI measurements or designed-binder validation are reported.

### 3.4 The native advantage contracts toward zero for near-native controls

How far the native advantage extends toward native-like sequences was tested with two saved control classes (Fig. 7A). On the frozen temporal panel, composition-matched shuffles gave a mean native advantage of 0.172 nats per residue (95% cluster-bootstrap CI 0.059 to 0.292; 12 of 15 clusters positive). Double-residue swaps that preserve H3 length and composition, scored on six previously inspected development components, gave 0.020 (descriptive component-bootstrap CI −0.009 to 0.049; 4 of 6 components positive); that interval includes zero and the components provide no independent confirmation. Within the two measured lineages, ECLS did not positively order variants: pair accuracy on non-overlapping replicate-range pairs was 0.481 for AAYL49 and 0.382 for AAYL51 against a chance level of 0.5, while the full-complex and apo likelihood baselines sat slightly above chance (Fig. 7B). The detectable native preference therefore contracts toward zero as controls approach the native sequence, and the within-lineage ordering remains unresolved by ECLS. These controls test fixed-backbone sequence compatibility, not binding specificity; the near-native controls carry no binding labels.

![Native advantage across control classes and within-lineage pair accuracy](../figures/ecls_control_gradient.png)

**Figure 7. Native advantage across three control classes.** Panel A plots each temporal cluster (teal; 15 antigen clusters, frozen hold-out) and each development component (orange; six previously inspected components) as small points, with the equally weighted mean and 95% interval as a diamond. Filled diamonds mark intervals excluding zero; open diamonds mark intervals including zero. The first interval is the stored 10,000-resample cluster bootstrap; the second is a descriptive component bootstrap, and its three scoring seeds are sensitivity checks rather than biological replicates. Panel B gives pair accuracy for six saved scores on non-overlapping replicate-range pairs (3,934 for AAYL49; 3,369 for AAYL51), with the 0.5 chance line dashed; sequence baselines use full training budgets. All values are saved-score analyses; no model inference was rerun. Controls probe fixed-backbone sequence compatibility, not binding specificity.

## 4 Discussion

A deposited H3 and a generated alternative can differ in compatibility with the antibody loop even before a model sees the peptide. The paired subtraction measures the additional support attributable to including peptide coordinates. The primary positive result concerns this incremental structural quantity. It coexists with nearly perfect native ranks from the full-complex score in some pools and poorer ranks after subtraction. A score’s response to the peptide does not predict how it will reorder a particular set of alternatives.

[Li et al. (2025)](#ref-li-y-2025) found little change in AntiFold’s sequence-design similarity after antigen removal. Here AntiFold showed a positive average likelihood contrast. The two studies measure different features of a probability distribution: probabilities for two fixed sequences can change detectably while commonly selected residues, and therefore recovery, remain similar. Different antibody panels and sampling procedures preclude a direct comparison of effect sizes. In our fixed-coordinate control, permuting peptide residue identities changed the native-H3 score by only about 10⁻⁸ to 2 × 10⁻⁷ in the tested backbone-only implementations. The experiment therefore supports sensitivity to neighboring geometry and leaves antigen sequence specificity untested.

[Janusz et al. (2026)](#ref-janusz-2026) measured enrichment using experimentally labelled candidates and found that model choice and the available structure affected performance. Their retrieval endpoint counted measured binders. In our generated pools, retrieval means recovering the single deposited sequence. A generated alternative that outranks native might itself bind. The AAYL data supply the missing binding measurements for two parent lineages, but with a different checkpoint and predicted parent backbones. Structure prediction can supply coordinates where individual variant structures are unavailable ([Jumper et al. 2021](#ref-jumper-2021), [Abanades et al. 2023](#ref-abanades-2023), [Abramson et al. 2024](#ref-abramson-2024)), while shared parent geometry leaves mutation-specific rearrangements unresolved. The near-zero within-lineage associations and the previously reported binder enrichment are therefore compatible.

Experimental antibody studies evaluate individual designs using binding measurements ([Li et al. 2023](#ref-li-l-2023), [Hie et al. 2024](#ref-hie-2024)). For the same decision, a comparison of scoring policies would require outcomes for candidates selected under a common assay budget. The available evidence supports using ECLS to quantify how a model’s preference for native H3 changes when it sees a bound peptide. Its incremental value over full-complex likelihood varied by generator, and the retrospective assay supplied no within-lineage ranking signal for the tested checkpoint. These conclusions apply at the level of the 15 temporal clusters, seven development clusters and two measured lineages, respectively.

## Data and code availability

The [project repository](https://github.com/liubuing/DisorderFlow) identifies the codebase. The [supplementary methods and tables](ECLS_BIOADV_SUPPLEMENT_EN.md) give the split criteria, saved-score analysis, full cluster and seed results, and per-generator estimates. The local review archive includes the underlying scores and verification code. A public archival deposit with verified checksums is pending.

## Author information and acknowledgements

Author names and affiliations, correspondence, funding, contributions, competing interests and author approval are pending confirmation for this review version. OpenAI Codex assisted with editing and translation of the existing manuscripts, comparison of published studies, figure placement and consistency checks. The supplement records these uses and the provenance of the existing figures.

## References

<a id="ref-abanades-2023"></a>Abanades,B. et al. (2023) ImmuneBuilder: Deep-Learning models for predicting the structures of immune proteins. *Communications Biology*, **6**, 575. [doi:10.1038/s42003-023-04927-7](https://doi.org/10.1038/s42003-023-04927-7).

<a id="ref-abramson-2024"></a>Abramson,J. et al. (2024) Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature*, **630**, 493–500. [doi:10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w).

<a id="ref-benjamini-1995"></a>Benjamini,Y. and Hochberg,Y. (1995) Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological)*, **57**, 289–300. [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).

<a id="ref-capel-2026"></a>Capel,H.L. et al. (2026) SAbDab2: the structural antibody database in the age of machine learning. *Nucleic Acids Research*, gkag1091. Advance online publication. [doi:10.1093/nar/gkag1091](https://doi.org/10.1093/nar/gkag1091).

<a id="ref-dauparas-doc-2022"></a>Dauparas,J. (2022) ProteinMPNN training documentation. GitHub, training/README.md, revision 8806741 (26 October 2022). [Training README](https://github.com/dauparas/ProteinMPNN/blob/main/training/README.md) (accessed 21 November 2026).

<a id="ref-dauparas-2022"></a>Dauparas,J. et al. (2022) Robust deep learning–based protein sequence design using ProteinMPNN. *Science*, **378**, 49–56. [doi:10.1126/science.add2187](https://doi.org/10.1126/science.add2187).

<a id="ref-dunbar-2014"></a>Dunbar,J. et al. (2014) SAbDab: the structural antibody database. *Nucleic Acids Research*, **42**, D1140–D1146. [doi:10.1093/nar/gkt1043](https://doi.org/10.1093/nar/gkt1043).

<a id="ref-dunbar-deane-2016"></a>Dunbar,J. and Deane,C.M. (2016) ANARCI: antigen receptor numbering and receptor classification. *Bioinformatics*, **32**, 298–300. [doi:10.1093/bioinformatics/btv552](https://doi.org/10.1093/bioinformatics/btv552).

<a id="ref-efron-1979"></a>Efron,B. (1979) Bootstrap methods: another look at the jackknife. *The Annals of Statistics*, **7**, 1–26. [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552).

<a id="ref-engelhart-2022"></a>Engelhart,E. et al. (2022) A dataset comprised of binding interactions for 104,972 antibodies against a SARS-CoV-2 peptide. *Scientific Data*, **9**, 653. [doi:10.1038/s41597-022-01779-4](https://doi.org/10.1038/s41597-022-01779-4).

<a id="ref-graves-2023"></a>Graves,A. et al. (2023) Bayesian Flow Networks. *arXiv* preprint, [arXiv:2308.07037](https://arxiv.org/abs/2308.07037).

<a id="ref-hie-2024"></a>Hie,B.L. et al. (2024) Efficient evolution of human antibodies from general protein language models. *Nature Biotechnology*, **42**, 275–283. [doi:10.1038/s41587-023-01763-2](https://doi.org/10.1038/s41587-023-01763-2).

<a id="ref-hoie-2025"></a>Høie,M.H. et al. (2025) AntiFold: improved structure-based antibody design using inverse folding. *Bioinformatics Advances*, **5**, vbae202. [doi:10.1093/bioadv/vbae202](https://doi.org/10.1093/bioadv/vbae202).

<a id="ref-hsu-2022"></a>Hsu,C. et al. (2022) Learning inverse folding from millions of predicted structures. In: *Proceedings of the 39th International Conference on Machine Learning*. Proceedings of Machine Learning Research, **162**, 8946–8970. [PMLR proceedings](https://proceedings.mlr.press/v162/hsu22a.html).

<a id="ref-janusz-2026"></a>Janusz,B. et al. (2026) Benchmarking antigen-aware inverse folding methods for antibody design. *Bioinformatics Advances*, **6**, vbag081. [doi:10.1093/bioadv/vbag081](https://doi.org/10.1093/bioadv/vbag081).

<a id="ref-jumper-2021"></a>Jumper,J. et al. (2021) Highly accurate protein structure prediction with AlphaFold. *Nature*, **596**, 583–589. [doi:10.1038/s41586-021-03819-2](https://doi.org/10.1038/s41586-021-03819-2).

<a id="ref-kovaltsuk-2018"></a>Kovaltsuk,A. et al. (2018) Observed Antibody Space: a resource for data mining next-generation sequencing of antibody repertoires. *The Journal of Immunology*, **201**, 2502–2509. [doi:10.4049/jimmunol.1800708](https://doi.org/10.4049/jimmunol.1800708).

<a id="ref-li-l-2023"></a>Li,L. et al. (2023) Machine learning optimization of candidate antibody yields highly diverse sub-nanomolar affinity antibody libraries. *Nature Communications*, **14**, 3454. [doi:10.1038/s41467-023-39022-2](https://doi.org/10.1038/s41467-023-39022-2).

<a id="ref-li-y-2025"></a>Li,Y. et al. (2025) Benchmarking inverse folding models for antibody CDR sequence design. *PLOS ONE*, **20**, e0324566. [doi:10.1371/journal.pone.0324566](https://doi.org/10.1371/journal.pone.0324566).

<a id="ref-notin-2023"></a>Notin,P. et al. (2023) ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design. In: *Advances in Neural Information Processing Systems*, **36**, 64331–64379. [doi:10.52202/075280-2810](https://doi.org/10.52202/075280-2810).

<a id="ref-olsen-2022"></a>Olsen,T.H. et al. (2022) AbLang: an antibody language model for completing antibody sequences. *Bioinformatics Advances*, **2**, vbac046. [doi:10.1093/bioadv/vbac046](https://doi.org/10.1093/bioadv/vbac046).

<a id="ref-phipson-2010"></a>Phipson,B. and Smyth,G.K. (2010) Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology*, **9**, Article 39. [doi:10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585).

<a id="ref-zhao-2025"></a>Zhao,X. et al. (2025) AbBiBench: A Benchmark for Antibody Binding Affinity Maturation and Design. *arXiv* preprint, [arXiv:2506.04235v2](https://arxiv.org/abs/2506.04235v2).
