# Peptide contributions to native H3 recognition and candidate ranking in antibody inverse folding

*Bioinformatics · Structural Bioinformatics · Original Paper · Author-review version, 26 November 2026*

## Abstract

**Motivation.** An antibody inverse-folding model can favor the observed heavy-chain third complementarity-determining region (H3) because it fits the bound antibody backbone. How much does the peptide contribute to that preference, and does its contribution help retrieve the native H3 among generated sequences?

**Results.** We scored each H3 twice on the same antibody coordinates, with and without the bound peptide. Across 15 temporally held-out antigen clusters, the peptide favored native H3 over composition-matched permutations by an average of 0.172 nats per residue (95% confidence interval 0.059 to 0.292). AntiFold also showed a positive mean effect on these clusters. In seven development clusters, using the paired score in place of full-complex likelihood moved the native sequence up in ProteinMPNN pools and down on average in BFN and ESM-IF pools. The pooled change in normalized rank was +0.056 (95% confidence interval −0.192 to 0.272). In a separate retrospective analysis, scores from an earlier checkpoint had near-zero rank correlations with measured affinity in two lineages. Peptide coordinates thus explain part of the preference for native H3. Their value for retrieval depends on which sequences compete for rank.

**Availability and implementation.** [Project repository](https://github.com/liubuing/DisorderFlow). The saved-score archive is pending public verification.

**Contact.** Corresponding author pending confirmation.

**Supplementary information.** [Supplementary methods, data tables and figure](ECLS_BIOINFORMATICS_SUPPLEMENT_EN.md).

**Keywords** antibody inverse folding, CDR-H3, structural bioinformatics, peptide antigens, candidate ranking

## 1 Introduction

A solved antibody–peptide complex supplies both a candidate sequence and the backbone on which that sequence was observed. If an inverse-folding model ranks the native H3 first, it may have recognized features of the antibody loop that it could also see with the peptide removed. A second question arises when the score is used to choose among candidates. Even a measurable peptide contribution would change the native rank only if it altered the order of those particular sequences.

Three benchmarks illustrate how the choice of outcome changes the interpretation. [Høie et al. (2025)](#ref-hoie-2025) evaluated CDR sequence recovery and the ranking of measured variants on distinct datasets. [Li et al. (2025)](#ref-li-y-2025) compared CDR designs generated with and without antigen coordinates in a benchmark of 203 Fab and 61 single-domain antibody structures. Removing the antigen had little effect on AntiFold’s similarity to native sequences. [Janusz et al. (2026)](#ref-janusz-2026) examined how structural context affected inverse-folding scores and whether such scores could enrich experimentally labelled binders. These studies leave a narrower question open for peptide-bound antibodies. If the backbone and tested H3 are held fixed, how much does the peptide shift support for native H3 relative to a sequence of identical composition?

ProteinMPNN, ESM-IF and AntiFold estimate sequence probabilities from coordinates ([Dauparas et al. 2022](#ref-dauparas-2022), [Hsu et al. 2022](#ref-hsu-2022), [Høie et al. 2025](#ref-hoie-2025)). Antibody repertoires and sequence models also capture preferences without complex coordinates ([Kovaltsuk et al. 2018](#ref-kovaltsuk-2018), [Olsen et al. 2022](#ref-olsen-2022)). We therefore score the same H3 on both structural inputs. We first measure the peptide contribution against permutations of native H3 on a temporal holdout. We then test retrieval against three generators on a development panel, using full-complex likelihood as the baseline. A separate retrospective analysis asks whether an earlier model orders variants by measured binding strength within a lineage.

## 2 System and methods

### 2.1 Paired-score algorithm and temporal evaluation

For a candidate H3 sequence *s*, we computed its mean negative natural log-likelihood (NLL) per H3 residue on the complete complex and on the same antibody coordinates after removing the peptide. We define the epitope-conditioned likelihood shift as **ECLS = NLL(complex) − NLL(peptide removed)**. A lower value means that adding the peptide gives the sequence greater relative support. For each structure, the native advantage **A = mean ECLS(shuffles) − ECLS(native)** measures how much more support the native sequence gains than its controls. Positive A favors native H3. Both scores use bound-state antibody geometry, including the light chain where present.

We used heavy-chain annotations and residue identifiers from the structural antibody database to map H3 onto coordinates, retaining insertion codes ([Dunbar et al. 2014](#ref-dunbar-2014), [Dunbar and Deane 2016](#ref-dunbar-deane-2016), [Capel et al. 2026](#ref-capel-2026)). Temporal eligibility followed the documented ProteinMPNN training snapshot of 2 August 2021 ([Dauparas 2022](#ref-dauparas-doc-2022)). Of 286 later records in the metadata, 103 remained after isolating earlier records by identifier, cluster and sequence similarity. We required a mapped H3 with a heavy atom within 4.5 Å of a peptide heavy atom. The 31 eligible instances came from 21 PDB entries and 15 antigen clusters. Twenty-one instances included a light chain. The 46 clusters previously used for adaptation remained development data (Supplementary Tables S1 and S2).

The frozen evaluation used ProteinMPNN v_48_020 in backbone-only conditional-probability mode. We compared each native H3 with 200 unique non-native permutations matched exactly for amino-acid counts. We averaged A within each antigen cluster and gave every cluster equal weight. A percentile confidence interval (CI) used 10,000 bootstrap resamples of the 15 clusters ([Efron 1979](#ref-efron-1979)). The one-time decision required a median A of at least 0.1, at least 70% positive clusters, and a lower 95% confidence limit above zero. Supplementary analyses examine sensitivity to individual clusters and report sign-flip tests and multiplicity adjustment ([Benjamini and Hochberg 1995](#ref-benjamini-1995), [Phipson and Smyth 2010](#ref-phipson-2010)).

We checked the same contrast using AntiFold without task-specific fitting and a ProteinMPNN-style network trained from scratch (M3). For the latter, VH similarity based on overlapping amino-acid triplets or an exact H3 match excluded 36 of 4,506 early training PDB entries. We evaluated three filtered training runs with different random seeds on the same panel at epochs 1, 3, 5, 10 and 20. These runs measure model dependence on the same 15 clusters. The temporal cutoff and homology filter address distinct sources of training exposure. AntiFold’s pretraining history on these structures is unverified.

### 2.2 Native retrieval among generated alternatives

Seven development clusters provided sequences from a Bayesian flow network (BFN), ProteinMPNN and ESM-IF ([Dauparas et al. 2022](#ref-dauparas-2022), [Hsu et al. 2022](#ref-hsu-2022), [Graves et al. 2023](#ref-graves-2023)). Three seeds per generator and cluster gave 63 pools. After deduplication we inserted the native H3 once in each pool. ProteinMPNN scored exactly the same sequences by ECLS and by full-complex NLL. Given N sequences and native rank r, normalized native rank is **1 − (r − 1)/(N − 1)**. It ranges from 0 (last) to 1 (first), with average ranks for ties. We subtracted the baseline rank from the ECLS rank, averaged seeds within generator, then averaged generators equally within cluster. The prespecified criterion required a mean gain of at least 0.05, a positive gain for at least two generators and a lower 95% confidence limit above zero. Each pool contains one known native sequence; its generated alternatives have no measured binding labels.

### 2.3 Within-lineage ranking by measured binding strength

Variant datasets provide a different ranking endpoint ([Notin et al. 2023](#ref-notin-2023), [Zhao et al. 2025](#ref-zhao-2025)). We used public AlphaSeq-derived binding estimates from [Engelhart et al. (2022)](#ref-engelhart-2022) and AlphaFold 3 parent structures supplied through AbBiBench v2 ([Abramson et al. 2024](#ref-abramson-2024), [Zhao et al. 2025](#ref-zhao-2025)). AAYL49 and AAYL51 contributed 281 and 227 H3 variants, respectively, against one shared antigen. Each lineage used its predicted parent geometry and the earlier, unfiltered M3 checkpoint. We calculated Spearman’s ρ within each lineage between raw ECLS and 9 − median(log₁₀ Kd in nM). Lower ECLS and a higher assay endpoint are favorable, so agreement implies negative ρ. Because the registered exploratory threshold used the opposite sign, we report the signed correlations descriptively.

## 3 Results

### 3.1 Peptide coordinates favor native H3 over composition-matched permutations

The comparison can be read directly from one structure. In the first eligible record by identifier (7RQR, copy A/B), adding the peptide lowered the native H3 negative log-likelihood by 0.030 nats per residue. For 200 permutations of the same residues, the mean negative log-likelihood rose by 0.023. The resulting native advantage was 0.053 nats per residue (Fig. 1A,B). Across the held-out panel, 12 of 15 antigen clusters favored native H3. The equally weighted mean was 0.172 (95% CI 0.059 to 0.292) and the median was 0.119, meeting all three prespecified criteria (Fig. 1C). The largest cluster, E19, contributed eight structures and had a mean advantage of only 0.019. Leaving out one cluster at a time gave means from 0.142 to 0.200.

![Antibody–peptide geometry and native H3 recognition and retrieval](../figures/ecls_structure_evidence.png)

**Figure 1. Peptide coordinates, native H3 recognition and retrieval.** (A) Variable domains and bound peptide from the scored 7RQR input. (B) Rotated view of the boxed region showing the H3 (teal) and peptide (orange) backbone atoms. (C) Each point is one temporal antigen cluster. Positive values mean the peptide favored native H3 over composition-matched permutations. The diamond is the equal-cluster mean. (D) On a separate development panel, a positive change means the native sequence moved up under ECLS relative to full-complex NLL. Circles summarize generators and the diamond weights generators equally. Bars in C and D are 95% cluster-bootstrap intervals.

An increase in native preference need not move the sequence closer to first place. Across all 15 clusters, native H3 had a higher percentile among permutations under full-complex NLL than under ECLS (Fig. 2). Median cluster percentiles were 1.000 and 0.8125, respectively. In E181, for example, the native percentile under full-complex NLL was 1.000 even though the peptide favored the shuffles on average (native advantage −0.054).

![Paired native H3 percentiles for 15 temporal antigen clusters](../figures/ecls_native_percentiles.png)

**Figure 2. Native H3 rank among composition-matched shuffles.** Each row pairs full-complex NLL (circle) with ECLS (diamond). Percentiles are computed within each structure and averaged within antigen cluster. Higher values place native H3 closer to the top. The bottom row gives the median of the 15 cluster values for each score.

AntiFold gave a mean A of 0.306928 (95% CI 0.124085 to 0.497105) on the same structures, with 12 positive clusters. The two models agreed on the sign in 11 clusters, with Spearman’s ρ = 0.739 across cluster effects. M3 gave a less stable result (Fig. 3). Two of three filtered seeds passed all criteria at epoch 10 and one passed at epoch 20. One seed failed at every evaluated epoch. Supplementary Table S4 reports all 15 seed–epoch combinations. Both pretrained models show the average effect on the common panel; reproduction with the smaller model depended strongly on the training run.

![Model checks and seed trajectories](../figures/ecls_replication_seeds.png)

**Figure 3. Model dependence on the temporal panel.** Panel A gives cluster means and 95% intervals for ProteinMPNN, AntiFold and three filtered M3 seeds at epoch 10. Panel B follows the three seeds through all five evaluated epochs. Filled points satisfy all three criteria. The intervals describe cluster variation within each run.

Closer alternatives gave a smaller, more uncertain effect on a separate development panel. Against composition-preserving double-residue swaps, mean native advantage was 0.020 nats per residue across six previously inspected components (descriptive 95% interval −0.009 to 0.049, four positive, Supplementary Fig. S1A). The panel and the control sequences both changed, so the difference between the two estimates cannot be attributed solely to control difficulty.

### 3.2 Retrieval gains change direction with the candidate generator

Would subtracting the peptide-removed score help retrieve native H3 from a pool of plausible alternatives? On seven development clusters, mean normalized native rank rose from 0.000 to 0.608 in ProteinMPNN pools. In BFN and ESM-IF pools, full-complex NLL already placed native H3 first, and its mean rank fell to 0.845 and 0.714 under ECLS (Fig. 4A). The pooled gain was +0.056 (95% CI −0.192 to 0.272, Fig. 1D). Only one generator benefited and the interval included zero, so the prespecified cross-generator criterion was not met.

![Paired native ranks and rank changes in all seven development clusters](../figures/ecls_cluster_retrieval.png)

**Figure 4. Native rank under each score and retrieval gains within clusters.** (A) Mean normalized native rank under both scores on identical candidate pools (1 = first). (B) Each cell gives the change from full-complex NLL to ECLS for one generator in one antigen cluster, averaged over three seeds. Positive values indicate improved retrieval. Rows are ordered by cluster identifier. Each cell uses the original scores before exploratory calibration.

The loss in the ESM-IF pools was concentrated in two clusters. Native H3 moved from first to last in E8 and E17 and retained its rank in the other five. In E8, the paired gains for BFN, ESM-IF and ProteinMPNN were −0.96, −1.00 and +0.47, respectively (Fig. 4B). Pool size helps interpret these changes. Eleven of 21 ESM-IF pools contained one unique alternative and ten contained two. In a two-sequence pool, a single reversal spans the full normalized scale. Across seeds, native H3 rose in 18 of 21 ProteinMPNN pools and tied its baseline in three. In both BFN and ESM-IF pools it fell in six and retained its rank in 15 (Fig. 5 and Supplementary Table S3).

![Unique alternatives and direction of native rank change by generator](../figures/ecls_pool_diagnostics.png)

**Figure 5. Candidate-pool diversity and changes in native H3 rank.** Panel A counts pools by the number of unique non-native alternatives. Blank cells indicate zero. Panel B counts pools in which native H3 ranked lower, equally or higher with ECLS than with full-complex NLL. Each generator contributed 21 pools from the same seven development clusters and three seeds per cluster. Counts describe individual pools. The intervals in Figure 1D resample clusters.

Reweighting the peptide-removed term after development exposure gave a pooled gain of 0.353 over random retrieval (95% CI 0.167 to 0.496), but the gain over full-complex NLL was 0.187 (95% CI −0.002 to 0.329). The latter comparison measures what reweighting adds for a user who already computes complex likelihood; on the development data its interval includes zero.

### 3.3 ECLS shows little association with the measured ordering within either lineage

Generated pools identify which H3 was deposited with the structure. To examine affinity ordering, we turned to variants with individual binding measurements. This analysis used an earlier, unfiltered M3 checkpoint and a predicted parent backbone for each lineage. Spearman’s ρ between raw ECLS and the affinity endpoint was +0.0094 for AAYL49 (281 variants) and −0.0016 for AAYL51 (227 variants, Fig. 6). The variant-bootstrap 95% intervals were −0.109 to 0.127 and −0.143 to 0.136, respectively. Both lineages targeted the same antigen. Under these conditions, the score showed little monotonic association with binding strength.

![Variant-level measurements and binned medians within each antibody lineage](../figures/ecls_lineage_affinity.png)

**Figure 6. Structural scores and binding measurements within two antibody lineages.** Points represent H3 variants scored on their predicted parent geometry. The line connects the median AlphaSeq-derived endpoint in seven ECLS quantile bins. Shading gives 95% variant-bootstrap intervals (2,000 resamples, seed 20260916). The dashed line marks the lineage median. Titles give Spearman’s ρ and its bootstrap interval. Lower raw ECLS indicates greater structural support. A higher endpoint, 9 − median(log₁₀ Kd in nM), indicates stronger estimated binding.

Restricting the analysis to pairs whose replicate measurement ranges did not overlap gave a second view of the same lineages. ECLS ordered the stronger-binding variant first in 0.481 of eligible pairs for AAYL49 and 0.382 for AAYL51 (chance reference 0.5, Supplementary Fig. S1B). These fractions describe pairwise ordering with the earlier checkpoint.

## 4 Discussion

On a fixed bound backbone, removing the peptide is a useful control for asking why a model favors a native loop. Whether to subtract that control when ranking candidates is a separate decision. The generator comparison illustrates the distinction within a single cluster. In E8 the subtraction moved the deposited sequence up among ProteinMPNN alternatives and down among both other sets of alternatives (Fig. 4B). All three pools shared the antigen cluster and scoring method. Their competing sequences gave the native H3 different starting ranks and different room to move.

[Li et al. (2025)](#ref-li-y-2025) found little change in AntiFold’s sequence-design similarity after antigen removal. Here AntiFold showed a positive average likelihood contrast. The two studies measure different features of a probability distribution: probabilities for two fixed sequences can change detectably while commonly selected residues, and therefore recovery, remain similar. Different antibody panels and sampling procedures preclude a direct comparison of effect sizes. In our fixed-coordinate control, permuting peptide residue identities changed the native-H3 score by only about 10⁻⁸ to 2 × 10⁻⁷ in the tested backbone-only implementations. The experiment therefore supports sensitivity to neighboring geometry and leaves antigen sequence specificity untested.

[Janusz et al. (2026)](#ref-janusz-2026) measured enrichment using experimentally labelled candidates and found that model choice and the available structure affected performance. Their retrieval endpoint counted measured binders. In our generated pools, retrieval means recovering the single deposited sequence. A generated alternative that outranks native might itself bind. The AAYL data supply the missing binding measurements for two parent lineages, but with a different checkpoint and predicted parent backbones. Structure prediction can supply coordinates where individual variant structures are unavailable ([Jumper et al. 2021](#ref-jumper-2021), [Abanades et al. 2023](#ref-abanades-2023), [Abramson et al. 2024](#ref-abramson-2024)), while shared parent geometry leaves mutation-specific rearrangements unresolved. The near-zero within-lineage associations and the previously reported binder enrichment are therefore compatible.

A candidate’s affinity becomes observable when the candidate is assayed, as in the antibody studies of [Li et al. (2023)](#ref-li-l-2023) and [Hie et al. (2024)](#ref-hie-2024). A prospective comparison of selection policies would require outcomes for the sequences each policy chose under a common assay budget. The present evidence supports reporting the paired score alongside full-complex likelihood when interpreting native H3 recognition. On the evaluated candidate pools, subtracting the backbone term improved retrieval only for ProteinMPNN alternatives. The two measured lineages gave no evidence of affinity ordering by the earlier M3 checkpoint.

## Implementation and data availability

The [project repository](https://github.com/liubuing/DisorderFlow) identifies the codebase. The [supplementary methods and tables](ECLS_BIOINFORMATICS_SUPPLEMENT_EN.md) give the split criteria, saved-score analysis, full cluster and seed results, and per-generator estimates. The local review archive includes the underlying scores and verification code. A public archival deposit with verified checksums is pending.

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
