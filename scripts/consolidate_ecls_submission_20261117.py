"""Adopt one ECLS submission narrative; preserve frozen evidence and prior drafts.

Editorial build only. This script does not run models, order samples, publish,
or infer author declarations. Existing outputs are backed up once before edits.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-11-17"
TITLE = "Peptide-context scoring of antibody loops: native recognition is not candidate ranking"
BACKUP = ROOT / "release/zenodo_v1/archive/editorial-consolidation-20261117"


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def write(relative, text):
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip()+"\n", encoding="utf-8")


def write_json(relative, data):
    write(relative, json.dumps(data, ensure_ascii=False, indent=2))


def section(text, heading, next_heading):
    return text.split(heading, 1)[1].split(next_heading, 1)[0].strip()


def main():
    frozen = ["results/publication/h3_ecls_temporal_final_v1/results.json",
              "results/publication/h3_ecls_temporal_final_v1/final_decision.json",
              "publication/ECLS_SCOPE_FREEZE.yml"]
    hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in frozen}
    backup_paths = ["publication/MANUSCRIPT_DRAFT.md", "publication/ECLS_SUPPLEMENT.md",
                    "publication/ECLS_MANUSCRIPT.pdf", "publication/ECLS_SUPPLEMENT.pdf",
                    "release/ecls_v1/publication_line.json", "release/ecls_v1/submission_metadata.json",
                    "PUBLICATION_PROTOCOL.md", "dist/disorderflow-ecls-v1-reviewer-package.zip"]
    for rel in backup_paths:
        src, dst = ROOT/rel, BACKUP/rel
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    metadata = read("release/ecls_v1/submission_metadata.json")
    metadata["authors"] = [a for a in metadata["authors"] if a["name_en"] != "Yue Hu"]
    for order, author in enumerate(metadata["authors"], 1):
        author["order"] = order
        author["corresponding"] = False
    metadata.update(updated_date=DATE, corresponding_author_status="pending_user_designation",
                    author_order_source="User instruction 2026-11-17 removed the previous last/corresponding author. Remaining order: Haoyang Chen, Jing Hu, Tanyu Dai, Yuchao Sun. Replacement corresponding author, email and affiliation explicitly pending.",
                    authors_withheld_note="Author identities remain withheld from rendered artifacts pending spelling, affiliation and declaration confirmation. The previous corresponding author was removed at user instruction on 2026-11-17; no replacement is inferred.")
    metadata["pending"] = [p for p in metadata["pending"] if "Corresponding author" not in p]
    metadata["pending"].insert(1, "Replacement corresponding author, email and affiliation (user: pending 2026-11-17)")
    write_json("release/ecls_v1/submission_metadata.json", metadata)
    for rel in ("publication/pae_analog_manuscript_plos_v1.md", "publication/pae_analog_cover_letter_ploscb_v1.md"):
        path = ROOT/rel
        if path.exists():
            content = path.read_text(encoding="utf-8")
            content = content.replace("Corresponding author: Yue Hu, email pending.", "Corresponding author, email and affiliation pending.")
            content = content.replace("Corresponding author: Yue Hu (胡岳), [email 待补充].", "Corresponding author: [待定；姓名、邮箱和单位均待确认].")
            write(rel, content)
    write("release/ecls_v1/EDITORIAL_HANDOFF_20261018.md", """# 历史作者安排已作废

2026-10-18 的通讯作者安排已由用户 2026-11-17 的明确指示替代。
此前末位作者已从当前署名及通讯作者字段移除。现行顺序为陈昊阳、胡静、戴谭宇、孙宇超。
新通讯作者、邮箱及单位均待定；不得沿用此前作者安排。
以 submission_metadata.json 为当前唯一署名记录。作者声明和全体作者授权仍待补齐。
""")

    old = (ROOT/"publication/MANUSCRIPT_DRAFT_V2.md").read_text(encoding="utf-8")
    refs = old.split("## References", 1)[1].strip()
    main_text = """# {title}

[Author information, affiliations and corresponding author pending confirmation]

Author-review version, 17 November 2026. Unified submission draft; not submitted.

## Abstract

### Motivation

Recognizing a deposited antibody sequence and choosing a new candidate are different evaluation tasks. We test which conclusions are supported by a paired peptide-context contrast in inverse-folding likelihood.

### Results

Epitope-conditioned likelihood shift (ECLS) subtracts CDR-H3 negative log-likelihood on a peptide-stripped, complex-derived Fab backbone from that on the complete complex. A frozen temporal final of 31 structures in 15 antigen clusters favored native H3 over composition-matched shuffles: mean advantage 0.172281, 95% cluster-bootstrap interval [0.059156, 0.291920], with 12/15 positive clusters. AntiFold reproduced the contrast on the same panel (0.306928, interval [0.124085, 0.497105]); this is a second-model check, not additional independent structures. A homology-filtered model trained from scratch passed the replication gate in 2/3 seeds at epoch 10 and 1/3 at epoch 20. General candidate-ranking improvement over complex likelihood was not established in seven development clusters. In a separate 508-variant retrospective, M3 ECLS had near-zero correlation with AlphaSeq-derived affinity estimates in both parent lineages. The reproducible structural contrast therefore has a narrower evidential scope than binding-oriented candidate selection.

### Availability and implementation

Source: https://github.com/liubuing/DisorderFlow. The local review archive contains saved scores, provenance, figures and numerical verification code. Planned Zenodo DOI: 10.5281/zenodo.23037055; public release and remote checksum verification remain pending. No new binding measurements are reported.

## 1. Introduction

Which antibody sequence should be tested next? A benchmark that recovers the sequence in a deposited complex addresses only part of that question. The native sequence is evaluated on its observed backbone, while alternatives inherit the same geometry. Native recovery can reflect structural compatibility without supplying a useful order among plausible designs.

Structural antibody databases [1,2] and inverse-folding models such as ProteinMPNN [3], ESM-IF [4] and AntiFold [5] make this distinction testable. Antibody structure predictors [6,7], sequence language models [8,9] and generative models [10-13] provide other forms of structural or sequence prior. Their availability does not make native recovery equivalent to a measured binding endpoint. For an antibody-peptide complex, a paired calculation can isolate the contribution of peptide coordinates while leaving the Fab geometry unchanged.

We define ECLS as this complex-minus-peptide-stripped likelihood contrast. We first ask whether it favors native H3 over composition-matched shuffles. We then ask whether the effect survives a second architecture and controlled from-scratch training, and whether it helps candidate ranking or tracks an assay-derived affinity endpoint. The frozen primary result, subsequent same-panel checks and separate retrospective tests retain distinct evidence roles throughout the paper.

## 2. Study design

### 2.1 Paired coordinate scoring

For a fixed H3 sequence s, ECLS(s) = NLL_complex(s) - NLL_peptide-stripped(s), in nats per H3 residue. Positive native advantage is mean ECLS(shuffled H3) - ECLS(native H3). The reference removes the peptide from the deposited complex while preserving Fab coordinates; it is not an experimentally measured unbound structure. Composition-matched shuffles control amino-acid counts and are not measured non-binders.

The frozen ProteinMPNN evaluation used official H3 mappings and required an H3-peptide heavy-atom contact within 4.5 angstrom. Each temporal record had 200 unique non-native shuffles. The exposed adaptation panel contained 46 antigen clusters; two short-H3 adaptation records had only 119 available non-native permutations. Full mapping, controls and isolation criteria are in Supplementary Sections S1-S3.

### 2.2 Evidence roles and inference units

The one-time temporal final contains 31 structures in 15 antigen clusters after the documented 2 August 2021 ProteinMPNN training snapshot [14]. Exact, cluster and homology exclusions were frozen before scoring. Date filtering does not establish complete training independence. Effects are averaged within antigen cluster and clusters receive equal weight. Original confidence intervals used 10,000 cluster-bootstrap resamples [15], with fixed seeds 2281 for adaptation and 2309 for the temporal final.

The final gates required median advantage at least 0.1, at least 70% positive clusters and a mean interval above zero. The first evaluation is terminal; this revision neither reruns it nor changes its thresholds. AntiFold and M3 are subsequent evaluations of the same panel. Repeated seeds and models do not increase its number of biological inference units. Candidate pools are a separate seven-cluster development test; the affinity retrospective contains two lineages against one antigen.

## 3. Results

### 3.1 Peptide context favors native H3 on the frozen panel

The temporal final gave mean advantage 0.172281, median 0.118699 and 95% interval [0.059156, 0.291920]. All three gates passed, and 12 of the 15 clusters were positive. Figure 1 shows every cluster, including the three negative effects. The complete numerical table is in Supplementary Table S2. The exposed adaptation mean was 0.217481, interval [0.146050, 0.289555]; it remains development evidence.

With Fab geometry held fixed, peptide coordinates preferentially supported the deposited H3 over matched shuffles on average. This result does not determine an unbound-state energetic change or an experimental affinity difference. Post hoc sign-flip and leave-one-cluster-out summaries supported the temporal contrast; they were computed from saved scores and form no part of the original gate (Supplementary Section S6).

![Figure 1. Paired context and all temporal clusters](figures/ecls_study_design.png)

Figure 1. The coordinate contrast and its frozen effect distribution. A: identical Fab coordinates with and without the peptide, illustrated by the first temporal record by identifier rather than by effect size. B: all 15 antigen-cluster mean advantages, including three negative effects. The diamond and interval show the equally weighted mean and stored 95% cluster-bootstrap interval. No experimentally measured unbound structure or binding outcome enters this comparison.

### 3.2 A second architecture reproduces the contrast and from-scratch training is seed-sensitive

AntiFold [5] reproduced the native-versus-shuffle contrast on the same 31 structures: mean 0.306928, median 0.308123, interval [0.124085, 0.497105], with 12/15 positive clusters. Its per-cluster Spearman correlation with ProteinMPNN was 0.739286. This is replication in a second tested architecture; AntiFold's training exposure is not controlled here, and its larger mean does not establish better binding or ranking.

The from-scratch M3 model used pre-2021 SAbDab structures only. A VH 3-mer similarity proxy and exact-H3 exclusion removed 36 of the original 4,506 training PDB entries. For the resulting 4,470-PDB training arm, three seeds gave epoch-10 means 0.188379, 0.200147 and 0.013169: 2/3 passed the replication gate. At epoch 20 the means were 0.125565, 0.245650 and -0.020475: only 1/3 passed. All 15 seed-by-epoch cells are available (Figure 2; Supplementary Table S4).

One seed was null at every measured epoch. More training therefore did not produce a consistent improvement across seeds. Earlier unfiltered single-seed training is retained as development history and is not mixed into this filtered three-seed summary. These findings support a bounded second-architecture result and partial from-scratch reproduction; they do not establish exposure-free generalization.

![Figure 2. Model replication and complete seed trajectories](figures/ecls_replication_seeds.png)

Figure 2. Replication and training stability answer different questions. A: stored cluster means and 95% intervals for ProteinMPNN, AntiFold and the three homology-filtered M3 seeds at epoch 10. B: all three M3 trajectories at epochs 1, 3, 5, 10 and 20, including the completed third-seed epoch-20 result. Filled circles pass the full replication gate; open circles fail. Intervals describe cluster uncertainty within a run, not uncertainty over training seeds. All runs reuse the same 15 antigen clusters.

### 3.3 Candidate-ranking superiority remains unestablished

The development test compared ECLS with complex NLL on pools from BFN, ProteinMPNN and ESM-IF, using seven antigen clusters and three seeds per generator. Mean normalized-native-rank gain was 0.055952, interval [-0.191667, 0.271825]; the cross-generator gate failed. This endpoint tests native retrieval among generated alternatives, not whether a selected design binds.

Generator-specific behavior explains the pooled result (Figure 3). Complex NLL placed native first in the BFN and ESM-IF pools, leaving no headroom for ECLS. ProteinMPNN pools showed the opposite baseline behavior, and ECLS improved native retrieval there. A gain confined to that candidate distribution did not establish a general advantage. Unequal unique pool sizes, especially the small ESM-IF pools, further limit interpretation.

Exploratory generator-aware calibration gave gain 0.186508 over complex NLL, interval [-0.001984, 0.329365]; superiority again remained unestablished. The complete generator table, exposure history and post hoc calibration statistics are reported in Supplementary Sections S4-S6 and Tables S1-S3. Calibration does not replace the failed original comparison.

![Figure 3. Generator-specific development ranks](figures/ecls_frozen_evidence.png)

Figure 3. Candidate-source dependence limits the ranking claim. Upper panels: normalized native ranks on the same seven development clusters, with cluster trajectories and generator means for complex NLL, ECLS and exploratory calibration. Lower panel: pooled gains over complex NLL and their stored intervals, both including zero. Calibration followed development exposure and remains exploratory.

### 3.4 The structural contrast does not track the retrospective affinity endpoint

A separate public AAYL retrospective evaluated 508 H3 variants in two parent lineages using the earlier unfiltered M3 checkpoint on AF3-predicted parent backbones [20]. This is a separate checkpoint-specific endpoint, not an affinity test of all three filtered M3 seeds. Spearman correlations with the AlphaSeq-derived endpoint were +0.0094 in AAYL49 (281 variants) and -0.0016 in AAYL51 (227 variants). Figure 4 displays every saved variant without choosing a favorable subset. These near-zero associations provide no support for affinity ranking in this cohort. They do not imply that every inverse-folding model or task-specific affinity model must fail.

Peptide-identity controls provide a further boundary. At fixed coordinates, composition-matched peptide-sequence shuffling changed native-H3 likelihood by approximately 10^-8 to 2 x 10^-7 in the tested backbone-only implementations. Peptide presence changed likelihood; peptide identity did not provide a measurable additional signal under these inputs (Supplementary Section S9). This is an input/model limitation, not a mechanistic discovery about antigen specificity.

![Figure 4. All variants in the affinity retrospective](figures/ecls_affinity_boundary.png)

Figure 4. A positive structural contrast does not establish affinity ranking. Each point is one of the 508 saved variants, separated by parent lineage. Lower ECLS is favorable by the structural score convention; higher assay-derived endpoint indicates stronger estimated affinity. Correlations are recomputed from the saved scores. AlphaSeq-derived estimates and AF3-predicted backbones are distinct from new SPR/BLI measurements.

## 4. Discussion

The study identifies the scope of a reproducible structural scoring effect. A paired peptide-coordinate contrast favored native H3 over composition-matched controls in a one-time final and in a second model family on the same panel. Controlled from-scratch training supplied weaker evidence: both seed choice and training stage affected reproduction. These observations make the native-recognition result more informative while preventing a claim of universal model independence.

Candidate prioritization requires additional evidence. The score did not establish cross-generator superiority over complex likelihood, and its M3 implementation did not track the separate public affinity endpoint. Treating those findings as central results keeps the benchmark aligned with the decision a user actually faces: choosing a new sequence to measure. Antibody inverse-folding benchmarks [21] and structure-prediction confidence [18-20] address related but different endpoints; favorable values cannot substitute for candidate-level experimental evidence.

Several limitations constrain the conclusions. The primary panel has only 15 antigen clusters and all structural terms retain bound-complex geometry. Temporal and proxy homology filtering cannot exclude every form of training exposure. The M3 model is small and its seed variance is substantial. Candidate pools are limited and differ in diversity. The affinity retrospective covers one antigen, two lineages and assay-derived estimates on predicted backbones. Peptide-identity insensitivity follows the tested backbone-only scoring setup. None of these analyses validates a newly designed binder or quantifies therapeutic specificity.

The practical contribution is an evaluation procedure that preserves the coordinate contrast, the control being removed and the biological inference unit, then tests candidate ranking and experimental endpoints separately. Broader generalization requires independent targets and matched measurements; additional models on the same structures do not supply those new units.

## 5. Additional methods and availability

AntiFold was used without task-specific fitting on the frozen panel, with complex and peptide-stripped inputs, frozen H3 positions and the original shuffle construction. M3 is a ProteinMPNN-style 3-encoder/3-decoder network with hidden size 128, k = 48 and approximately 1.7 million parameters. It was trained with masked-residue NLL on pre-2021 experimental structures, without OAS or AlphaFold DB. The filtered three-seed arm uses seeds 20261111-20261113; fixed-epoch results at 1, 3, 5, 10 and 20 are all reported rather than choosing a favorable evaluation epoch. Training and validation use pre-2021 data. The homology exclusion uses a VH 3-mer cosine proxy, not a full alignment.

Development ranks used average-rank ties and NNR = 1 - (r - 1)/(N - 1). Seeds were averaged within generator, then generators equally within antigen cluster. Post hoc sign-flip, leave-one-cluster-out and multiple-testing summaries [16,17] are identified in the supplement. The AAYL endpoint is 9 - median(log10 Kd in nM), with higher values indicating stronger estimated affinity; correlations are calculated separately by lineage. Variants are not treated as independent antigen-level replication.

Saved-score reanalysis, the source and public-copy digests, portable evidence and figure source data accompany the local review package. Third-party model weights and raw structural databases are excluded. Full end-to-end inference reproduction is outside this minimal archive's scope. The separate PAE project and exploratory DisorderFlow platform studies do not enlarge this paper's primary panel. The former cross-architecture companion draft is integrated into this manuscript and is not an additional submission.

## Author declarations

Corresponding author, complete affiliations, CRediT contributions, funding, competing interests, related-manuscript status, license selection and all-author submission/archive approval remain pending. No affirmative declaration is inferred. No journal submission or remote publication is asserted.

## Use of AI-assisted tools

OpenAI Codex assisted with editorial restructuring, scientific plotting, numerical consistency checks and packaging code. Numerical findings come from saved project artifacts; no model evaluation was repeated for this revision. The authors must review the scientific content, references and declarations and accept responsibility for the final submission. No AI tool is an author.

## References

{refs}
""".replace("{title}", TITLE).replace("{refs}", refs)
    write("publication/MANUSCRIPT_DRAFT.md", main_text)

    original_supp = (BACKUP/"publication/ECLS_SUPPLEMENT.md").read_text(encoding="utf-8")
    original_supp = original_supp.replace("Revision: 9 November 2026 (title revised from the 3 October version).", "Revision: 17 November 2026; unified manuscript with explicitly secondary same-panel extensions.")
    table1 = section(old, "**Table 1.**", "### 3.2")
    table2 = section(old, "**Table 2.**", "![Figure 2")
    original_supp += "\n\n## Table S2. Complete frozen temporal cluster results\n\n"+table1+"\n\n## Table S3. Complete generator-specific development ranks\n\n"+table2
    original_supp += "\n\n## S8. Full saved-score sensitivity and calibration summaries\n\n"
    original_supp += section(old, "### 3.1 Peptide context preferentially supported native H3 on the temporal panel", "**Table 1.**")
    original_supp += "\n\n"+section(old, "### 3.3 Post hoc sensitivity supported the temporal final and forms part of no decision rule", "### 3.4")
    original_supp += "\n\n"+section(old, "### 3.4 Calibration remained a development hypothesis", "## 4.")
    original_supp += """

## S9. Secondary extensions and their evidence boundary

AntiFold, from-scratch M3 and peptide-context controls reuse the same frozen 31 structures and 15 antigen clusters. They do not create a new final or additional antigen-level sample size. Extension decisions and complete scale curves accompany the archive separately from the original frozen result.

The original M3 training set had 4,506 PDB entries and 8,585 chains. The filtered scale-curve arm removes 36 PDBs (35 by VH 3-mer cosine at least 0.75 and one by an exact H3 match), retaining 4,470 PDBs. Filtering is a proxy exposure control and does not establish complete homology independence. The unfiltered single-seed mean 0.205317 belongs to development history; it is not the first seed in the filtered three-seed summary. Gate outcomes use each extension's saved decision, not merely a positive mean or interval.

For peptide-identity controls, coordinates are held fixed while peptide residues are composition-shuffled. The tested backbone-only implementations gave mean native-H3 context shifts of 0.1375, 0.1563 and 0.1791 for M0, M2 and the original M3 ablation, while identity shifts were approximately 1.25e-8, 1.85e-7 and -2.82e-8. This expected input limitation is not evidence that peptide identity is biologically unimportant. The original M3 ablation and AAYL arm use their recorded checkpoints; they are not relabeled as the filtered three-seed experiment.

The separate AAYL retrospective includes 281 AAYL49 and 227 AAYL51 H3-only variants. Its endpoint is an AlphaSeq-derived Kd estimate; parent structures are AF3 predictions. The raw saved ECLS and endpoint values are archived. Spearman correlations +0.0094 and -0.0016 describe these two lineages only. There is no new BLI/SPR result and no cross-target generalization claim.

## Table S4. Complete homology-filtered M3 scale curve

| Seed | Epoch | Mean native advantage | 95% CI | Positive clusters | Gate |
|---|---:|---:|---|---:|---|
"""
    data = read("release/ecls_v1/extension_figure_source_data.json")
    for seed, curve in zip((20261111,20261112,20261113), data["curves"]):
        for epoch in (1,3,5,10,20):
            row = curve[str(epoch)]
            ci = row["ci95"]
            original_supp += f"| {seed} | {epoch} | {row['mean_ecls_advantage']:.6f} | [{ci[0]:.6f}, {ci[1]:.6f}] | {round(row['fraction_positive']*15)}/15 | {'pass' if row['gate_pass'] else 'fail'} |\n"
    original_supp += "\nEach cell uses the same 15 antigen clusters. Confidence intervals quantify cluster variation within a run, not training-seed uncertainty. All 15 cells are reported. Extension provenance and exact source hashes are in extension_figure_source_data.json. The epoch-20 third-seed result is included; no scaling law is inferred.\n"
    write("publication/ECLS_SUPPLEMENT.md", original_supp)

    line = read("release/ecls_v1/publication_line.json")
    line.update(updated_date=DATE, stage="unified_manuscript_author_review_pending_declarations_and_remote_publication",
                editorial_revision="2026-11-17: adopted restructured V2 narrative and integrated same-panel AntiFold, filtered M3 three-seed scale curve and separate AAYL retrospective; frozen primary evidence unchanged. Prior cross-architecture draft is superseded as a separate submission.",
                integrated_extensions={"evidence_class":"secondary_same_panel_or_separate_retrospective",
                                       "former_companion":"publication/ecls_cross_arch_manuscript_draft_v1.md",
                                       "source_data":"release/ecls_v1/extension_figure_source_data.json"},
                manuscript_docx="publication/ECLS_MANUSCRIPT.docx")
    write_json("release/ecls_v1/publication_line.json", line)
    v2note = "> **Superseded editorial source, 17 November 2026.** The restructured content and secondary extensions have been adopted in `MANUSCRIPT_DRAFT.md`, the sole active ECLS submission source. This file is retained for editorial history; it is not a separate submission.\n\n"
    if not old.startswith("> **Superseded editorial source"):
        write("publication/MANUSCRIPT_DRAFT_V2.md", v2note+old)
    companion = ROOT/"publication/ecls_cross_arch_manuscript_draft_v1.md"
    content = companion.read_text(encoding="utf-8")
    if not content.startswith("> **Superseded"):
        write(companion.relative_to(ROOT), "> **Superseded, 17 November 2026.** Integrated into `MANUSCRIPT_DRAFT.md`; not an additional submission. Some historical tables below mix filtered/unfiltered M3 runs and omit the completed third-seed epoch-20 result. Use the active manuscript, its supplement and `decision_m3_seeds.json` for current conclusions.\n\n"+content)
    protocol = (ROOT/"PUBLICATION_PROTOCOL.md").read_text(encoding="utf-8")
    if "## Editorial integration 17 November 2026" not in protocol:
        protocol += "\n\n## Editorial integration 17 November 2026\n\nThe user authorized adoption of the restructured V2 narrative and the integration of the former cross-architecture companion draft. The sole primary source remains publication/MANUSCRIPT_DRAFT.md. Frozen primary inputs, gates, scores, decisions and inference units are unchanged. AntiFold and filtered M3 seed results are secondary tests on the same panel; AAYL is a separate retrospective affinity endpoint. These extensions are included with explicit limitations and do not supersede the original final. The old companion draft is not an additional submission. The previous corresponding author has been removed; the replacement is explicitly pending.\n"
    write("PUBLICATION_PROTOCOL.md", protocol)
    for rel in ("docs/PUBLICATION_MAP.md", "release/ecls_v1/REPRODUCIBILITY.md", "release/ecls_v1/PUBLIC_ARCHIVE_README.md"):
        p = ROOT/rel
        text = p.read_text(encoding="utf-8")
        marker = "## Unified revision 17 November 2026"
        if marker not in text:
            text += "\n\n"+marker+"\n\npublication/MANUSCRIPT_DRAFT.md is the sole active submission source. The expanded V2 and former cross-architecture companion are superseded editorial sources. AntiFold/M3 are same-panel secondary checks; AAYL is a separate public-data retrospective, not new wet-lab validation. All 15 filtered M3 seed-by-epoch cells are included. The prior corresponding author was removed; replacement and declarations remain pending.\n\nThe review archive also includes plot_ecls_extensions.py and extension_figure_source_data.json; redraw with `python plot_ecls_extensions.py --archive-root .` after manifest verification (NumPy, SciPy and Matplotlib required).\n"
        write(rel, text)
    claim_map = (ROOT/"release/ecls_v1/CLAIM_EVIDENCE_MAP.md").read_text(encoding="utf-8")
    if "## Secondary extensions adopted 17 November 2026" not in claim_map:
        claim_map += """

## Secondary extensions adopted 17 November 2026

| Claim | Saved evidence | Status and limit |
|---|---|---|
| AntiFold reproduces the structural contrast | results/ecls_cross_arch_v1/decision_m2.json | Same 31 structures / 15 clusters; 0.306928 [0.124085, 0.497105]; training exposure not controlled |
| From-scratch reproduction is seed-dependent | decision_m3_seeds.json and all scale_curve.json files | Filtered arm only; epoch 10: 2/3 pass; epoch 20: 1/3 pass; 15/15 cells complete; no robust training-scale trend |
| M3 ECLS does not track the AAYL endpoint in this retrospective | decision_aayl_m3.json and aayl_m3/scores.json | 508 variants, two lineages, one antigen; +0.0094 / -0.0016; public assay-derived estimates, no new SPR/BLI |
| Peptide-identity shuffling has negligible effect under the tested inputs | recorded context ablation; ECLS_CROSS_ARCH_STATUS_20261111.md | Backbone-only input limitation; not biological sequence specificity |

These checks do not enlarge the primary inference unit count or modify the original frozen final. No universal architecture, training independence, binding, affinity prediction or designed-binder claim is made. The earlier cross-architecture draft is integrated, not submitted separately.
"""
    write("release/ecls_v1/CLAIM_EVIDENCE_MAP.md", claim_map)
    cover = (ROOT/"publication/Cover_Letter_Bioinformatics.md").read_text(encoding="utf-8")
    cover = cover.replace("Author-review draft, 3 October 2026.", "Unified author-review draft, 17 November 2026.")
    # Idempotent: a second run used to prepend the integration paragraph again.
    if "The unified manuscript adds AntiFold replication" not in cover:
        cover = cover.replace("The manuscript also reports a failed universal candidate-reranking gate", "The unified manuscript adds AntiFold replication on the same 15-cluster panel, a complete homology-filtered three-seed M3 scale curve (2/3 gate passes at epoch 10; 1/3 at epoch 20), and a separate 508-variant public-data retrospective with near-zero M3 affinity correlations. The former cross-architecture companion draft is integrated here and is not an additional submission. The manuscript also reports a failed universal candidate-reranking gate")
    write("publication/Cover_Letter_Bioinformatics.md", cover)
    for p, before in hashes.items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == before, p
    write_json("release/ecls_v1/EDITORIAL_INTEGRATION_20261117.json", {
        "date": DATE, "primary_source": "publication/MANUSCRIPT_DRAFT.md",
        "frozen_sha256_unchanged": hashes, "model_forward_performed": False,
        "corresponding_author_status": "pending", "experimental_contact_status": "pending",
        "remote_publication_confirmed": False, "journal_submission_confirmed": False,
        "prior_local_artifacts_backed_up_to": str(BACKUP.relative_to(ROOT)).replace("\\", "/"),
    })
    print(json.dumps({"primary_manuscript_words_including_references": len(re.findall(r"\S+", main_text)),
                      "authors": len(metadata["authors"]), "frozen_evidence_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
