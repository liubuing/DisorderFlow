# Consistency audit and remediation log (2026-11-11)

Scope: prose, release metadata and ignore rules. **No frozen artifact was
edited.** The audit is read-only and checks documents against
`docs/EVIDENCE_REGISTRY.yml`; the registry is the single source of truth for
numbers that appear in more than one place.

## What changed

| Area | Change | File |
|---|---|---|
| Ignore rules | Added the 4.5 GB iBEC bundle and its ZIP; they were untracked but not ignored | `.gitignore` |
| Registry | Canonical values for ECLS, PAE, FLEX, AAYL, CSN, disorder head, T2.1, multiscaffold and 4HIX; explicit stale values and allowed markers | `docs/EVIDENCE_REGISTRY.yml` |
| Audit tool | `scripts/audit_doc_consistency.py`: scans README, protocol, `docs/`, `release/`, `publication/`; reports unmarked stale values; optional missing-source check | `scripts/audit_doc_consistency.py` |
| CI | New step runs `audit_doc_consistency.py --fail-on-stale` on every push/PR job | `.github/workflows/ci.yml` |
| Provenance | Corrected the claim that `publication_line.json` retains the pre-revision title; the old title lives in `ECLS_SCOPE_FREEZE.yml` | `PUBLICATION_PROTOCOL.md` |
| Release README | Replaced the pre-revision title; added a note that the reviewer ZIP still embeds the old title and must be rebuilt | `release/ecls_v1/PUBLIC_ARCHIVE_README.md` |
| Historical handoff | Marked the 2026-09-29 handoff SUPERSEDED; old title retained as provenance only | `release/ecls_v1/EDITORIAL_HANDOFF_20260929.md` |
| Decision record | Marked 0.124 and 0/26 as pre-fix values inline | `docs/DECISION_20261101_MODEL_LINE_CLOSURE.md` |
| FLEX draft v1 | Marked SUPERSEDED by draft v2 | `publication/flex_boundary_manuscript_draft_v1.md` |
| PII | Removed the old corresponding-author name/email from the local submission-scope record; added a SUPERSEDED banner | `publication/SUBMISSION_SCOPE_DECISION.md` (local, ignored) |
| Minor drift | `app.py` is 73 lines, not 65 | `README.md` |
| Release indexes | Refreshed the two changed source-manifest entries; regenerated `UPLOAD_MANIFEST.json` and the local upload staging; added a disclosure | `release/ecls_v1/source_manifest.json`, `release/zenodo_v1/UPLOAD_MANIFEST.json`, `release/ecls_v1/MANIFEST_UPDATE_20261111.md` |

## Audit result

```text
documents with stale values: 6 | unmarked hits: 0 | marked hits: 23
```

The six documents that still quote voided values do so inside explicit
SUPERSEDED / correction / void banners:

- `docs/FLEX_BINDER_CAMPAIGN_V1.md` (8 marked hits; §8–§9 carry section banners)
- `publication/flex_boundary_manuscript_draft_v1.md` (4; void banner)
- `publication/flex_boundary_manuscript_draft_v2.md` (2; correction-chain paragraph)
- `docs/DECISION_20261101_MODEL_LINE_CLOSURE.md` (7; before/after narrative)
- `release/ecls_v1/EDITORIAL_HANDOFF_20260929.md` (1; superseded banner)
- `release/ecls_v1/PUBLIC_ARCHIVE_README.md` (1; correction note quotes the old title)

Run locally:

```bash
python scripts/audit_doc_consistency.py
python scripts/audit_doc_consistency.py --fail-on-stale --fail-on-missing-source
python scripts/audit_doc_consistency.py --json
```

Verification run on 2026-11-11:

```text
python scripts/audit_doc_consistency.py --fail-on-stale        -> exit 0
python scripts/validate_release_lineage.py --source-only       -> lineage-valid, 218 artifacts
python scripts/validate_publication_alignment.py               -> status valid, errors []
pytest tests/test_release_lineage.py tests/test_repository_boundaries.py tests/test_ecls_submission.py -> 15 passed
```

`validate_publication_alignment.py` still lists the author/declaration/DOI
blockers; those are the U2/U3/U4 items below, not hash errors.

## Unresolved items (require rebuild or a human decision)

| # | Item | Why it cannot be fixed by prose alone | Recommended action |
|---|---|---|---|
| U1 | Reviewer ZIP `dist/disorderflow-ecls-v1-reviewer-package.zip` embeds the pre-revision title | The ZIP is a built artifact; editing the source README does not change it | Rebuild with `scripts/render_ecls_submission.py` → `scripts/prepare_ecls_submission.py`; verify hashes in `release/zenodo_v1/UPLOAD_MANIFEST.json` |
| U2 | `release/zenodo_v1/zenodo_metadata.json` declares `license: MIT` while `submission_metadata.json` has `manuscript_data_license_confirmed: false` | License is an author decision, not an editorial one | Set the metadata license only after all-author confirmation; until then leave the upload stage as `local_preparation_not_published` |
| U3 | Author approvals, CRediT, funding, COI, affiliations and corresponding email are still null | Requires author input | Collect the eight pending items in `release/ecls_v1/submission_metadata.json`; do not flip `all_authors_approve_submission` |
| U4 | Reserved DOI `10.5281/zenodo.23037055` is not a published record | Requires an authenticated Zenodo deposit and a download/hash check | Publish only after U2/U3; then verify the downloaded files against the manifest |
| U5 | iBEC package identity exposure and third-party weights | The package is a competition artifact; the blind-review rules and weight licenses are external constraints | Apply `ANONYMIZATION_PLAN.md`; do not share the 4.5 GB package until the weight licenses are reviewed. It is now gitignored but still on disk |
| U6 | Literal `C:` directory in the repo root (7.4 GB) | It is invisible to Git on Windows (the name contains a private-use colon) and cannot be removed safely without inspection | Inspect `C:/Users/34342/.dsh/profiles` and `C:/development/Git/mnt/d`; quarantine or delete manually. Do not `git add` it |
| U7 | ATLAS-derived results are tracked under `results/esel_e0b_v1/` and `results/flex_a2_atlas_nmr_audit_v2/` | ATLAS is CC BY-NC 4.0 | Add a colocated NOTICE and keep the non-commercial restriction visible in the public README |
| U8 | `diffab/` and `HDOCKlite-v1.1/` have no top-level license file | Third-party terms | Add a `THIRD_PARTY_NOTICES.md`; do not redistribute HDOCKlite binaries |
| U9 | Working-tree changes from a parallel process (`manage.py`, `modules/misfolding_pipeline.py`, `webapp/state.py`, `app_v2.py`, `.dsh-research/frontend-audit/`) | Not part of this audit | Review separately; this log does not touch them |

## What this does not claim

- It does not make the manuscript submission-ready.
- It does not change any scientific number or verdict.
- It does not verify the reviewer ZIP or the Zenodo deposit.
- It does not fix the wet-lab gap or the model-capability gap.

The next batch (B2) is the executable one: a real-checkpoint end-to-end smoke
test, a numerical regression test, and a clean-checkout CI fixture bundle.

## Re-audit (2026-12-05)

Scope: working tree, evidence tracking, registries, governance pointers and
CI wiring, after the 2026-12-01 work was split into topic commits. **No frozen
artifact was edited.** `README.md`, `PUBLICATION_PROTOCOL.md`,
`docs/PUBLICATION_MAP.md`, `release/**` and every file pinned by
`release/ecls_v1/source_manifest*.json` were left untouched: the alignment
validator pins them by SHA-256, so they change only through the documented
release rebuild.

### Handled in this pass

| # | Item | Resolution |
|---|---|---|
| U6 (size) | The `C:` directory was recorded as 7.4 GB | Measurement artefact: `du` resolved the directory name as the system drive. The directory is 8.3 MB / 273 files, all JAX and Hugging Face caches under `C:/development/Git/mnt/d/DisorderFlowRuntime/cache/`. It was inspected and left in place. Its `.gitignore` rule is correct and unchanged: the real name is `C` followed by the private-use colon U+F03A, and the rule matches that name. Testing the rule with an ASCII-colon path wrongly suggests it does not match |
| U9 | Unreviewed working-tree changes | Committed as two topic commits: disease-target sequence-only screening (`e8b7c759`) and amyloid-beta / assay-rank bookkeeping (`091d9c21`) |
| — | Evidence that existed only on the development machine | Before this pass, tracked documents cited 279 `results/` paths, 196 of them absent from Git (165 present on disk only); none of the records below had ever been removed from tracking on purpose. Closed by rule, not wholesale: records that define blind or one-shot procedures, records cited by the registries and the inputs those records pin by digest are now force-tracked (`d9228ae8` and the CR9114 follow-up note). Kept local on purpose: the custodian sample key (the repository is public), per-record tables carrying third-party labels, prediction directories, and `results/flex_j0_v1/cohort.json` (the CI gate marker must stay untracked). Checked on a clean-clone export: `validate_release_lineage.py --source-only` (218 artifacts) and `audit_doc_consistency.py --fail-on-stale` pass from Git content alone |
| — | Registries stopped at 2026-11-11 | Added cross-architecture M2 / M3 / AAYL-M3, the CR9114 one-shot evaluation, the AAYL target-conditioned ranker, the amyloid-beta within-study rank check and screening statistics, the Desai external audit, the antigen-swap adapter, PAE v2 confidence calibration, the D44/trastuzumab assay-rank development runs and the 4HIX source-sample registration, plus three negative entries. Every value was read from the frozen record cited in the entry |
| — | CI did not watch `main` | The workflow triggered on `master`, `release` and `feature/*`; the repository has no `master` branch. `main` added to the push and pull-request triggers, and 3.14 added to the matrix because it is the verified runtime |
| — | Scientific-contract tests never run on CI | 35 modules (138 tests) are collect-ignored on a clean checkout by design, and three further modules (19 tests) are git-ignored local tests. A clean clone therefore collects 585 of the 742 tests collected on the development machine. `python manage.py contracts` now runs the full suite locally |
| — | Stale local documents | Status banners added to `docs/SUBMISSION_STRATEGY.md` and `publication/AUTHOR_DECLARATIONS_DRAFT.md` (both local and git-ignored, so those two edits exist on the development machine only) and to the tracked `docs/ECLS_SUBMISSION_CHECKLIST_20261112.md`; the duplicated passage in `publication/Cover_Letter_Bioinformatics.md` (local, ignored) removed and its cause (a non-idempotent rewrite in `scripts/consolidate_ecls_submission_20261117.py`) fixed |

### New unresolved items (require an author decision or a release rebuild)

| # | Item | Why it cannot be fixed by prose alone | Recommended action |
|---|---|---|---|
| U10 | Manuscript of record has drifted. `docs/PUBLICATION_MAP.md`, `release/ecls_v1/publication_line.json` and `PUBLICATION_PROTOCOL.md` name `publication/MANUSCRIPT_DRAFT.md` (2026-11-18) with the 2026-11-09 title. The newest author-review version is `publication/current_review_20261120/ECLS_BIOINFORMATICS_EN.md` (2026-11-26, different title, OUP package built). The designated manuscript is ignored by `publication/*.md` and exists only on the development machine, while the newer review versions are tracked | Every governance file named above is hash-pinned; the manuscript and title of record are author decisions | The research lead designates the version and title of record, then rebuilds through `scripts/render_ecls_submission.py` → `scripts/prepare_ecls_submission.py` → `scripts/build_zenodo_upload.py` → `scripts/validate_publication_alignment.py`, updating the registry title entry in the same change |
| U11 | `docs/SUBMISSION_STRATEGY.md` (local, ignored, 2026-09-17) records a confirmed non-OA (subscription) preference; the current target, Bioinformatics, publishes open access with applicable charges | The publication route and the article charge budget are the authors' choice | Reconfirm against the OUP author guidelines before any submission |
| U12 | `publication/AUTHOR_DECLARATIONS_DRAFT.md` (local, ignored, 2026-10-05) still lists five authors and treats the removed corresponding author as confirmed | Author identity and order are author decisions | Use `release/ecls_v1/submission_metadata.json` (four authors, corresponding author pending) as the only list of record |
| U13 | `release/ecls_v1/submission_metadata.json` repeats the "replacement corresponding author" pending item three times | The file is hash-pinned | De-duplicate at the next release rebuild |
| U14 | `docs/ECLS_CROSS_ARCH_STATUS_20261111.md` labels the three-seed M3 row "from-scratch, 4,506 PDBs"; `docs/ECLS_SCALE_CURVE_20261111.md` describes the same seed runs as the homology-filtered training run | Requires the research lead to state which training set the seed arm used | Confirm and correct the status row; the registry entry records both descriptions |
| U15 | `experiments/abeta_pairs_panel_v3/ENDPOINTS.csv` and `panel.json` still label the Arndt amyloid-beta 1-16 MST rows as Fab | The 2026-11-19 panel is frozen; the correction (intact chimeric IgG) is recorded in `experiments/abeta_within_study_rank_v1/measurements.json` and the v3 README | Keep the frozen files unchanged and point readers of the CSV alone to the correction note |
| U16 | Tier-2 evidence stays local by design. On this machine, 76 result files cited by tracked documents (5.5 MB, 61 of them under 64 KB) and 76 outputs named only as script default paths (42.9 MB) are in no repository; `tests/conftest.py` records that the frozen-artifact contracts are intentionally untracked. Two registry sources, `publication/idp_platform_capability_v1.json` and `INTEGRATIVE_ANALYSIS.md`, were removed from tracking on purpose on 2026-09-04 (`9b62f945`, `3b3f266b`), before the registry began citing them (2026-11-08), so a clean clone reports them as missing claim sources | Each file needs a third-party-licence check (per-record tables with public labels, ATLAS CC BY-NC derivatives), and what the public repository contains is the owner's curation decision | Either deposit the Tier-2 evidence bundle with the release (the artifact-bundle manifest already enumerates it) or restore the two registry sources; until then cite those two claims as local-only evidence |

### What this does not claim

- It does not designate a manuscript or title of record.
- It does not make `validate_publication_alignment.py` runnable from a clean
  clone; that validator needs the local manuscript, reviewer ZIP and upload
  staging, none of which are in Git.
- It does not change any scientific number or verdict.
- It does not publish the reserved DOI or verify the reviewer ZIP.
- It does not fix the wet-lab gap: the registered 4HIX sample has 0 of 18
  measured returns.

Verification run on 2026-12-05 (Python 3.14.5, development machine):

```text
python scripts/audit_doc_consistency.py --fail-on-stale --fail-on-missing-source -> exit 0
python scripts/validate_release_lineage.py --source-only              -> lineage-valid, 218 artifacts
python scripts/validate_publication_alignment.py                      -> status valid, errors []
python manage.py contracts                                             -> 742 passed, 0 skipped
clean-clone export of HEAD                                             -> lineage and doc consistency pass;
                                                                         two deliberately untracked registry sources reported missing
```
