#!/usr/bin/env python3
"""Classify the 4HIX-gated test modules by their local-artifact dependencies.

用途：conftest.py 用 `data/anti_abeta_refs/4HIX.pdb` 的存在性门控了 40 个
科学契约测试模块（干净 checkout 全部静默跳过）。本脚本静态扫描每个模块
引用的 data|results|outputs|logs|release|publication|dist 路径，分为
"只差 4HIX（可 CI 下载公开文件解决）"与"依赖更多本地产物（保持跳过）"两类。
一次性分析脚本，产物打印到 stdout。
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULES = """test_aayl_failure_v3 test_aayl_learnability test_aayl_low_order test_aayl_remeasurement
test_abeta_4hix_af2_gate test_bfn_loader_antigen_roles test_candidate_interface_dataset_builder
test_candidate_interface_multiscaffold_builder test_csn_c0_contracts test_ecls_submission
test_esel_e0b_contracts test_flex_j0_contracts test_flex_j0b_contracts test_followup_scientific_contracts
test_h3_publication_package test_ibec_tau_candidates test_ibec_tau_sanity
test_idp_ensemble_bfn_state_compatibility test_idp_ensemble_correction_v3 test_idp_ensemble_expanded_rcsb_v2
test_idp_ensemble_final_confirmation_v1 test_idp_ensemble_matched_generation test_idp_ensemble_matched_scoring
test_idp_level2_computational_validation test_idp_level2_stability_abstention test_multiscaffold_v2_generation
test_pae_dense_v6 test_pae_sequence_order_v5 test_publication_alignment test_release_lineage
test_runtime_environment test_statecontrast_v2_fold_loaders test_successor_v3
test_successor_v3_confirmatory_contract test_successor_v3_exploratory test_successor_v3_future_snapshot_runner
test_target_design_helpers test_v5_1_expression_package""".split()

PATTERN = re.compile(r'["\']((?:data|results|outputs|logs|release|publication|dist)[/\\\\][^"\']+)["\']')

only_4hix, needs_more = [], {}
for name in MODULES:
    path = ROOT / "tests" / f"{name}.py"
    if not path.exists():
        print("MISSING FILE:", name)
        continue
    refs = set(PATTERN.findall(path.read_text(encoding="utf-8", errors="replace")))
    refs = {r.replace("\\", "/") for r in refs}
    non_4hix = {r for r in refs if "4HIX" not in r.upper() and "anti_abeta_refs" not in r}
    if not non_4hix:
        only_4hix.append(name)
    else:
        needs_more[name] = sorted(non_4hix)

print(f"=== only need 4HIX ({len(only_4hix)}):")
print(" ", only_4hix)
print(f"=== need more ({len(needs_more)}):")
for name, refs in needs_more.items():
    print(" ", name, "<-", refs[:5])
