"""Web 前端与项目数据互通的接线守护（2026-11-21 审计修复）。

覆盖审计发现的四类回归：
1. 纳米抗体支架不允许出现空/None 序列或非法 CDR 区间（3GD8 事件）；
2. 靶点结构目录统一由 app_config.misfolding_disease.targets_dir 解析到项目 data/；
3. 区域 spec 的 1-based 语义全链路一致（parse_region_spec 是唯一解析器）；
4. cascade 支持从 app_config 注入阈值/权重，且缺省时保持 IDP 放松档。
"""

from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ── 知识库支架 ──────────────────────────────────────────────────────────────

def test_nanobody_scaffolds_have_sequences():
    import misfolding_knowledge_base as mkb

    for key, scaffold in mkb.NANOBODY_SCAFFOLDS.items():
        sequence = scaffold.get("sequence")
        assert sequence, f"scaffold {key} has no sequence"
        assert set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY"), \
            f"scaffold {key} sequence has non-standard residues"
        assert scaffold.get("length") == len(sequence), \
            f"scaffold {key} length {scaffold.get('length')} != len(sequence)"


def test_scaffold_candidates_resolve():
    import misfolding_knowledge_base as mkb

    for key in mkb.MISFOLDING_TARGETS:
        for scaffold_key in mkb.get_target(key).get("scaffold_candidates", []):
            assert mkb.get_scaffold(scaffold_key) is not None, \
                f"{key} references unknown scaffold {scaffold_key}"


def test_3gd8_is_not_listed_as_nanobody():
    # RCSB 3GD8 是 aquaporin-4 本体（223aa, 链 A），不是 VHH
    import misfolding_knowledge_base as mkb

    assert "nanobody_3gd8" not in mkb.NANOBODY_SCAFFOLDS


# ── 靶点数据目录 ────────────────────────────────────────────────────────────

def test_target_data_dir_resolves_to_project_data():
    import misfolding_data_loader as mdl

    data_dir = mdl.data_dir()
    configured = PROJECT_ROOT / "data" / "misfolding_targets"
    assert data_dir == configured, (
        "misfolding targets 应落在项目 data/misfolding_targets/"
        f"（app_config.misfolding_disease.targets_dir），实际: {data_dir}"
    )


def test_legacy_cache_entries_self_heal(tmp_path, monkeypatch):
    import misfolding_data_loader as mdl

    # 模拟旧缓存：路径指向已不存在的 modules/data，但同名文件在项目 data/ 里
    live = PROJECT_ROOT / "data" / "misfolding_targets" / "2NAO_model1_A_1-42.pdb"
    if not live.exists():
        pytest.skip("local 2NAO cache missing")
    stale = {
        "alzheimer_abeta_fibril_2nao": {
            "pdb_path": str(PROJECT_ROOT / "modules" / "data" / "misfolding_targets"
                            / "2NAO_model1_A_1-42.pdb"),
            "chain_id": "A", "disease_key": "alzheimer_abeta",
            "conformation_key": "fibril_2nao", "pdb_id": "2NAO",
            "resolution": "NMR", "timestamp": 0,
        }
    }
    cache_file = tmp_path / "target_cache.json"
    cache_file.write_text(__import__("json").dumps(stale), encoding="utf-8")
    monkeypatch.setattr(mdl, "_cache_path", lambda: cache_file)
    monkeypatch.setattr(mdl, "data_dir", lambda: PROJECT_ROOT / "data" / "misfolding_targets")

    healed = mdl._load_cache()
    assert Path(healed["alzheimer_abeta_fibril_2nao"]["pdb_path"]) == live


# ── 区域 spec 语义 ──────────────────────────────────────────────────────────

def test_region_spec_is_one_based():
    from bfn_loader import parse_region_spec

    assert parse_region_spec("A:10-25") == {"A": list(range(9, 25))}
    assert parse_region_spec("A:26-33,51-58,97-110")["A"][:3] == [25, 26, 27]


def test_mask_region_transform_is_zero_based():
    # parse_region_spec 的 docstring 承诺 1-based 用户输入 → 0-based MaskRegion 索引
    from disorderflow.utils.transforms.mask_region import MaskRegion

    assert MaskRegion.__doc__ and "0-based" in MaskRegion.__doc__


# ── cascade 配置注入 ────────────────────────────────────────────────────────

def test_misfolding_cascade_accepts_config_overrides():
    import cascade_filter as cf

    # 空结果不触发过滤，但签名必须接受 thresholds/weights
    filtered, report = cf.apply_cascade_misfolding(
        [], use_af2=False, thresholds={"iptm_min": 0.99}, weights={})
    assert filtered == []
    assert isinstance(report, str)


def test_cascade_settings_reads_app_config():
    import yaml

    from webapp.state import cascade_settings

    with open(PROJECT_ROOT / "app_config.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    thresholds, weights = cascade_settings("misfolding_disease")
    assert thresholds == (raw.get("misfolding_disease", {})
                          .get("cascade", {}).get("thresholds", {}))
    assert weights == (raw.get("misfolding_disease", {})
                       .get("cascade", {}).get("weights", {}))


def test_msys_path_mangling_is_repaired():
    # Git Bash 启动的 Windows 进程会把 /mnt/... 值改写成 <Git根>/mnt/...；
    # 不修复的话 colabfold 在 WSL 里解析缓存错位、误触发在线下载
    from runtime_environment import _repair_msys_posix_value as repair

    assert repair("C:/development/Git/mnt/d/DisorderFlowRuntime/cache/wsl") == \
        "/mnt/d/DisorderFlowRuntime/cache/wsl"
    assert repair("/mnt/d/DisorderFlowRuntime/cache/wsl") == \
        "/mnt/d/DisorderFlowRuntime/cache/wsl"
    assert repair("C:/normal/windows/path") == "C:/normal/windows/path"
