"""疾病靶点设计口径 v1（docs/DISEASE_DESIGN_SPEC_V1.md）的接线守护。

只测纯函数与知识库元数据，不加载模型/不跑 AF2：
1. CDR 嫁接：区间拼接、长度校验、重叠拒绝；
2. 表位肽提取：连续区段封顶 45aa、缺失残基拒绝、超长退化最长 run；
3. 知识库支架结构引用：pdb_file 存在且链号与区域口径一致。
"""

from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ── CDR 嫁接 ────────────────────────────────────────────────────────────────

def test_graft_splices_cdr_spans_in_order():
    from webapp.graft import graft_region

    scaffold = "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"  # 36 aa
    assert graft_region(scaffold, [(5, 8)], "WXYZ") == "ABCDWXYZIJKLMNOPQRSTUVWXYZ1234567890"
    assert graft_region(scaffold, [(5, 8), (30, 32)], "WXYZABC") == \
        "ABCDWXYZIJKLMNOPQRSTUVWXYZ123ABC7890"


def test_graft_rejects_length_mismatch_and_overlap():
    from webapp.graft import graft_region

    scaffold = "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"
    with pytest.raises(ValueError, match="CDR 区间总宽"):
        graft_region(scaffold, [(5, 8)], "WXY")
    with pytest.raises(ValueError, match="重叠"):
        graft_region(scaffold, [(5, 10), (8, 12)], "A" * 11)


def test_cdr_spans_sorted_and_five_imk_total_width():
    from webapp.graft import cdr_spans

    import misfolding_knowledge_base as mkb

    spans = cdr_spans(mkb.get_scaffold("nanobody_5imk")["cdr_definitions"])
    assert spans == [(26, 33), (51, 58), (97, 113)]
    assert sum(end - start + 1 for start, end in spans) == 33


# ── 表位肽提取 ──────────────────────────────────────────────────────────────

@pytest.fixture()
def synthetic_pdb(tmp_path):
    # 标准 PDB 列布局：cols 13-16 原子名, 18-20 残基名, 22 链, 23-26 resseq
    lines = []
    for chain, count in (("A", 50), ("B", 5)):
        for i in range(1, count + 1):
            lines.append(
                f"ATOM  {i:5d}  CA  ALA {chain}{i:4d}    0.000  0.000  0.000")
    path = tmp_path / "synthetic.pdb"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_epitope_peptide_covers_min_contiguous_span(synthetic_pdb):
    from webapp.graft import epitope_peptide

    peptide = epitope_peptide(synthetic_pdb, "A", [10, 14, 22, 26, 40])
    assert peptide is not None and len(peptide) == 31  # 10..40 连续区段
    assert set(peptide) == {"A"}


def test_epitope_peptide_rejects_overlong_span(synthetic_pdb):
    from webapp.graft import epitope_peptide

    # 1..50 全选 → 覆盖区段 50 aa > 45 封顶，且最长 run 也是 50 → 拒绝
    assert epitope_peptide(synthetic_pdb, "A", list(range(1, 51))) is None


def test_epitope_peptide_pads_gaps_within_cap(synthetic_pdb):
    from webapp.graft import epitope_peptide

    # 散布残基的最小覆盖区段 ≤45 aa 时直接使用（含非表位填充）
    peptide = epitope_peptide(synthetic_pdb, "A", [5, 21, 22, 23, 24, 25,
                                                   26, 27, 28, 29, 30, 45])
    assert peptide is not None and len(peptide) == 41  # 5..45


def test_epitope_peptide_degrades_to_longest_run(synthetic_pdb):
    from webapp.graft import epitope_peptide

    # 覆盖区段 48 aa 超上限 → 退化到最长连续 run（1..10 → 10 aa）
    positions = list(range(1, 11)) + [44, 45, 46, 47, 48]
    peptide = epitope_peptide(synthetic_pdb, "A", positions)
    assert peptide is not None and len(peptide) == 10


def test_epitope_peptide_missing_chain_returns_none(synthetic_pdb):
    from webapp.graft import epitope_peptide

    assert epitope_peptide(synthetic_pdb, "Z", [1, 2, 3]) is None


# ── 知识库支架结构引用 ──────────────────────────────────────────────────────

def test_scaffold_structure_references_resolve():
    import misfolding_knowledge_base as mkb

    for key, scaffold in mkb.NANOBODY_SCAFFOLDS.items():
        chain = scaffold.get("chain") or "A"
        pdb_file = scaffold.get("pdb_file")
        if pdb_file is None:
            continue  # cAb1/4xm4：无真实结构，设计走 α-helix 模板（口径 v1 允许）
        path = PROJECT_ROOT / pdb_file
        assert path.exists(), f"{key} 的 pdb_file 不存在: {pdb_file}"
        # 结构里必须真的有该链（口径 v1：设计区域链前缀与支架链一致）
        chains = {line[21].strip()
                  for line in path.read_text(errors="ignore").splitlines()
                  if line.startswith("ATOM")}
        assert chain in chains, f"{key} 声明链 {chain} 不在 {pdb_file} 中"


def test_five_imk_sequence_matches_structure_chain_b():
    import misfolding_knowledge_base as mkb

    from webapp.graft import AA_3TO1

    scaffold = mkb.get_scaffold("nanobody_5imk")
    path = PROJECT_ROOT / scaffold["pdb_file"]
    residues = {}
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA" \
                and line[21].strip() == scaffold["chain"]:
            residues.setdefault(int(line[22:26]), line[17:20].strip())
    seq = ''.join(AA_3TO1.get(name, "X")
                  for _, name in sorted(residues.items()))
    assert seq == scaffold["sequence"], "5IMK 内置序列与结构链 B 不一致"
