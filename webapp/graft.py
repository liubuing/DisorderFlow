"""graft — 疾病靶点设计口径 v1 的纯函数工具。

只做两件事，不依赖 torch/numpy，便于单测：
1. 把 CDR 区域设计序列嫁接回支架全长序列（BFN 输出是区域序列）；
2. 从靶点 PDB + 表位残基列表提取一段连续表位肽（AF2 multimer 的 antigen 链）。

口径要点（docs/DISEASE_DESIGN_SPEC_V1.md）：
- CDR 区间是支架序列上的 1-based 闭区间，与 parse_region_spec 的用户语义一致；
- 表位肽取表位残基的最小覆盖连续区段，封顶 45 aa（AF2 抗原肽长度经验上限）；
- 取不出连续肽段时返回 None，由调用方回落到知识库文献表位或跳过验证。
"""

from __future__ import annotations

import re

AA_3TO1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
    'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
    'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V',
}


def parse_region_chain(spec: str) -> tuple[str, list[int]]:
    """Return (chain_id, sorted 1-based residue positions) for "A:10-25,40" specs.

    只取第一个链的残基；多链 spec 在疾病靶点口径里不合法，由调用方报错。
    """
    match = re.match(r"^([A-Za-z0-9]+):([0-9,\-\s]+)$", str(spec or "").strip())
    if not match:
        raise ValueError(f"区域格式无效（需要 链:残基 段）: {spec!r}")
    chain, body = match.group(1), match.group(2)
    positions: list[int] = []
    for segment in body.split(","):
        segment = segment.strip()
        if not segment:
            continue
        if "-" in segment:
            start, end = segment.split("-", 1)
            start, end = int(start), int(end)
            if start < 1 or end < start:
                raise ValueError(f"非法 1-based 残基区段: {segment}")
            positions.extend(range(start, end + 1))
        else:
            position = int(segment)
            if position < 1:
                raise ValueError(f"非法 1-based 残基位置: {segment}")
            positions.append(position)
    if not positions:
        raise ValueError(f"区域没有残基: {spec!r}")
    return chain, sorted(set(positions))


def cdr_spans(cdr_definitions: dict) -> list[tuple[int, int]]:
    """CDR 定义 dict → 按 CDR1..n 顺序的 1-based 闭区间列表。"""
    spans = [tuple(v) for v in (cdr_definitions or {}).values()]
    return sorted(spans, key=lambda span: span[0])


def graft_region(scaffold_sequence: str, spans: list[tuple[int, int]],
                 region_sequence: str) -> str:
    """把设计出的区域序列按 CDR 区间拼接回支架全长序列。

    区间必须互不重叠、升序；region_sequence 长度必须等于区间总宽。
    """
    spans = sorted(spans, key=lambda span: span[0])
    total = sum(end - start + 1 for start, end in spans)
    if len(region_sequence) != total:
        raise ValueError(
            f"设计序列长度 {len(region_sequence)} 与 CDR 区间总宽 {total} 不符")
    pieces: list[str] = []
    cursor = 0    # 0-based：已消费的支架前缀右边界
    offset = 0    # 已消费的设计序列长度
    for start, end in spans:
        if start - 1 < cursor:
            raise ValueError(f"CDR 区间重叠: {start}-{end}")
        pieces.append(scaffold_sequence[cursor:start - 1])
        pieces.append(region_sequence[offset:offset + (end - start + 1)])
        offset += end - start + 1
        cursor = end
    pieces.append(scaffold_sequence[cursor:])
    grafted = ''.join(pieces)
    if len(grafted) != len(scaffold_sequence):
        raise ValueError("嫁接后长度与支架不一致（内部错误）")
    return grafted


def _contiguous_runs(positions: list[int]) -> list[tuple[int, int]]:
    """升序残基列表 → [(run_start, run_end), ...] 连续段。"""
    runs: list[tuple[int, int]] = []
    for position in sorted(set(positions)):
        if runs and position == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], position)
        else:
            runs.append((position, position))
    return runs


def covering_span(positions: list[int], max_len: int = 45) -> tuple[int, int] | None:
    """包含全部残基的最小连续区段；超过 max_len 时返回 None。"""
    if not positions:
        return None
    start, end = min(positions), max(positions)
    if end - start + 1 > max_len:
        return None
    return start, end


def epitope_peptide(pdb_path: str, chain: str, positions: list[int],
                    max_len: int = 45, min_len: int = 6) -> str | None:
    """从靶点 PDB 提取覆盖表位残基的连续肽段序列。

    优先取包含全部表位残基的最小连续区段；超长时退化为最长连续 run；
    仍短于 min_len 视为取不出可用肽段，返回 None。
    """
    residues: dict[int, str] = {}
    try:
        with open(pdb_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                if line[21].strip() != chain:
                    continue
                if line[12:16].strip() != "CA":
                    continue
                try:
                    resseq = int(line[22:26])
                except ValueError:
                    continue
                aa = AA_3TO1.get(line[17:20].strip())
                if aa and resseq not in residues:
                    residues[resseq] = aa
    except OSError:
        return None
    if not residues or not positions:
        return None

    span = covering_span(positions, max_len=max_len)
    if span is None:
        runs = _contiguous_runs(positions)
        span = max(runs, key=lambda run: run[1] - run[0]) if runs else None
        # 最长 run 仍超上限 → 表位选择过于分散/宽泛，拒绝而不是任意截断
        if span is None or span[1] - span[0] + 1 > max_len:
            return None
    if span is None:
        return None
    start, end = span
    if end - start + 1 < min_len:
        return None
    missing = [r for r in positions if start <= r <= end and r not in residues]
    if missing:
        return None
    return ''.join(residues[r] for r in range(start, end + 1) if r in residues)
