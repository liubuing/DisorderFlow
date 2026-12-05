"""操作层：把界面的一次请求翻译成一次可运行的科研任务。

这一层不依赖任何 UI 框架，输入是普通 dict / 文件路径，输出是可直接 JSON
序列化的 `OpResult`。Web 服务、CLI、测试都调用它。

设计约定：
- 所有路径由调用方（服务端）解析后传入，操作层不信任原始字符串；
- 结果表统一为 ``columns + rows``，避免把 pandas 对象泄漏到传输层；
- 产物写入调用方给定的 ``outdir``，返回相对文件名，不回传绝对路径。
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

Progress = Callable[..., None]


@dataclass
class OpResult:
    status: str = "ok"                 # ok | warn | error
    summary: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    log: str = ""
    artifacts: list[Path] = field(default_factory=list)

    def as_dict(self, artifact_names: list[str] | None = None) -> dict:
        return {
            "status": self.status,
            "summary": self.summary,
            "columns": self.columns,
            "rows": self.rows,
            "log": self.log,
            "artifacts": artifact_names or [],
        }


# ── 工具函数 ────────────────────────────────────────────────────────────────

def _frame(frame: Any) -> tuple[list[str], list[list[Any]]]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return [], []
    columns = [str(c) for c in frame.columns]
    clean = frame.astype(object).where(pd.notna(frame), "")
    return columns, [[_cell(v) for v in row] for row in clean.values.tolist()]


def _cell(value: Any) -> Any:
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def _stash(path: str | os.PathLike | None, outdir: Path, name: str) -> Path | None:
    """把临时产物落到 run 目录，返回新路径。"""
    if not path:
        return None
    src = Path(path)
    if not src.exists():
        return None
    dest = outdir / name
    try:
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return dest
    except OSError:
        return src


def _noop(*_args, **_kwargs) -> None:
    return None


def _safe_label(value: Any, fallback: str = "target") -> str:
    label = re.sub(r"[^A-Za-z0-9_-]", "_", str(value or "")).strip("_")
    return label[:64] or fallback


def _count(rows: list[list]) -> int:
    return len(rows)


# ── 设计 ────────────────────────────────────────────────────────────────────

def design_single(pdb_path: str, params: dict, outdir: Path,
                  progress: Progress = _noop) -> OpResult:
    from webapp.pipelines import run_design

    tool = params.get("tool", "BFN (通用蛋白设计)")
    progress(0.1, desc="设计进行中")
    text, fasta_path, frame = run_design(
        pdb_path, tool,
        params.get("heavy", "H"), params.get("light", "L"),
        int(params.get("samples", 3)), bool(params.get("stochastic", False)),
        bool(params.get("eval_mode", True)),
        params.get("region", "A:10-25"),
        int(params.get("samples", 3)), bool(params.get("stochastic", False)),
        bool(params.get("eval_mode", True)),
        params.get("chains", "A"), float(params.get("temperature", 0.1)),
        int(params.get("samples", 3)), int(params.get("seed", 42)),
        params.get("omit", ""),
        params.get("chain", "A"), float(params.get("temperature", 0.1)),
        int(params.get("samples", 3)),
    )
    columns, rows = _frame(frame)
    artifact = _stash(fasta_path, outdir, "design.fasta")

    if not fasta_path:
        return OpResult("warn", "未产生候选序列", columns, rows, text)

    return OpResult(
        "ok",
        f"完成 · {_count(rows)} 条候选 · {tool.split(' (')[0]}",
        columns, rows, text,
        [artifact] if artifact else [],
    )


def design_batch(files: list[dict], params: dict, outdir: Path,
                 progress: Progress = _noop) -> OpResult:
    from webapp.pipelines import run_batch

    if not files:
        return OpResult("error", "没有输入文件")

    shims = [type("F", (), {"name": item["path"]})() for item in files]
    tool = params.get("tool", "BFN (通用蛋白设计)")
    text, summary_path, frame = run_batch(
        shims, tool,
        params.get("region", "A:10-25"),
        params.get("chains", "A"),
        float(params.get("temperature", 0.1)),
        int(params.get("samples", 3)),
        progress,
    )
    columns, rows = _frame(frame)
    artifact = _stash(summary_path, outdir, "batch_summary.json")
    return OpResult(
        "ok",
        f"批量完成 · {len(files)} 个文件 · {_count(rows)} 条候选",
        columns, rows, text,
        [artifact] if artifact else [],
    )


def design_target(params: dict, outdir: Path, progress: Progress = _noop) -> OpResult:
    from webapp.pipelines import run_target_design

    target_pdb = params.get("target_pdb")
    antibody_pdb = params.get("antibody_pdb")
    region = (params.get("epitope") or "").strip()
    if not target_pdb:
        return OpResult("error", "请先上传靶点结构")
    if not region:
        return OpResult("error", "请先分析并确认表位区域")
    if not antibody_pdb:
        return OpResult("error", "请先上传抗体结构")

    tool = params.get("tool", "BFN (抗体CDR设计)")
    text, fasta_text, validation, frame = run_target_design(
        target_pdb, params.get("chain", "A"), region,
        antibody_pdb, params.get("heavy", "H"), params.get("light", "L"),
        tool, bool(params.get("use_constraint", True)),
        float(params.get("cutoff", 10)),
        int(params.get("samples", 3)), bool(params.get("stochastic", False)),
        bool(params.get("eval_mode", True)),
        float(params.get("temperature", 0.1)), int(params.get("samples", 3)),
        int(params.get("seed", 42)), params.get("omit", ""),
        float(params.get("temperature", 0.1)), int(params.get("samples", 3)),
    )
    columns, rows = _frame(frame)
    log = text if not validation else f"{text}\n\n{'=' * 50}\n{validation}"
    artifacts: list[Path] = []
    if fasta_text:
        path = outdir / "design.fasta"
        path.write_text(fasta_text, encoding="utf-8")
        artifacts.append(path)
        return OpResult("ok", f"完成 · {_count(rows)} 条候选 · 表位 {region}",
                        columns, rows, log, artifacts)
    return OpResult("warn", "未产生候选序列", columns, rows, log)


def design_disease(params: dict, outdir: Path, progress: Progress = _noop) -> OpResult:
    """疾病靶点设计 — 口径 v1（docs/DISEASE_DESIGN_SPEC_V1.md）。

    靶点/表位参与边界：
    - 设计几何用支架真实 PDB（知识库 pdb_file），没有时才退到 α-helix 模板并显著标注；
    - 表位做 provenance 记录 + 表面性质报告（供 CDR 互补性人工判读），不参与打分；
    - AF2 multimer 复合体验证为可选开关（默认关）：CDR 嫁接回支架全长序列 +
      表位连续肽段 → alphafold2_multimer_v3 → AF2 界面结构置信度。
    """
    import cascade_filter as cf
    import misfolding_knowledge_base as mkb

    import target_design_helpers as tdh
    from webapp.baselines import run_esmif, run_mpnn
    from webapp.design import confidence_quality_label, run_bfn_protein
    from webapp.graft import cdr_spans, epitope_peptide, graft_region, parse_region_chain
    from webapp.sequtils import fasta_to_pdb_file

    sequence = (params.get("sequence") or "").strip()
    target_pdb = params.get("target_pdb")
    epitope = (params.get("epitope") or "").strip()
    tool = params.get("tool", "BFN (通用蛋白设计)")
    samples = int(params.get("samples", 8))
    stochastic = bool(params.get("stochastic", False))
    eval_mode = bool(params.get("eval_mode", True))
    af2_validate = bool(params.get("af2_validate", False))
    af2_topk = max(1, min(5, int(params.get("af2_topk", 3))))

    scaffold_key = params.get("scaffold") or ""
    scaffold = mkb.get_scaffold(scaffold_key) or {}
    scaffold_chain = scaffold.get("chain") or "A"
    spans = cdr_spans(scaffold.get("cdr_definitions") or {})
    scaffold_seq = (scaffold.get("sequence") or "").strip()
    if sequence and scaffold_seq and sequence != scaffold_seq:
        # 界面允许手改序列；此时 CDR 区间不再可靠，AF2 嫁接验证没有意义
        spans = []

    region = (params.get("region") or "").strip()
    if not region and spans:
        region = f"{scaffold_chain}:" + ",".join(f"{a}-{b}" for a, b in spans)
    if not region:
        region = "A:26-33,51-58,97-110"

    if not sequence:
        return OpResult("error", "请先选择支架或输入抗体序列")
    if not target_pdb:
        return OpResult("error", "请先加载靶点结构")

    # ── 支架几何：真实结构优先（口径 v1） ──
    project_root = Path(__file__).resolve().parents[1]
    structure_file = scaffold.get("pdb_file")
    structure_path = (project_root / structure_file) if structure_file else None
    geometry_notes: list[str] = []
    if structure_path and structure_path.exists():
        ab_pdb = str(structure_path)
        geometry_notes.append(f"支架几何: 真实结构 {structure_path.name}（链 {scaffold_chain}）")
        prefix = re.match(r"^([A-Za-z0-9]+):", region)
        if prefix and prefix.group(1) != scaffold_chain:
            region = scaffold_chain + region[prefix.end() - 1:]
            geometry_notes.append(f"设计区域链前缀已改写为 {scaffold_chain}")
    else:
        ab_pdb, conversion = fasta_to_pdb_file(f">scaffold\n{sequence}")
        if not ab_pdb:
            return OpResult("error", f"无法生成抗体模板 — {conversion}")
        geometry_notes.append("支架几何: α-helix 模板（非真实折叠，结构条件仅供参考）")

    progress(0.15, desc="设计抗体序列")
    if tool.startswith("BFN"):
        report, fasta_text, results = run_bfn_protein(
            ab_pdb, region, samples, stochastic, eval_mode, defer_cascade=True)
    elif tool == "ProteinMPNN":
        chain = region.split(":", 1)[0]
        report, fasta_text, results = run_mpnn(ab_pdb, chain, samples, 0.1, 42, "")
    else:
        chain = region.split(":", 1)[0]
        report, fasta_text, results = run_esmif(ab_pdb, chain, 0.1, samples)

    from webapp.state import cascade_settings
    thresholds, weights = cascade_settings("misfolding_disease")
    try:
        ranked, cascade_report = cf.apply_cascade_misfolding(
            results, use_af2=False, thresholds=thresholds, weights=weights,
            use_bfn_confidence=False)
    except Exception as exc:  # 保留原始 FASTA，避免把未筛选候选送入 AF2
        ranked = []
        cascade_report = f"序列初筛失败：{type(exc).__name__}: {exc}"

    # ── 表位表面性质报告（口径 v1：只做判读辅助，不参与打分） ──
    epitope_report = ""
    if epitope:
        try:
            e_chain, e_positions = parse_region_chain(epitope)
            scored = tdh.score_epitope_residues(target_pdb, e_chain)
            selected = [d for d in scored if d.get("resseq") in set(e_positions)]
            if selected:
                positive = sum(d.get("resname") in ("ARG", "LYS", "HIS") for d in selected)
                negative = sum(d.get("resname") in ("ASP", "GLU") for d in selected)
                hydrophobic = sum(d.get("resname") in (
                    "ALA", "VAL", "LEU", "ILE", "PHE", "TRP", "MET", "PRO") for d in selected)
                polar = len(selected) - positive - negative - hydrophobic
                mean_sasa = sum(float(d.get("rel_sasa") or 0) for d in selected) / len(selected)
                epitope_report = (
                    f"表位表面性质（{e_chain} {e_positions[0]}-{e_positions[-1]}，"
                    f"{len(selected)} 残基）: 正电 {positive} | 负电 {negative} | "
                    f"疏水 {hydrophobic} | 极性 {polar} | 平均相对SASA {mean_sasa:.2f}"
                    "（判读参考：CDR 应与上表互补）")
        except Exception as exc:  # noqa: BLE001 - 报告失败不阻断设计
            epitope_report = f"表位报告跳过: {type(exc).__name__}: {exc}"

    # ── 可选 AF2 multimer 复合体验证（默认关） ──
    from webapp.state import CONFIDENCE_DEFAULTS, load_app_config
    confidence_thresholds = (load_app_config() or {}).get("confidence", CONFIDENCE_DEFAULTS)

    af2_map: dict[int, dict] = {}
    grafted: dict[int, str] = {}
    af2_notes: list[str] = []
    antigen_seq = ""
    af2_artifacts: list[Path] = []
    if af2_validate and ranked:
        try:
            progress(0.5, desc="AF2 复合体验证")
            from af2_validator import validate_sequences

            candidates = ranked[:af2_topk]
            for index, item in enumerate(candidates):
                designed = (item.get("sequence") or "").replace("/", "").strip()
                if tool.startswith("BFN"):
                    if not spans:
                        af2_notes.append("候选嫁接跳过: 支架无 CDR 定义或序列被手改")
                        continue
                    try:
                        grafted[index] = graft_region(scaffold_seq or sequence, spans, designed)
                    except ValueError as exc:
                        af2_notes.append(f"候选嫁接跳过: {exc}")
                else:
                    # ProteinMPNN / ESM-IF 重设计整条链，输出即全长序列
                    grafted[index] = designed

            if epitope:
                try:
                    e_chain, e_positions = parse_region_chain(epitope)
                    antigen_seq = epitope_peptide(target_pdb, e_chain, e_positions) or ""
                except ValueError:
                    antigen_seq = ""
            if not antigen_seq:
                # 回落：知识库文献表位（连续区段）
                e_chain, _ = parse_region_chain(epitope) if epitope else ("A", [])
                for known in mkb.get_known_epitope_regions(params.get("disease") or ""):
                    bounds = known.get("region")
                    if bounds and len(bounds) == 2:
                        antigen_seq = epitope_peptide(
                            target_pdb, e_chain,
                            list(range(bounds[0], bounds[1] + 1))) or ""
                        if antigen_seq:
                            af2_notes.append(
                                f"表位肽回落到文献表位 {bounds[0]}-{bounds[1]} ({known.get('ab', '')})")
                            break
            if not antigen_seq:
                raise ValueError("无法从靶点提取连续表位肽（请把靶点表位改成更集中的区段）")
            graftable = [(index, seq) for index, seq in grafted.items()]
            if not graftable:
                raise ValueError("没有可验证候选（设计区域与 CDR 定义不一致）")

            af2_results = validate_sequences(
                [seq for _, seq in graftable], antigen_sequences=antigen_seq,
                output_dir=str(outdir / "af2_complex"),
                model_type="alphafold2_multimer_v3", num_recycle=1,
                msa_mode="single_sequence",
                progress_cb=lambda i, t, s: progress(
                    0.5 + 0.45 * i / max(1, t), desc=f"AF2 {i + 1}/{t}: {s}"))
            for position, result in enumerate(af2_results):
                index = graftable[position][0] if position < len(graftable) else None
                if index is None:
                    continue
                if not result.get("success"):
                    af2_notes.append(f"候选 {index + 1} AF2 失败: "
                                     f"{result.get('error') or '未知原因'}")
                    continue
                if result.get("success") and result.get("iptm") is not None:
                    af2_map[index] = result
                    pdb_file = result.get("pdb_path")
                    stashed = _stash(pdb_file, outdir, Path(str(pdb_file)).name) if pdb_file else None
                    if stashed:
                        af2_artifacts.append(stashed)
            af2_notes.append(
                f"AF2 复合体验证: {len(af2_map)}/{len(graftable)} 成功 | "
                f"抗原肽 {len(antigen_seq)} aa | multimer_v3 ×1 recycle")
        except Exception as exc:  # noqa: BLE001 - 验证失败不吞掉设计结果
            af2_notes.append(f"AF2 复合体验证跳过: {type(exc).__name__}: {exc}")

    # ── 结果表：AF2 开启时附接口列 ──
    record_rows = []
    for index, item in enumerate(ranked, 1):
        row = {
            "序列初筛顺序": index,
            "Sequence": (item.get("sequence") or "")[:40],
            "PPL": round(item["ppl"], 2) if item.get("ppl") is not None else "-",
            "BFN pLDDT": round(item["plddt"], 3) if item.get("plddt") is not None else "-",
            "BFN ipTM": round(item["iptm"], 3) if item.get("iptm") is not None else "-",
            "结合实测状态": "本次无实测记录",
        }
        if af2_validate:
            validated = af2_map.get(index - 1)
            iptm = validated.get("iptm") if validated else None
            row.update({
                "AF2 pLDDT": (round(validated["plddt"], 1)
                              if validated and validated.get("plddt") is not None else "-"),
                "AF2 ipTM": round(iptm, 3) if iptm is not None else "-",
                "AF2 maxPAE": (round(validated["max_pae"], 1)
                               if validated and validated.get("max_pae") is not None else "-"),
                "AF2 界面结构置信度": confidence_quality_label(iptm, confidence_thresholds, "iptm")
                if iptm is not None else "-",
            })
        record_rows.append(row)
    frame = pd.DataFrame(record_rows)
    columns, rows = _frame(frame)

    artifacts: list[Path] = []
    if fasta_text:
        path = outdir / "design.fasta"
        path.write_text(fasta_text, encoding="utf-8")
        artifacts.append(path)
    if af2_map:
        # 全长嫁接序列 + 靶点/表位 provenance，供下游 AF2 复现
        fasta_lines = []
        for index in sorted(af2_map):
            iptm = af2_map[index].get("iptm") or 0
            fasta_lines.append(
                f">disease_design scaffold={scaffold_key or 'custom'} "
                f"target={Path(target_pdb).name} epitope={epitope or 'n/a'} "
                f"antigen_peptide={len(antigen_seq)}aa rank={index + 1} iptm={iptm:.3f}")
            fasta_lines.append(grafted[index])
        path = outdir / "disease_complex.fasta"
        path.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
        artifacts.append(path)
    artifacts.extend(af2_artifacts)

    # 靶点与表位进入运行日志/manifest：界面拆成两个字段后不再互相覆盖
    context = [f"靶点: {Path(target_pdb).name} | 表位: {epitope or '未指定'}"
               f" | 抗体设计区域: {region}"]
    context.extend(geometry_notes)
    if epitope_report:
        context.append(epitope_report)
    context.extend(af2_notes)
    log = "\n\n".join(part for part in ["\n".join(context), report, cascade_report]
                      if part.strip())
    if not ranked:
        return OpResult("warn", "没有候选通过序列初筛", columns, rows, log, artifacts)
    summary = f"完成 · {len(ranked)} 条候选 · 表位 {epitope or '—'}"
    if af2_validate:
        summary += f" · AF2 {len(af2_map)}/{len(grafted)} 成功"
    return OpResult("ok", summary, columns, rows, log, artifacts)


# ── 验证 ────────────────────────────────────────────────────────────────────

def validate_af2(fasta_text: str, params: dict, outdir: Path,
                 progress: Progress = _noop) -> OpResult:
    from webapp.af2 import run_alphafold_prediction

    if not fasta_text or not fasta_text.strip():
        return OpResult("error", "请提供 FASTA 序列")

    log, pdb_path, _result_dir = run_alphafold_prediction(
        fasta_text, None,
        int(params.get("models", 1)), int(params.get("recycles", 1)),
        bool(params.get("dropout", False)), progress,
    )
    if not pdb_path:
        return OpResult("warn", "预测结束但没有 PDB 输出", [], [], log)

    artifact = _stash(pdb_path, outdir, Path(pdb_path).name)
    return OpResult("ok", "预测完成 · 已生成最佳结构", [], [], log,
                    [artifact] if artifact else [])


def validate_confidence(pdb_path: str, params: dict, outdir: Path,
                        progress: Progress = _noop) -> OpResult:
    from webapp.design import run_bfn_confidence_evaluation

    region = params.get("region", "A:10-25")
    text, frame = run_bfn_confidence_evaluation(pdb_path, region)
    columns, rows = _frame(frame)
    if not rows:
        return OpResult("warn", "评估未返回逐残基结果", [], [], text)
    return OpResult("ok", f"评估完成 · {len(rows)} 个残基", columns, rows, text)


def validate_iterative(pdb_path: str, params: dict, outdir: Path,
                       progress: Progress = _noop) -> OpResult:
    from af2_validator import validate_sequences
    from cascade_filter import apply_cascade_af2
    from disorderflow.datasets.protein import preprocess_protein_structure
    from disorderflow.utils.data import PaddingCollate
    from disorderflow.utils.misc import seed_all
    from disorderflow.utils.train import recursive_to
    from disorderflow.utils.transforms import get_transform
    from iterative_refiner import IterativeRefiner, format_refinement_report

    import torch

    from webapp.state import DEVICE, load_bfn

    region = (params.get("region") or "").strip()
    if not region:
        return OpResult("error", "请填写设计区域")
    samples = int(params.get("samples", 5))
    top_k = int(params.get("top_k", 2))
    rounds = int(params.get("rounds", 2))
    recycles = int(params.get("recycles", 1))

    def _regions(spec: str) -> dict[str, list[int]]:
        # 与 bfn_loader.parse_region_spec 共用 1-based → 0-based 语义，
        # 否则同一 "A:10-25" 在设计区与迭代精修里会差 1 个残基
        from modules.bfn_loader import parse_region_spec
        try:
            return parse_region_spec(spec)
        except ValueError as exc:
            raise ValueError(f"区域格式无效: {spec} ({exc})") from exc

    def design_fn(pdb, region_spec, count):
        regions = _regions(region_spec)
        if not regions:
            raise ValueError(f"区域格式无效: {region_spec}")
        model, config = load_bfn()
        seed_all(getattr(config.sampling, "seed", 42))
        structure = preprocess_protein_structure(pdb, chain_ids=list(regions))
        transform = get_transform([
            {"type": "mask_region", "regions": regions},
            {"type": "merge_protein"},
            {"type": "patch_protein"},
        ])
        batch = recursive_to(PaddingCollate()([transform(structure)]), DEVICE)
        mask = batch["generate_flag"][0].bool()
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        results = []
        for _ in range(count):
            with torch.no_grad():
                traj = model.sample(batch, sample_opt={"deterministic": False,
                                                       "num_recycles": 3})
            pred = traj[0][2][0][mask]
            logits = traj["pred_logits"][0][mask]
            logp = torch.log_softmax(logits[..., :20], dim=-1)
            nll = -logp[range(len(pred)), pred].mean()
            results.append({
                "sequence": "".join(alphabet[a] if a < 20 else "X" for a in pred.cpu()),
                "ppl": torch.exp(nll).item(),
                "entropy": -(torch.exp(logp) * logp).sum(dim=-1).mean().item(),
                "plddt": traj["plddt"][0][mask].mean().item(),
                "iptm": traj["iptm"][0].item(),
            })
        return results

    def af2_validator(sequences, output_dir=None, progress_cb=None):
        # IterativeRefiner 以 output_dir= 关键字调用（每轮独立目录）；
        # 单独调用时回落到本操作的 af2/ 目录。
        target_dir = str(output_dir) if output_dir is not None else str(outdir / "af2")
        return validate_sequences(sequences, output_dir=target_dir,
                                  num_recycle=recycles, progress_cb=progress_cb)

    from webapp.state import cascade_settings
    thresholds, weights = cascade_settings("workflow")

    def cascade_fn(rows):
        return apply_cascade_af2(rows, thresholds=thresholds, weights=weights)

    refiner = IterativeRefiner(
        design_fn=design_fn, af2_validator=af2_validator,
        cascade_fn=cascade_fn, n_samples=samples, top_k=top_k,
        max_rounds=rounds,
        progress_cb=lambda r, m, s: progress((r - 1) / m, desc=f"第 {r} 轮: {s}"),
        log_cb=lambda m: None,
    )
    result = refiner.run(pdb_path, region)
    report = format_refinement_report(result)
    best = getattr(result, "best_overall_sequence", "") or ""
    artifacts: list[Path] = []
    if best:
        path = outdir / "best_iterative.fasta"
        path.write_text(f">best_iterative rounds={rounds} "
                        f"ipTM={getattr(result, 'best_overall_iptm', 0):.3f}\n{best}\n",
                        encoding="utf-8")
        artifacts.append(path)
        return OpResult("ok", f"精修完成 · {rounds} 轮", [], [], report, artifacts)
    return OpResult("warn", "精修未产生结果", [], [], report)


def validate_loop(pdb_path: str, params: dict, outdir: Path,
                  progress: Progress = _noop) -> OpResult:
    import closed_loop_orchestrator as clo
    from af2_validator import validate_sequences

    import target_design_helpers as tdh
    from webapp.baselines import run_esmif, run_mpnn
    from webapp.design import run_bfn_protein

    tool = params.get("tool", "BFN (通用蛋白设计)")
    region = params.get("region", "A:25-35")
    ag_chain = params.get("ag_chain", "A")
    ab_chain = params.get("ab_chain", "B")

    def design_fn(pdb, region_spec, count):
        if tool.startswith("BFN"):
            _, _, results = run_bfn_protein(pdb, region_spec, count, True, True)
        elif tool == "ProteinMPNN":
            chains = re.findall(r"([A-Za-z0-9]+):", region_spec)
            _, _, results = run_mpnn(pdb, " ".join(chains) or "A", count, 0.1, 42, "")
        else:
            chain = region_spec.split(":")[0] if ":" in region_spec else "A"
            _, _, results = run_esmif(pdb, chain, 0.1, count)
        return results

    def af2_validator(sequences, output_dir, **kwargs):
        try:
            antigen = tdh.extract_seq_from_pdb(str(pdb_path), str(ag_chain))
            return validate_sequences(sequences, antigen_sequences=antigen,
                                      output_dir=output_dir,
                                      model_type="alphafold2_multimer_v3",
                                      num_recycle=1, progress_cb=None)
        except Exception as exc:  # noqa: BLE001
            return [{"sequence": s, "success": False, "error": str(exc),
                     "pdb_path": None} for s in sequences]

    physics = clo.create_physics_scorer(
        target_pdb_path=str(pdb_path), antibody_chains=ab_chain,
        antigen_chain=ag_chain, enable_relax=bool(params.get("relax", False)),
    )
    orchestrator = clo.ClosedLoopOrchestrator(
        design_fn=design_fn, af2_validator=af2_validator, physics_scorer=physics,
        finetune_fn=None,
        n_samples=int(params.get("samples", 15)),
        top_k=int(params.get("top_k", 5)),
        max_cycles=int(params.get("cycles", 3)),
        convergence_delta=float(params.get("convergence", 0.02)),
        selection_strategy="pareto_first",
        log_cb=lambda m: None,
        progress_cb=lambda c, m, s: progress((c - 1) / m + 0.1 / m,
                                             desc=f"Cycle {c}/{m}: {s}"),
    )
    result = orchestrator.run(initial_pdb=str(pdb_path), design_region=region)
    report = clo.format_closed_loop_report(result)

    rows = []
    for cycle in result.cycles:
        for item in cycle.all_ranked[:5]:
            rows.append({
                "Cycle": cycle.cycle_idx,
                "Rank": item.get("mo_rank", "?"),
                "Composite": item.get("mo_composite_score", 0),
                "ipTM": item.get("iptm", "") or "",
                "pLDDT": item.get("plddt", "") or "",
                "dG": item.get("dG", "") or "",
                "Sequence": (item.get("sequence", "") or "")[:40],
            })
    columns = ["Cycle", "Rank", "Composite", "ipTM", "pLDDT", "dG", "Sequence"]
    body = [[row.get(c, "") for c in columns] for row in rows]
    if not body:
        return OpResult("warn", "闭环没有产生记录", columns, body, report)
    return OpResult("ok", f"闭环完成 · {len(result.cycles)} 轮 · {len(body)} 条记录",
                    columns, body, report)


# ── 靶点 / 知识库 ───────────────────────────────────────────────────────────

def epitope_scan(pdb_path: str, chain: str, top_n: int = 20) -> dict:
    import target_design_helpers as tdh

    data = tdh.score_epitope_residues(
        pdb_path, chain,
        weights={"sasa": 0.4, "hydrophilicity": 0.35, "protrusion": 0.25},
    )
    table = tdh.format_epitope_table(data, top_n=int(top_n))
    region = (tdh.residues_to_region_spec(chain, [d["resseq"] for d in data[:5]])
              if data else "")
    rows = [[
        d.get("resseq"),
        d.get("resname"),
        round(float(d.get("combined_score", 0)), 3),
        round(float(d.get("rel_sasa", 0)), 2),
        round(float(d.get("hydrophilicity", 0)), 1),
        round(float(d.get("protrusion", 0)), 2),
    ] for d in (data or [])[:int(top_n)]]
    return {"table": table, "region": region,
            "columns": ["残基号", "残基", "综合分", "相对 SASA", "亲水性", "凸出度"],
            "rows": rows}


def chain_summary(pdb_path: str) -> dict:
    from webapp.sequtils import get_chain_info

    info = get_chain_info(pdb_path)
    chains = [{"id": cid, "length": meta.get("len", 0),
               "first": meta.get("first", "?"), "last": meta.get("last", "?"),
               "sequence": (meta.get("seq") or "")[:60]}
              for cid, meta in info.items()]
    return {"chains": chains}


def write_temp_pdb(sequence: str, outdir: Path) -> Path:
    """从 FASTA 文本生成 α-螺旋模板，落进 run 目录。"""
    from webapp.sequtils import fasta_to_pdb_file

    path, message = fasta_to_pdb_file(sequence)
    if not path:
        raise ValueError(message)
    dest = outdir / "template.pdb"
    shutil.copy2(path, dest)
    return dest


def tempdir_for(upload_root: Path) -> Path:
    return Path(tempfile.mkdtemp(prefix="df_", dir=str(upload_root)))


# ── 结构预览 ────────────────────────────────────────────────────────────────

def structure_preview(pdb_path: str, max_points: int = 480) -> dict:
    """抽取每条链的 CA 坐标，供前端画骨架投影。

    只返回坐标，不做任何渲染决策；降采样在服务端做，避免把 10 万行的
    PDB 整个丢给浏览器。
    """
    chains: dict[str, list[list[float]]] = {}
    for line in Path(pdb_path).read_text(errors="ignore").splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        chain = (line[21:22] or "A").strip() or "A"
        try:
            resseq = int(line[22:26])
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        chains.setdefault(chain, []).append([resseq, round(x, 2), round(y, 2), round(z, 2)])

    out = []
    for chain_id, atoms in chains.items():
        total = len(atoms)
        if total > max_points:
            step = max(1, total // max_points)
            atoms = atoms[::step]
        out.append({
            "id": chain_id,
            "count": total,
            "first": atoms[0][0] if atoms else 0,
            "last": atoms[-1][0] if atoms else 0,
            "atoms": atoms,
        })
    return {"chains": out}
