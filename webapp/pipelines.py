"""pipelines — 批量与统一管线编排（FastAPI 后端调用；2026-11-11 去 Gradio 化）。"""
import os, json, subprocess, tempfile, re, sys, yaml, time
from pathlib import Path
import torch
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'modules'))
import target_design_helpers as tdh
import cascade_filter as cf
import misfolding_knowledge_base as mkb
import misfolding_pipeline as mfp
import closed_loop_scorer as cls
import closed_loop_orchestrator as clo
from runtime_environment import build_colabfold_command, colabfold_environment

from webapp.baselines import run_esmif, run_mpnn
from webapp.design import build_results_dataframe, run_bfn_antibody, run_bfn_confidence_evaluation, run_bfn_protein
from webapp.sequtils import _save_fasta, detect_chains
from webapp.state import CONFIDENCE_DEFAULTS, DEVICE, load_app_config


def _user_error(prefix, exc):
    """把完整堆栈写入日志文件，界面只返回简洁摘要 + 日志路径。

    避免把原始 traceback（含本地路径）直接甩到 UI：对非作者不可读，
    且可能泄露环境细节。完整堆栈仍可在日志中查阅。
    """
    import traceback
    from datetime import datetime
    log_dir = Path(__file__).resolve().parent.parent / 'logs'
    try:
        log_dir.mkdir(exist_ok=True)
        log_path = log_dir / 'ui_errors.log'
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(f"\n[{datetime.now().isoformat(timespec='seconds')}] {prefix}\n")
            f.write(traceback.format_exc())
        detail = f"完整堆栈已写入: {log_path}"
    except Exception:
        detail = "（日志写入失败，请查看控制台）"
    return f"{prefix}: {type(exc).__name__}: {exc}\n{detail}"


def _noop_progress(*_args, **_kwargs):
    """没有 UI 上下文时的进度回调占位。"""
    return None


def run_batch(pdb_files, tool, region_spec, chains_spec, temperature, num_samples, progress=None):
    # 批量模式：对目录中的每个 PDB 依次跑所选设计工具，
    # 汇总为文本报告 + JSON 摘要 + DataFrame；单文件失败不中断整批
    if not pdb_files:
        return "请上传 PDB 文件", None, None
    progress = progress or _noop_progress

    results = []
    all_results_lists = []
    total = len(pdb_files)
    output_dir = Path('batch_results')
    output_dir.mkdir(exist_ok=True)

    for i, pf in enumerate(pdb_files):
        pdb_name = Path(pf.name).stem
        progress((i+1)/total, desc=f"处理 {pdb_name}...")

        try:
            if tool == "BFN (通用蛋白设计)":
                text, fasta_str, results_list = run_bfn_protein(pf.name, region_spec, num_samples, False, True)
            elif tool == "ProteinMPNN":
                text, fasta_str, results_list = run_mpnn(pf.name, chains_spec, num_samples, temperature, 42, "")
            elif tool == "ESM-IF":
                text, fasta_str, results_list = run_esmif(pf.name, chains_spec, float(temperature), num_samples)
            else:
                text = f"未知工具: {tool}"
                fasta_str = ""
                results_list = []
            results.append({'pdb': pdb_name, 'status': 'OK', 'text': text, 'fasta': fasta_str})
            all_results_lists.extend(results_list)
        except Exception as e:
            results.append({'pdb': pdb_name, 'status': 'ERROR', 'error': str(e)})

    # Build summary
    lines = [f"批量处理完成: {total} 个文件\n"]
    ok = sum(1 for r in results if r['status'] == 'OK')
    err = sum(1 for r in results if r['status'] == 'ERROR')
    lines.append(f"成功: {ok}  失败: {err}\n")
    lines.append("=" * 60)

    for r in results:
        lines.append(f"\n{'─'*60}")
        lines.append(f"📁 {r['pdb']}  [{r['status']}]")
        if r['status'] == 'OK':
            lines.append(r['text'])
        else:
            lines.append(f"错误: {r['error']}")

    # Save summary
    summary = {
        'tool': tool, 'total': total, 'ok': ok, 'error': err,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'results': [{k: v for k, v in r.items() if k not in ('text', 'fasta')} for r in results],
    }
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    json_path = output_dir / f'batch_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    # Also save individual results
    for r in results:
        if r['status'] == 'OK':
            txt_path = output_dir / f"{r['pdb']}_{tool}.txt"
            with open(txt_path, 'w') as f:
                f.write(r['text'])

    lines.append(f"\n结果已保存到: {output_dir}/")

    df = build_results_dataframe(all_results_lists)
    return '\n'.join(lines), str(json_path), df
def run_target_design(target_pdb, target_chain, epitope_region,
                       antibody_pdb, ab_heavy, ab_light,
                       design_tool, constraint_mode, constraint_cutoff,
                       bfn_samples, bfn_stochastic, bfn_eval,
                       mpnn_temp, mpnn_samples, mpnn_seed, mpnn_omit,
                       esmif_temp, esmif_samples):
    """Target-aware constrained design pipeline."""
    if not target_pdb or not os.path.exists(str(target_pdb)):
        return "请先完成步骤1：上传或预测靶点结构", "", "", None

    if not epitope_region or not epitope_region.strip():
        return "请先完成步骤2：分析并选择表位区域", "", "", None

    if not antibody_pdb or not os.path.exists(str(antibody_pdb)):
        return "请先完成步骤3：提供抗体结构", "", "", None

    # Parse epitope region
    # 表位残基跨链展平为集合，供"面向表位残基"搜索使用
    epitope_residues = tdh.parse_region_spec(epitope_region)
    if not epitope_residues:
        return f"表位区域格式错误: {epitope_region}", "", "", None

    # Flatten all epitope resseqs
    all_epitope_resseqs = []
    for rlist in epitope_residues.values():
        all_epitope_resseqs.extend(rlist)
    all_epitope_resseqs = sorted(set(all_epitope_resseqs))

    design_lines = []
    validation_text = ""

    try:
        complex_chains = None
        if design_tool == "BFN (抗体CDR设计)":
            # BFN 固定骨架设计不能拼接两个独立坐标系的 PDB：
            # 抗体 PDB 必须本身包含配准好的抗原链
            complex_chains = detect_chains(antibody_pdb)
            if target_chain not in complex_chains:
                return (
                    "BFN靶点设计要求抗体PDB本身包含已配准的抗原链；"
                    f"当前复合物缺少链 {target_chain}。不能合并两个独立坐标系的PDB。",
                    "", "", None)
        # If constraint mode is on, find antibody residues facing epitope
        design_region = None
        if constraint_mode:
            facing = tdh.find_residues_facing_region(
                antibody_pdb, target_chain, all_epitope_resseqs,
                ab_heavy, constraint_cutoff
            )
            # Also check light chain if specified
            facing_l = []
            if ab_light and ab_light.strip():
                facing_l = tdh.find_residues_facing_region(
                    antibody_pdb, target_chain, all_epitope_resseqs,
                    ab_light, constraint_cutoff
                )
            design_lines.append(f"距离约束模式 (cutoff={constraint_cutoff}Å):")
            design_lines.append(f"  面向表位的重链残基: {len(facing)} 个")
            if ab_light and ab_light.strip():
                design_lines.append(f"  面向表位的轻链残基: {len(facing_l)} 个")

            if not facing and not facing_l:
                return ("未找到面向表位的抗体残基 — 请检查距离阈值或表位/抗体结构是否正确",
                        "", "", None)

            # Build region spec from facing residues
            region_parts = []
            if facing:
                region_parts.append(tdh.residues_to_region_spec(ab_heavy, facing))
            if facing_l:
                region_parts.append(tdh.residues_to_region_spec(ab_light, facing_l))
            design_region = ' '.join(region_parts)
            design_lines.append(f"  设计区域: {design_region}")
            design_lines.append("")
        else:
            # Without constraint, use CDR defaults
            design_region = f"{ab_heavy}:95-102"  # CDR H3 range
            if ab_light and ab_light.strip():
                design_region += f" {ab_light}:89-97"  # CDR L3 range
            design_lines.append(f"非约束模式 — 默认CDR区域: {design_region}")
            design_lines.append("")

        # Run selected design tool
        results_list = []
        if design_tool == "BFN (抗体CDR设计)":
            from modules.bfn_loader import run_bfn_design

            context_chains = [
                chain for chain in complex_chains
                if chain not in {ab_heavy, ab_light}
            ]
            if ab_light and ab_light in complex_chains:
                context_chains.insert(0, ab_light)
            results_list = run_bfn_design(
                antibody_pdb,
                design_region,
                num_samples=int(bfn_samples),
                stochastic=bool(bfn_stochastic),
                context_chains=context_chains,
                antigen_chains=[target_chain],
                device=DEVICE,
            )
            text = "\n".join(
                f"#{index + 1}: {row['sequence']} | PPL={row['ppl']:.2f} | "
                f"ipTM={row['iptm']:.3f}"
                for index, row in enumerate(results_list)
            )
            fasta_str = "\n".join(
                f">BFN_target_sample_{index + 1}\n{row['sequence']}"
                for index, row in enumerate(results_list)
            )
        elif design_tool == "ProteinMPNN":
            ab_chains = ab_heavy
            if ab_light and ab_light.strip():
                ab_chains += " " + ab_light
            text, fasta_str, results_list = run_mpnn(antibody_pdb, ab_chains,
                                       int(mpnn_samples), mpnn_temp, int(mpnn_seed), mpnn_omit)
        elif design_tool == "ESM-IF":
            text, fasta_str, results_list = run_esmif(antibody_pdb, ab_heavy,
                                        float(esmif_temp), int(esmif_samples))
        else:
            return f"未知工具: {design_tool}", "", "", None

        design_lines.append(text)

        # Validation: contact analysis between designed antibody and target
        # 验证步骤基于"设计前"的复合物坐标：给出现有界面的接触/化学报告（非新序列的）
        try:
            contacts, ia, ib, summary = tdh.analyze_contacts(
                antibody_pdb, ab_heavy, target_chain, distance_cutoff=8.0
            )
            if contacts:
                metrics = tdh.score_interface_properties(
                    antibody_pdb, ab_heavy, target_chain, ia, ib
                )
                validation_text = tdh.format_contact_summary(
                    contacts, ia, ib, summary, ab_heavy, target_chain
                )
                validation_text += "\n\n" + tdh.format_interface_report(metrics, summary)
            else:
                validation_text = f"未检测到 {ab_heavy}-{target_chain} 之间的接触 (距离阈值 8Å)"
        except Exception as val_err:
            validation_text = f"验证跳过: {val_err}"

    except Exception as e:
        return _user_error("靶点设计错误", e), "", "", None

    results_df = build_results_dataframe(results_list)
    return '\n'.join(design_lines), fasta_str, validation_text, results_df
def run_design(pdb_path, tool,
               bfn_ab_heavy, bfn_ab_light, bfn_ab_samples, bfn_ab_stochastic, bfn_ab_eval,
               bfn_pro_region, bfn_pro_samples, bfn_pro_stochastic, bfn_pro_eval,
               mpnn_chains, mpnn_temp, mpnn_samples, mpnn_seed, mpnn_omit,
               esmif_chain, esmif_temp, esmif_samples):
    if not pdb_path or not os.path.exists(str(pdb_path)):
        return "请先上传 PDB 文件", None, None
    try:
        results_list = []
        if tool == "BFN (抗体CDR设计)":
            text, fasta_str, results_list = run_bfn_antibody(pdb_path, bfn_ab_heavy, bfn_ab_light,
                                    int(bfn_ab_samples), bool(bfn_ab_stochastic), bool(bfn_ab_eval))
        elif tool == "BFN (通用蛋白设计)":
            text, fasta_str, results_list = run_bfn_protein(pdb_path, bfn_pro_region,
                                   int(bfn_pro_samples), bool(bfn_pro_stochastic), bool(bfn_pro_eval))
        elif tool == "ProteinMPNN":
            text, fasta_str, results_list = run_mpnn(pdb_path, mpnn_chains, int(mpnn_samples), mpnn_temp, int(mpnn_seed), mpnn_omit)
        elif tool == "ESM-IF":
            text, fasta_str, results_list = run_esmif(pdb_path, esmif_chain, float(esmif_temp), int(esmif_samples))
        else:
            return f"未知工具: {tool}", None, None
    except Exception as e:
        return _user_error("运行错误", e), None, None

    # Write FASTA to temp file for download
    fasta_file = None
    if fasta_str:
        tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False,
                                          encoding='utf-8', prefix='design_')
        tmp.write(fasta_str)
        tmp.close()
        fasta_file = tmp.name

    df = build_results_dataframe(results_list)
    return text, fasta_file, df
def run_unified_pipeline(pdb_path, region_spec, num_samples, stochastic, enable_af2, af2_num_recycle, progress=None):
    # 四阶段统一管线：0 置信度预评估 -> 1 BFN 设计 -> 2 级联过滤 -> 3 (可选)AF2 验证重排；
    # 任何一阶段无幸存者都提前返回并附带已完成阶段的报告
    if not pdb_path or not os.path.exists(str(pdb_path)):
        return "Please upload a PDB file first", pd.DataFrame(), "Pipeline aborted"
    progress = progress or _noop_progress

    # Stage 0: Pre-design confidence evaluation
    progress(0.0, desc="Stage 0/4: BFN Pre-Design Confidence...")
    conf_text, conf_df = run_bfn_confidence_evaluation(pdb_path, region_spec)
    # Parse mean pLDDT from the report text
    # 从报告文本正则抽回均值：评估函数返回的是格式化文本而非结构化数值
    import re as _re
    pre_plddt_match = _re.search(r'pLDDT \(region mean\):\s+([\d.]+)', conf_text)
    pre_iptm_match = _re.search(r'ipTM \(global\):\s+([\d.]+)', conf_text)
    pre_plddt = float(pre_plddt_match.group(1)) if pre_plddt_match else None
    pre_iptm = float(pre_iptm_match.group(1)) if pre_iptm_match else None

    progress(0.15, desc="Stage 1/4: BFN Design...")
    text_design, fasta_str, results_list = run_bfn_protein(
        pdb_path, region_spec, int(num_samples), bool(stochastic), eval_mode=False)

    if not results_list:
        return text_design, pd.DataFrame(), fasta_str or "Design produced no results"

    progress(0.5, desc="Stage 2/4: Cascade Filter...")
    # Pass confidence thresholds from config
    # 级联阈值取自用户配置的分档中值（plddt_medium/iptm_medium），未配置时用默认
    cfg = load_app_config()
    thresholds = cfg.get('confidence', CONFIDENCE_DEFAULTS)
    filter_thresholds = {
        'plddt_min': thresholds.get('plddt_medium', 0.60),
        'iptm_min': thresholds.get('iptm_medium', 0.40),
        'ppl_max': 100.0,
        'entropy_max': 2.5,
    }
    filtered, filter_report = cf.apply_cascade(results_list, thresholds=filter_thresholds)
    if not filtered:
        df = build_results_dataframe(results_list)
        report = f"{'='*50}\nStage 0: Pre-Design Confidence\n{'='*50}\n{conf_text}\n\n{text_design}\n\n{'='*50}\nStage 2: Cascade Filter\n{'='*50}\n{filter_report}"
        return report, df, fasta_str or ""

    progress(0.7, desc="Stage 3/4: Optional AF2 Validation...")
    if enable_af2:
        top_n = min(5, len(filtered))
        top_sequences = [f['sequence'] for f in filtered[:top_n]]
        from af2_validator import validate_sequences
        try:
            af2_results = validate_sequences(top_sequences, output_dir='alphafold_results/pipeline',
                                             num_recycle=int(af2_num_recycle))
            progress(0.9, desc="AF2 validation complete, re-ranking...")
            from cascade_filter import apply_cascade_af2
            from webapp.state import cascade_settings
            wf_thresholds, wf_weights = cascade_settings('workflow')
            af2_filtered, af2_report = apply_cascade_af2(
                af2_results, thresholds=wf_thresholds, weights=wf_weights)
            if af2_filtered:
                df = build_results_dataframe(af2_filtered)
                report = f"{'='*50}\nStage 0: Pre-Design Confidence\n{'='*50}\n{conf_text}\n\n{text_design}\n\n{'='*50}\nStage 2: BFN Cascade Filter (PPL+entropy+pLDDT+ipTM)\n{'='*50}\n{filter_report}\n\n{'='*50}\nStage 3: AF2 Validation + Re-rank\n{'='*50}\n{af2_report}"
                return report, df, fasta_str or ""
        except Exception as e:
            filter_report += f"\n\nAF2 Validation failed: {e}"

    df = build_results_dataframe(filtered)
    report = f"{'='*50}\nStage 0: Pre-Design Confidence\n{'='*50}\n{conf_text}\n\n{text_design}\n\n{'='*50}\nStage 2: Cascade Filter (PPL+entropy+pLDDT+ipTM)\n{'='*50}\n{filter_report}"
    return report, df, fasta_str or ""
