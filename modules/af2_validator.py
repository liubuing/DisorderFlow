

#!/usr/bin/env python
"""AF2 batch validator for protein sequence design results.

Runs ColabFold on each designed sequence independently and returns
structured confidence scores (pLDDT, pTM, ipTM, PAE) for downstream
cascade filtering and iterative refinement.
"""

import os, json, subprocess
from pathlib import Path
from typing import List, Dict, Optional, Callable


PROJECT_DIR = Path(__file__).resolve().parent.parent

from modules.runtime_environment import build_colabfold_command, colabfold_environment


def _load_af_config():
    """Load AF2 configuration from app_config.yaml."""
    config_path = PROJECT_DIR / 'app_config.yaml'
    if config_path.exists():
        import yaml
        with open(config_path, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        return cfg.get('alphafold', {})
    return {}


def validate_sequences(
    sequences: List[str],
    antigen_sequences=None,
    output_dir: Optional[str] = None,
    model_type: str = 'auto',
    num_recycle: int = 1,
    stop_at_score: int = 85,
    timeout: int = 3600,
    progress_cb: Optional[Callable] = None,
    msa_mode: Optional[str] = None,
) -> List[Dict]:
    """Run ColabFold prediction on each sequence, return structured results.

    Args:
        sequences: list of binder/protein amino acid sequences to validate
        antigen_sequences: optional antigen sequence or one antigen per design.
            When provided, ColabFold receives ``binder:antigen`` and ipTM is a
            valid interface metric. Without it this is monomer-fold validation.
        output_dir: base directory for AF2 outputs (default: alphafold_results/af2_validate/)
        model_type: ColabFold model type (auto, alphafold2_ptm, alphafold2_multimer_v3)
        num_recycle: AF2 recycling steps
        stop_at_score: early stop if pLDDT exceeds this value (0-100)
        timeout: per-sequence timeout in seconds
        progress_cb: optional callback(seq_idx, total, status) for progress reporting
        msa_mode: optional ``--msa-mode`` override (e.g. 'single_sequence').
            设计序列验证不需要 MSA（新序列几乎无同源），固定 single_sequence
            可让验证在 WSL 无外网的环境下离线运行；缺省保持原有 MSA 行为，
            不影响历史脚本可比性。

    Returns:
        list of dicts: [{sequence, plddt, ptm, iptm, max_pae, pdb_path, success, error?}, ...]
    """
    af_cfg = _load_af_config()
    af2_runtime = af_cfg.get('af2', {})

    # 输出目录缺省落在项目根的 alphafold_results/ 下；exist_ok 兼容并发调用
    base_dir = Path(output_dir or af_cfg.get('output_dir', 'alphafold_results'))
    base_dir.mkdir(exist_ok=True)

    # 抗原序列规格化：None => 单链折叠验证；str => 广播到每条序列；
    # list => 必须与 sequences 一一对应
    if antigen_sequences is None:
        antigens = [None] * len(sequences)
    elif isinstance(antigen_sequences, str):
        antigens = [antigen_sequences] * len(sequences)
    else:
        antigens = list(antigen_sequences)
        if len(antigens) != len(sequences):
            raise ValueError("antigen_sequences must be one sequence or match sequences length")

    results = []
    n_total = len(sequences)

    for idx, (seq, antigen_seq) in enumerate(zip(sequences, antigens)):
        # 目录名带 hash 后缀，避免同序列重复预测时互相覆盖
        seq_name = f'af2_val_{idx}_{hash(seq) % 100000:05d}'
        result_dir = base_dir / seq_name

        if progress_cb:
            progress_cb(idx, n_total, f'AF2 预测 {idx+1}/{n_total}...')

        # Build FASTA
        fasta_path = base_dir / f'{seq_name}.fasta'
        prediction_sequence = f'{seq}:{antigen_seq}' if antigen_seq else seq
        safe_text = f'>design_{idx}\n{prediction_sequence}'
        with open(fasta_path, 'w', encoding='ascii') as f:
            f.write(safe_text)

        # Build ColabFold command
        # 提供抗原时 model_type=auto 解析为 Multimer（才能算有意义的 ipTM）；
        # binder:antigen 用冒号分隔成一条 FASTA 记录的两条链
        arguments = [
            '--num-models', '1',
            '--num-recycle', str(num_recycle),
            '--stop-at-score', str(stop_at_score),
            '--model-type', ('alphafold2_multimer_v3'
                             if antigen_seq and model_type == 'auto' else model_type),
            '--rank', 'auto',
        ]
        if msa_mode:
            arguments.extend(['--msa-mode', str(msa_mode)])
        cmd = build_colabfold_command(
            af2_runtime, PROJECT_DIR, fasta_path, result_dir, arguments)

        try:
            env = colabfold_environment(af2_runtime, PROJECT_DIR)
            # wsl.exe 会先输出本地化的代理提示（非 UTF-8 字节），必须容错解码，
            # 否则读取线程抛 UnicodeDecodeError、communicate 返回 None
            r = subprocess.run(cmd, capture_output=True, text=True,
                              encoding='utf-8', errors='replace',
                              timeout=timeout, cwd=str(PROJECT_DIR), env=env)

            if r.returncode != 0:
                results.append({'sequence': seq, 'success': False,
                               'error': f'exit code {r.returncode}', 'stderr': r.stderr[-500:]})
                continue

            # Find PDB
            # 优先取 ColabFold 排名第一的模型（rank_001），找不到再退回目录里任意 PDB
            pdb_files = sorted(result_dir.glob('*_rank_001_*.pdb'))
            if not pdb_files:
                pdb_files = sorted(result_dir.glob('*.pdb'))
            pdb_path = str(pdb_files[0]) if pdb_files else None

            # Parse scores JSON
            scores_json = sorted(result_dir.glob('*_scores_rank_001_*.json'))
            if scores_json:
                with open(scores_json[0]) as sf:
                    scores = json.load(sf)
                plddt_array = scores.get('plddt', [0])
                # pLDDT 数组取整体均值作为该设计的单一置信度分数
                mean_plddt = sum(plddt_array) / max(len(plddt_array), 1)
                ptm = scores.get('ptm', 0.0)
                iptm = scores.get('iptm')
                max_pae = scores.get('max_pae', 999.0)
                # ipTM 只在复合物模式下有效；单链模式下置 None 防止误读

                results.append({
                    'sequence': seq,
                    'success': True,
                    'plddt': mean_plddt,
                    'ptm': ptm,
                    'iptm': iptm if antigen_seq and iptm is not None else None,
                    'validation_mode': 'complex' if antigen_seq else 'monomer',
                    'antigen_sequence': antigen_seq,
                    'max_pae': max_pae,
                    'pdb_path': pdb_path,
                    'result_dir': str(result_dir),
                })
            else:
                results.append({'sequence': seq, 'success': True,
                               'plddt': 0.0, 'ptm': 0.0, 'max_pae': 999.0,
                               'iptm': None,
                               'validation_mode': 'complex' if antigen_seq else 'monomer',
                               'pdb_path': pdb_path, 'warning': 'no scores JSON found'})

        except subprocess.TimeoutExpired:
            results.append({'sequence': seq, 'success': False, 'error': 'timeout'})
        except Exception as e:
            results.append({'sequence': seq, 'success': False, 'error': str(e)})

        # Cleanup temp FASTA
        try:
            os.unlink(fasta_path)
        except Exception:
            pass

    if progress_cb:
        progress_cb(n_total, n_total, 'AF2 验证完成')

    return results


def validate_single(sequence: str, output_name: str = 'af2_single',
                    antigen_sequence: Optional[str] = None,
                    model_type: str = 'auto', **kwargs) -> Optional[Dict]:
    """Convenience: validate a single sequence. Returns result dict or None."""
    results = validate_sequences([sequence], antigen_sequences=antigen_sequence,
                                 output_dir=f'alphafold_results/{output_name}',
                                 model_type=model_type, **kwargs)
    return results[0] if results else None


def extract_confidence_from_af2_results(af2_results: List[Dict]) -> List[Dict]:
    """Convert AF2 validation results into cascade-filter-compatible format.

    Maps AF2 pLDDT → plddt, AF2 pTM → ptm, AF2 ipTM → iptm,
    keeps the original sequence and PDB path.
    """
    out = []
    for r in af2_results:
        if r.get('success'):
            entry = {
                'sequence': r['sequence'],
                'plddt': r.get('plddt', 0.0),
                'iptm': r.get('iptm'),
                'ptm': r.get('ptm', 0.0),
                'validation_mode': r.get('validation_mode', 'monomer'),
                'max_pae': r.get('max_pae', 999.0),
                'pdb_path': r.get('pdb_path'),
                '_af2_raw': r,
            }
            out.append(entry)
    return out
