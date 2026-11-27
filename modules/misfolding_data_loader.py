#!/usr/bin/env python
"""Data loader for misfolding disease targets.

Handles:
 - Downloading PDB structures from RCSB and EBI AlphaFold DB
 - Extracting structured regions from full-length proteins
 - Local caching and validation
 - Preparing target structures for the misfolding pipeline

Usage:
  from misfolding_data_loader import prepare_misfolding_target, fetch_alphafold_structure
"""

import sys
import os
import time
import json
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / 'data' / 'misfolding_targets'
# 2026-11-21 之前下载落在 modules/data/ 下，与项目的 data/misfolding_targets/
# 形成两套缓存。旧目录只读兼容：查得到就直接用，新下载一律写到统一目录。
LEGACY_DATA_DIR = MODULE_DIR / 'data' / 'misfolding_targets'
PROJECT_DIR = PROJECT_ROOT


def data_dir() -> Path:
    """Resolve the target structure directory.

    单一真相源：app_config.yaml → misfolding_disease.targets_dir（相对项目根），
    未配置时回落到项目根 data/misfolding_targets/。每次调用都重新解析，
    这样在 Web 设置里改配置后无需重启。
    """
    configured = None
    try:
        import yaml
        with open(PROJECT_ROOT / 'app_config.yaml', encoding='utf-8') as f:
            configured = ((yaml.safe_load(f) or {}).get('misfolding_disease') or {}).get(
                'targets_dir')
    except Exception:  # noqa: BLE001 - 配置缺失/损坏时用项目默认目录
        configured = None
    path = Path(configured).expanduser() if configured else DEFAULT_DATA_DIR
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def _cache_path() -> Path:
    return data_dir() / 'target_cache.json'


# 兼容旧代码里 `from misfolding_data_loader import DATA_DIR` 的用法；新代码请调 data_dir()
DATA_DIR = data_dir()
CACHE_FILE = _cache_path()


def _valid_structure(path: Path) -> bool:
    try:
        return path.exists() and path.stat().st_size > 1000
    except OSError:
        return False


def _find_cached_structure(pdb_id: str) -> Path | None:
    """Find an already-downloaded structure for ``pdb_id`` in either cache root."""
    if not pdb_id:
        return None
    for root in (data_dir(), LEGACY_DATA_DIR):
        for name in (f'{pdb_id}.pdb', f'{pdb_id.upper()}.pdb'):
            candidate = root / name
            if _valid_structure(candidate):
                return candidate
    return None


def _promote_to_data_dir(path: Path) -> Path:
    """Copy a legacy-cache file into the unified data dir so new runs converge on one store."""
    try:
        path = Path(path).resolve()
        target_dir = data_dir().resolve()
        if path.parent == target_dir:
            return path
        dest = target_dir / path.name
        if not _valid_structure(dest):
            import shutil
            shutil.copy2(path, dest)
        return dest if _valid_structure(dest) else path
    except OSError:
        return Path(path)


def _resolve_cached_path(raw: str) -> Path | None:
    """Resolve a cached path, tolerating moves between the two cache roots."""
    candidate = Path(raw).expanduser()
    if _valid_structure(candidate):
        return candidate
    for root in (data_dir(), LEGACY_DATA_DIR):
        sibling = root / candidate.name
        if _valid_structure(sibling):
            return sibling
    return None


def _load_cache():
    """Load the local target cache and self-heal moved/missing entries."""
    path = _cache_path()
    if not path.exists():
        return {}
    try:
        with open(path, 'r', encoding='utf-8-sig') as f:
            cache = json.load(f)
    except (json.JSONDecodeError, IOError):
        return {}
    if not isinstance(cache, dict):
        return {}

    changed = False
    for key, entry in list(cache.items()):
        if not isinstance(entry, dict):
            cache.pop(key, None)
            changed = True
            continue
        repaired = _resolve_cached_path(entry.get('pdb_path') or '')
        if repaired is None:
            repaired = _find_cached_structure(entry.get('pdb_id') or '')
        if repaired is None:
            cache.pop(key, None)  # 文件已不存在，下次重新下载
            changed = True
        elif str(repaired) != entry.get('pdb_path'):
            entry['pdb_path'] = str(repaired)
            changed = True
    if changed:
        _save_cache(cache)
    return cache


def _save_cache(cache):
    """Save the local target cache."""
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cache, f, indent=2, default=str)
    tmp.replace(path)


def fetch_alphafold_structure(uniprot_id, output_dir=None, version=4):
    """Download AF2-predicted PDB from EBI AlphaFold DB.

    Args:
        uniprot_id: UniProt accession (e.g. 'P05067')
        output_dir: output directory (defaults to data/misfolding_targets/)
        version: AFDB version (4 or 6)

    Returns:
        Path to downloaded PDB file, or None on failure.
    """
    if output_dir is None:
        output_dir = data_dir()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdb_name = f'AF-{uniprot_id}-F1-model_v{version}.pdb'
    pdb_path = output_dir / pdb_name

    if _valid_structure(pdb_path):
        # 文件大于 1KB 视为有效缓存（避免半截下载被当作成功）
        return pdb_path
    for root in (data_dir(), LEGACY_DATA_DIR):
        cached = root / pdb_name
        if _valid_structure(cached):
            return cached

    url = f'https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v{version}.pdb'
    try:
        urllib.request.urlretrieve(url, str(pdb_path))
        size = pdb_path.stat().st_size
        if size < 1000:
            pdb_path.unlink()
            return None
        return pdb_path
    except Exception:
        # Try v4 fallback
        # 指定版本不可得时回退到 v4（AFDB 的长期稳定版本）
        if version != 4:
            return fetch_alphafold_structure(uniprot_id, output_dir, version=4)
        return None


def fetch_rcsb_structure(pdb_id, output_dir=None):
    """Download experimental PDB structure from RCSB.

    Args:
        pdb_id: PDB identifier (e.g. '2NAO')
        output_dir: output directory

    Returns:
        Path to downloaded PDB file, or None on failure.
    """
    if output_dir is None:
        output_dir = data_dir()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdb_name = f'{pdb_id}.pdb'
    pdb_path = output_dir / pdb_name

    if _valid_structure(pdb_path):
        return pdb_path

    # 项目 data/ 或旧 modules/data/ 里已有同一结构时直接复用，避免重复下载
    cached = _find_cached_structure(pdb_id)
    if cached is not None:
        return cached

    url = f'https://files.rcsb.org/download/{pdb_id}.pdb'
    try:
        urllib.request.urlretrieve(url, str(pdb_path))
        size = pdb_path.stat().st_size
        if size < 1000:
            pdb_path.unlink()
            return None
        return pdb_path
    except Exception:
        return None


def is_nmr_structure(pdb_path):
    """Check if a PDB file is an NMR ensemble (multiple MODEL records)."""
    try:
        with open(pdb_path, 'r') as f:
            model_count = 0
            for line in f:
                if line.startswith('MODEL '):
                    model_count += 1
                    if model_count > 1:
                        return True
                if model_count > 1:
                    break
            return False
    except (IOError, OSError):
        return False


def extract_first_model_from_nmr(pdb_path, output_path=None):
    """Extract the first model from an NMR ensemble PDB, writing a single-model PDB.

    Returns the path to the extracted file.
    """
    if output_path is None:
        p = Path(pdb_path)
        output_path = p.parent / f'{p.stem}_model1.pdb'

    with open(pdb_path, 'r') as fin, open(output_path, 'w') as fout:
        in_model = False
        for line in fin:
            if line.startswith('MODEL '):
                model_num = int(line.split()[1])
                if model_num == 1:
                    in_model = True
                else:
                    break
            elif line.startswith('ENDMDL'):
                in_model = False
                break
            elif in_model:
                fout.write(line)
    return output_path


def extract_region_from_pdb(pdb_path, chain_id, start_res, end_res, output_path):
    """Extract a residue range from a PDB file into a new PDB file.

    Uses only ATOM/HETATM records matching the chain and residue range.
    Keeps MODEL/ENDMDL records for multi-model files.
    """
    from pathlib import Path
    output_path = Path(output_path)

    with open(pdb_path, 'r') as fin, open(output_path, 'w') as fout:
        in_region = False
        for line in fin:
            if not (line.startswith('ATOM') or line.startswith('HETATM')):
                fout.write(line)
                continue
            try:
                line_chain = line[21].strip()
                resseq = int(line[22:26].strip())
            except (ValueError, IndexError):
                continue
            if line_chain == chain_id and start_res <= resseq <= end_res:
                fout.write(line)

    return output_path


def prepare_misfolding_target(disease_key, target_data, conformation_key=None):
    """Download and prepare a misfolding disease target for antibody design.

    Args:
        disease_key: key in MISFOLDING_TARGETS
        target_data: the target dict from misfolding_knowledge_base
        conformation_key: optional specific conformation key (defaults to first)

    Returns:
        dict with keys:
            - pdb_path: Path to local cleaned PDB file
            - chain_id: Chain to use
            - target_name: Human-readable name
            - idp_warning: warning string or None
            - design_note: design guidance
            - resolution: structure resolution
            - success: bool
            - error: error message if failed
    """
    cache = _load_cache()
    cache_key = f'{disease_key}_{conformation_key or "default"}'

    # Check cache first (valid for 7 days)
    # 命中缓存且文件仍存在即直接返回，避免重复下载；
    # 缓存内容与知识库的警告/设计建议取并集（警告始终来自知识库最新值）
    if cache_key in cache:
        entry = cache[cache_key]
        pdb_path = _resolve_cached_path(entry.get('pdb_path') or '')
        if pdb_path is not None:
            return {
                'pdb_path': str(pdb_path),
                'chain_id': entry.get('chain_id', 'A'),
                'target_name': target_data.get('disease_cn', disease_key),
                'idp_warning': target_data.get('idp_warning'),
                'design_note': target_data.get('design_note', ''),
                'resolution': entry.get('resolution', 'unknown'),
                'success': True,
                'error': None,
            }

    # Determine which conformation to use
    confs = target_data.get('conformations', {})
    if not confs:
        return {
            'pdb_path': None, 'chain_id': None,
            'target_name': target_data.get('disease_cn', disease_key),
            'idp_warning': None, 'design_note': '', 'resolution': None,
            'success': False, 'error': 'No conformations defined for this target.',
        }

    if conformation_key is None:
        conformation_key = list(confs.keys())[0]

    conf = confs.get(conformation_key)
    if conf is None:
        return {
            'pdb_path': None, 'chain_id': None,
            'target_name': target_data.get('disease_cn', disease_key),
            'idp_warning': None, 'design_note': '', 'resolution': None,
            'success': False,
            'error': f'Conformation "{conformation_key}" not found.',
        }

    pdb_id = conf['pdb_id']
    chain = conf.get('chain', 'A')
    region = conf.get('region')  # (start, end) or None
    resolution = conf.get('resolution', 'unknown')

    # Download PDB
    # 优先 RCSB 实验结构；失败时回退到 AlphaFold DB 预测结构（按 UniProt ID）
    pdb_path = fetch_rcsb_structure(pdb_id)
    if pdb_path is None:
        # Try AlphaFold DB as fallback
        uniprot = target_data.get('uniprot_id')
        if uniprot:
            pdb_path = fetch_alphafold_structure(uniprot)
        if pdb_path is None:
            return {
                'pdb_path': None, 'chain_id': chain,
                'target_name': target_data.get('disease_cn', disease_key),
                'idp_warning': None, 'design_note': '', 'resolution': resolution,
                'success': False,
                'error': f'Failed to download PDB {pdb_id} from RCSB.',
            }

    # Handle NMR ensembles
    if is_nmr_structure(pdb_path):
        pdb_path = extract_first_model_from_nmr(pdb_path)

    # Extract structured region if specified
    if region is not None:
        # 截取产物统一落到 data_dir()，即使源文件来自旧 modules/data/ 缓存
        extracted_path = (
            data_dir() / f'{Path(pdb_path).stem}_{chain}_{region[0]}-{region[1]}.pdb'
        )
        if not _valid_structure(extracted_path):
            extract_region_from_pdb(pdb_path, chain, region[0], region[1],
                                    extracted_path)
        pdb_path = extracted_path

    pdb_path = _promote_to_data_dir(Path(pdb_path))

    # Update cache
    cache[cache_key] = {
        'pdb_path': str(pdb_path),
        'chain_id': chain,
        'disease_key': disease_key,
        'conformation_key': conformation_key,
        'pdb_id': pdb_id,
        'resolution': resolution,
        'timestamp': time.time(),
    }
    _save_cache(cache)

    return {
        'pdb_path': str(pdb_path),
        'chain_id': chain,
        'target_name': target_data.get('disease_cn', disease_key),
        'idp_warning': target_data.get('idp_warning'),
        'design_note': target_data.get('design_note', ''),
        'resolution': resolution,
        'success': True,
        'error': None,
    }


def batch_prepare_all_targets(targets_dict, max_per_disease=3):
    """Pre-download all target structures. Call once offline.

    Args:
        targets_dict: MISFOLDING_TARGETS dict from misfolding_knowledge_base
        max_per_disease: max conformations per target

    Returns:
        dict of {disease_key: [result_dict, ...]}
    """
    results = {}
    for key, target in targets_dict.items():
        results[key] = []
        confs = list(target.get('conformations', {}).keys())[:max_per_disease]
        for conf_key in confs:
            result = prepare_misfolding_target(key, target, conf_key)
            results[key].append(result)
            if result['success']:
                print(f'  [{key}/{conf_key}] OK: {result["pdb_path"]}')
            else:
                print(f'  [{key}/{conf_key}] FAIL: {result["error"]}')
            # 0.3s 间隔：对下载源限速，避免触发 RCSB 的访问限制
            time.sleep(0.3)
    return results
