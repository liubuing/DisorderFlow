"""Diagnostic: geometry sensitivity of the CR9114 null result.

Variants: {4FQI, 4FQY} x CA cutoffs {8, 10, 12} A. Training and query
geometry are recomputed consistently per variant (same cutoff on both sides).
The frozen 8 A / 4FQI analysis is not modified; this file is
classification: diagnostic_not_confirmatory.
"""
import hashlib
import json
import math
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.target_conditioned_ranker import fit_fixed
from modules.h3_interface_contacts import AA3_TO_1
from scripts import evaluate_target_conditioned_ranker_v1 as v1
from scripts.evaluate_target_conditioned_contact_control_v1 import partner_blind
from scripts.evaluate_target_conditioned_abeta_spr_v1 import h3_from_heavy

POOL = ROOT/'data/cr9114_teo2023_v1/pool.json'
MANIFEST = ROOT/'data/abbibench_structural_audit_v1/structural_manifest.json'
FQY_SOURCES = (
    ROOT/'teo2023_data/4FQY.pdb',
    Path(tempfile.gettempdir())/'teo2023_data/4FQY.pdb',
    Path.home()/'AppData/Local/Temp/teo2023_data/4FQY.pdb',
)
FQY_DST = ROOT/'data/cr9114_teo2023_v1/4FQY.pdb'
FQY_SHA256 = 'acc2e9217e32195200dde672f8ebe8c5ae6d7b8f41abf9bebf86268acacf4c44'
FQY_URL = 'https://files.rcsb.org/download/4FQY.pdb'
OUT = ROOT/'results/target_conditioned_cr9114_v1'
ARMS = ('composition', 'partner_blind', 'typed_contacts')
AA = 'ACDEFGHIKLMNPQRSTVWY'
CUTOFFS = (8.0, 10.0, 12.0)


def onehot(seq):
    if not seq or set(seq)-set(AA):
        raise ValueError('standard 20-AA sequence expected')
    return np.eye(20)[[AA.index(a) for a in seq]]


def features_cutoff(h3, antigen, distances, cutoff):
    """Module-equivalent feature construction with a configurable CA cutoff."""
    h, a = onehot(h3), onehot(antigen)
    d = np.asarray(distances, dtype=float)
    if d.shape != (len(h3), len(antigen)) or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError('invalid distance matrix')
    weights = (d < cutoff).astype(float)
    if weights.sum() == 0:
        raise ValueError('no contacts below cutoff')
    pair = (h.T @ weights @ a/weights.sum()).ravel()
    bins = np.minimum(np.arange(len(h3))*3//len(h3), 2)
    position = np.concatenate([h[bins == b].sum(0)/len(h3) for b in range(3)])
    comp = h.mean(0)
    return {'composition': comp, 'composition_contact': np.r_[comp, pair]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_fqy_structure(destination=FQY_DST, local_sources=None):
    """Use the pinned copy, then teo2023_data, then RCSB; verify before writing.

    Existing pinned data is never replaced on a mismatch. A failed download
    leaves no partial destination. This function does not evaluate any model.
    """
    destination = Path(destination)
    if destination.exists():
        if digest(destination) != FQY_SHA256:
            raise ValueError('Pinned 4FQY checksum mismatch')
        return destination
    sources = FQY_SOURCES if local_sources is None else local_sources
    source = next((Path(p) for p in sources if Path(p).is_file()), None)
    if source is not None:
        data = source.read_bytes()
    else:
        request = urllib.request.Request(FQY_URL, headers={'User-Agent': 'DisorderFlow-structure-audit'})
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read(10_000_001)
    if hashlib.sha256(data).hexdigest() != FQY_SHA256:
        raise ValueError('4FQY source checksum mismatch; pinned destination was not written')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination


def ca_distances(model, heavy_chain, antigen_chains, h3_expected):
    hres = [r for r in model[heavy_chain] if r.resname in AA3_TO_1 and 'CA' in r]
    hseq = ''.join(AA3_TO_1[r.resname] for r in hres)
    h3, start = h3_from_heavy(hseq)
    if h3 != h3_expected:
        raise ValueError(f'H3 mismatch: {h3} vs {h3_expected}')
    ares = []
    for cid in antigen_chains:
        ares += [r for r in model[cid] if r.resname in AA3_TO_1 and 'CA' in r]
    hcoords = np.array([hres[start+k]['CA'].coord for k in range(len(h3))], float)
    acoords = np.array([r['CA'].coord for r in ares], float)
    return np.linalg.norm(hcoords[:, None]-acoords[None, :], axis=-1), ''.join(AA3_TO_1[r.resname] for r in ares)


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    pool = json.loads(POOL.read_text())
    variants = pool['variants']
    n = len(variants)
    k = math.ceil(n*0.2)
    y = np.array([v['endpoint'] for v in variants])
    is_parent = np.array([v['class'] in ('CR9114 mutant', 'WT') for v in variants])
    idx207 = [i for i, v in enumerate(variants) if v['class'] in ('CR9114 mutant', 'WT')]
    y207 = y[idx207]
    k207 = math.ceil(0.2*len(idx207))
    wt_index = [i for i, v in enumerate(variants) if v['class'] == 'WT'][0]
    mut_index = [i for i, v in enumerate(variants) if v['class'] == 'CR9114 mutant']

    cohort = json.loads(v1.SOURCE.read_text())
    rows = cohort['eligible']
    structures = cohort['structures']
    dmap = {f: v1.geometry(info) for f, info in structures.items()}
    agmap = {f: structures[f]['antigen_sequence'] for f in structures}
    labels = np.array([r['endpoint'] for r in rows])

    manifest = json.loads(MANIFEST.read_text())
    rec = [r for r in manifest['records'] if '4fqi' in r['file'].lower()][0]
    h3 = rec['cdr_h3_sequence']
    d_4fqi = v1.geometry(rec)
    ag_4fqi = ''.join(rec['sequences'][c] for c in rec['antigen_chains'])

    ensure_fqy_structure()
    model = next(PDBParser(QUIET=True).get_structure('4FQY', FQY_DST).get_models())
    d_4fqy, ag_4fqy = ca_distances(model, 'H', ['A', 'B'], h3)

    variants_geom = {
        '4FQI_8A': (d_4fqi, ag_4fqi, 8.0),
        '4FQI_10A': (d_4fqi, ag_4fqi, 10.0),
        '4FQI_12A': (d_4fqi, ag_4fqi, 12.0),
        '4FQY_8A': (d_4fqy, ag_4fqy, 8.0),
        '4FQY_10A': (d_4fqy, ag_4fqy, 10.0),
        '4FQY_12A': (d_4fqy, ag_4fqy, 12.0),
    }

    results = {}
    for name, (dq, agq, cutoff) in variants_geom.items():
        W = (dq < cutoff)
        edges, positions = int(W.sum()), [int(i) for i in range(len(h3)) if W[i].any()]
        avec = [features_cutoff(r['h3_sequence'], agmap[r['family']], dmap[r['family']], cutoff)['composition_contact']
                for r in rows]
        train = {'composition': np.stack([a[:20] for a in avec]),
                 'partner_blind': np.stack([partner_blind(a) for a in avec]),
                 'typed_contacts': np.stack(avec)}
        qvec = [features_cutoff(v['sequence'], agq, dq, cutoff)['composition_contact'] for v in variants]
        Xq = {'composition': np.stack([x[:20] for x in qvec]),
              'partner_blind': np.stack([partner_blind(x) for x in qvec]),
              'typed_contacts': np.stack(qvec)}
        arms = {}
        for arm in ARMS:
            pred = fit_fixed(train[arm], labels).predict(Xq[arm])
            p207 = pred[idx207]
            pd = pred[mut_index]-pred[wt_index]
            md = y[mut_index]-y[wt_index]
            arms[arm] = {
                'recall_at_k': float(v1.weights_top(y, k) @ v1.weights_top(pred, k)/k),
                'within_207_spearman': float(spearmanr(y207, p207).statistic) if np.ptp(p207) else None,
                'within_207_recall_at_k': float(v1.weights_top(y207, k207) @ v1.weights_top(p207, k207)/k207),
                'delta_direction_agreement': float((np.sign(pd) == np.sign(md)).mean()),
            }
        results[name] = {'cutoff_A': cutoff, 'contact_edges': edges,
                         'contacting_h3_positions': positions, 'arms': arms}

    # frozen-run reproduction check at 4FQI/8A
    frozen = {'composition': 0.0, 'partner_blind': 2/88, 'typed_contacts': 6/88}
    check = {arm: abs(results['4FQI_8A']['arms'][arm]['recall_at_k']-frozen[arm]) < 1e-9 for arm in ARMS}

    payload = {
        'classification': 'diagnostic_not_confirmatory',
        'purpose': 'is the contact-arm null caused by degenerate 4FQI/8A geometry?',
        'frozen_reference': {'4FQI_8A_recalls': frozen, 'reproduced': check},
        'variants': results,
        'notes': [
            'training and query geometry recomputed consistently per variant',
            'composition arm is geometry-independent; included for completeness',
            'chance recall 88/437 = 0.2014; class baseline 85/207 = 0.4106',
        ],
        'input_digests': {'pool': digest(POOL), 'fqy': digest(FQY_DST),
                          'module': digest(ROOT/'modules/target_conditioned_ranker.py'),
                          'v1_script': digest(v1.__file__)},
        'deployment': 'research only',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'geometry_sensitivity_v1.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    print('frozen reproduction check:', check)
    print('%-10s edges pos            %s' % ('variant', '  '.join('%-9s' % a[:9] for a in ARMS)))
    for name, r in results.items():
        row = '  '.join('%9.4f' % r['arms'][a]['recall_at_k'] for a in ARMS)
        print('%-10s %5d %-14s %s' % (name, r['contact_edges'], str(r['contacting_h3_positions']), row))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-structure-only', action='store_true',
                        help='verify/acquire 4FQY without fitting models or rewriting results')
    args = parser.parse_args()
    if args.prepare_structure_only:
        print(ensure_fqy_structure())
        print(FQY_SHA256)
    else:
        main()
