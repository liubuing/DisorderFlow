"""Frozen one-shot evaluation on the CR9114 CDR-H3 pool (prereg 2026-11-19).

Runs exactly per docs/CR9114_H3_PANEL_PREREG_V1.md:
- pool: data/cr9114_teo2023_v1/pool.json (437 variants, k=88)
- geometry: audited 4FQI (ABB006) through the frozen v1.geometry path
- arms: composition / partner_blind / typed_contacts trained on all 508 AAYL rows
- controls: random (88/437) and class baseline (parent+mutant preference, 85/207)
- primary: recall@88 with 10,000-resample variant-level bootstrap CIs
- secondary: within-207 Spearman and recall@42; paired-delta check on the 206
  single mutants versus WT; descriptive express-quartile stratification
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.target_conditioned_ranker import features, fit_fixed
from scripts import evaluate_target_conditioned_ranker_v1 as v1
from scripts.evaluate_target_conditioned_contact_control_v1 import partner_blind

POOL = ROOT/'data/cr9114_teo2023_v1/pool.json'
MANIFEST = ROOT/'data/abbibench_structural_audit_v1/structural_manifest.json'
OUT = ROOT/'results/target_conditioned_cr9114_v1'
ARMS = ('composition', 'partner_blind', 'typed_contacts')
N_BOOT = 10000
SEED = 20261119
PARENT_CLASSES = ('CR9114 mutant', 'WT')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recall_at(y, pred, k):
    return float(v1.weights_top(y, k) @ v1.weights_top(pred, k)/k)


def rho(y, pred):
    if len(y) < 3 or np.ptp(pred) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(y, pred).statistic)


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    pool = json.loads(POOL.read_text())
    variants = pool['variants']
    n = len(variants)
    k = math.ceil(n*0.2)
    y = np.array([v['endpoint'] for v in variants])
    is_parent = np.array([v['class'] in PARENT_CLASSES for v in variants])

    manifest = json.loads(MANIFEST.read_text())
    rec = [r for r in manifest['records'] if '4fqi' in r['file'].lower()][0]
    distances = v1.geometry(rec)
    antigen = ''.join(rec['sequences'][c] for c in rec['antigen_chains'])
    vec = [features(v['sequence'], antigen, distances)['composition_contact'] for v in variants]
    X = {'composition': np.stack([x[:20] for x in vec]),
         'partner_blind': np.stack([partner_blind(x) for x in vec]),
         'typed_contacts': np.stack(vec)}

    cohort = json.loads(v1.SOURCE.read_text())
    rows = cohort['eligible']
    structures = cohort['structures']
    dmap = {f: v1.geometry(info) for f, info in structures.items()}
    avec = [v1.features(r['h3_sequence'], structures[r['family']]['antigen_sequence'],
                        dmap[r['family']])['composition_contact'] for r in rows]
    labels = np.array([r['endpoint'] for r in rows])
    train = {'composition': np.stack([a[:20] for a in avec]),
             'partner_blind': np.stack([partner_blind(a) for a in avec]),
             'typed_contacts': np.stack(avec)}
    preds = {arm: fit_fixed(train[arm], labels).predict(X[arm]) for arm in ARMS}
    preds['class_baseline'] = is_parent.astype(float)

    # ---- primary metrics ----
    primary = {}
    for name, p in preds.items():
        primary[name] = {'recall_at_k': recall_at(y, p, k), 'spearman_full': rho(y, p)}

    rng = np.random.default_rng(SEED)
    boot = {name: np.empty(N_BOOT) for name in preds}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        for name, p in preds.items():
            boot[name][b] = recall_at(yy, p[idx], k)
    ci = {name: [float(np.percentile(boot[name], 2.5)), float(np.percentile(boot[name], 97.5))]
          for name in preds}
    gains = {}
    for arm in ARMS:
        g_class = boot[arm]-boot['class_baseline']
        gains[arm] = {
            'vs_class_baseline': {'point': primary[arm]['recall_at_k']-primary['class_baseline']['recall_at_k'],
                                  'ci95': [float(np.percentile(g_class, 2.5)), float(np.percentile(g_class, 97.5))]},
            'vs_random': {'point': primary[arm]['recall_at_k']-k/n,
                          'ci95': [float(np.percentile(boot[arm]-k/n, 2.5)),
                                   float(np.percentile(boot[arm]-k/n, 97.5))]},
        }

    # ---- within-207 ranking ----
    idx207 = [i for i, v in enumerate(variants) if v['class'] in PARENT_CLASSES]
    y207 = y[idx207]
    k207 = math.ceil(0.2*len(idx207))
    within = {}
    for arm in ARMS:
        p207 = preds[arm][idx207]
        within[arm] = {'n': len(idx207), 'k': k207, 'spearman': rho(y207, p207),
                       'recall_at_k': recall_at(y207, p207, k207)}

    # ---- paired delta on the 206 single mutants ----
    wt_index = [i for i, v in enumerate(variants) if v['class'] == 'WT'][0]
    mut_index = [i for i, v in enumerate(variants) if v['class'] == 'CR9114 mutant']
    delta = {}
    for arm in ARMS:
        pd = preds[arm][mut_index]-preds[arm][wt_index]
        md = y[mut_index]-y[wt_index]
        signs = np.sign(pd) == np.sign(md)
        delta[arm] = {'n': len(mut_index), 'spearman': rho(md, pd),
                      'directional_agreement': float(signs.mean())}

    # ---- descriptive express quartiles ----
    express = np.array([v['express_score'] if v['express_score'] is not None else np.nan for v in variants])
    quart = {}
    if np.isfinite(express).any():
        qs = np.nanpercentile(express, [25, 50, 75])
        bins = np.digitize(express, qs)
        quart = {str(b): {arm: rho(y[bins == b], preds[arm][bins == b]) for arm in ARMS}
                 for b in sorted(set(bins))}

    top_mask = np.zeros(n, dtype=bool)
    top_mask[np.argsort(-y)[:k]] = True
    payload = {
        'classification': 'frozen_preregistered_evaluation_one_shot',
        'prereg': 'docs/CR9114_H3_PANEL_PREREG_V1.md',
        'counts': {'n': n, 'k': k, 'parent_mutants': len(idx207),
                   'parent_in_true_top': int((is_parent & top_mask).sum())},
        'primary': primary,
        'bootstrap_ci95': ci,
        'gains': gains,
        'within_207': within,
        'paired_delta_206': delta,
        'express_quartile_spearman': quart,
        'random_expected_recall': k/n,
        'limitations': [
            'single antigen family (H5 HA structure approximates the mini-HA assay)',
            'germline-heavy-backbone library measured against somatic CR9114 structure',
            'Tite-Seq apparent KD; replicate correlation 0.71; documented false positives at the strong end',
            'post hoc filtering already applied by the authors (2,162 of 3,606)',
        ],
        'input_digests': {
            'pool': digest(POOL), 'cohort': digest(v1.SOURCE),
            'manifest': digest(MANIFEST),
            'module': digest(ROOT/'modules/target_conditioned_ranker.py'),
            'v1_script': digest(v1.__file__),
            'control_script': digest(ROOT/'scripts/evaluate_target_conditioned_contact_control_v1.py'),
        },
        'deployment': 'research only; app and checkpoints unchanged',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'evaluation.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')

    print('n=%d k=%d | class baseline recall=%.4f | random=%.4f'
          % (n, k, primary['class_baseline']['recall_at_k'], k/n))
    print('%-15s %-9s %-16s %-26s %-26s' % ('arm', 'recall', 'ci95', 'gain_vs_class [ci]', 'gain_vs_random [ci]'))
    for arm in ARMS:
        p = primary[arm]
        g = gains[arm]
        print('%-15s %.4f    [%.3f, %.3f]     %+.4f [%+.3f, %+.3f]      %+.4f [%+.3f, %+.3f]'
              % (arm, p['recall_at_k'], ci[arm][0], ci[arm][1],
                 g['vs_class_baseline']['point'], g['vs_class_baseline']['ci95'][0], g['vs_class_baseline']['ci95'][1],
                 g['vs_random']['point'], g['vs_random']['ci95'][0], g['vs_random']['ci95'][1]))
    print('\nwithin-207: %s' % {arm: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in within[arm].items()} for arm in ARMS})
    print('paired delta (206): %s' % {arm: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in delta[arm].items()} for arm in ARMS})


if __name__ == '__main__':
    main()
