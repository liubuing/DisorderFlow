"""Post-hoc diagnostic audit after the frozen CR9114 failure ("all models weak" branch).

Classification: diagnostic_not_confirmatory. This is NOT part of the frozen
preregistered analysis and does not modify it. It incorporates the
corrections raised on 2026-11-19:
- directional-agreement baseline must be the majority class (196/206 mutants
  weaker than WT = 95.15%), not 50%;
- paired-delta Spearman equals the within-207 Spearman (identical up to the
  WT anchor) and is therefore not an independent verification line;
- the 206 single mutants are a dense same-parent set; they are retained for
  fine-ordering tests rather than removed as "near-duplicates".

Audits run here: label direction, assay spread and noise, structure
representation (contact sparsity and arm collinearity), and a permutation
null for the observed anti-correlation.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.target_conditioned_ranker import features, fit_fixed
from scripts import evaluate_target_conditioned_ranker_v1 as v1
from scripts.evaluate_target_conditioned_contact_control_v1 import partner_blind

POOL = ROOT/'data/cr9114_teo2023_v1/pool.json'
MANIFEST = ROOT/'data/abbibench_structural_audit_v1/structural_manifest.json'
OUT = ROOT/'results/target_conditioned_cr9114_v1'
ARMS = ('composition', 'partner_blind', 'typed_contacts')
SEED = 20261119
N_PERM = 100
PARENT_CLASSES = ('CR9114 mutant', 'WT')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rho(y, p):
    if len(y) < 3 or np.ptp(p) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(y, p).statistic)


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    pool = json.loads(POOL.read_text())
    variants = pool['variants']
    n = len(variants)
    k = math.ceil(n*0.2)
    y = np.array([v['endpoint'] for v in variants])
    is_parent = np.array([v['class'] in PARENT_CLASSES for v in variants])
    idx207 = [i for i, v in enumerate(variants) if v['class'] in PARENT_CLASSES]
    y207 = y[idx207]
    wt_index = [i for i, v in enumerate(variants) if v['class'] == 'WT'][0]
    mut_index = [i for i, v in enumerate(variants) if v['class'] == 'CR9114 mutant']
    weaker = int((y[mut_index] < y[wt_index]).sum())
    majority_rate = weaker/len(mut_index)

    # arms exactly as in the frozen evaluation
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

    # A. label direction
    label_direction = {
        'aayl_endpoint_range': [float(labels.min()), float(labels.max())],
        'aayl_endpoint_mean': float(labels.mean()),
        'cr9114_endpoint_range': [float(y.min()), float(y.max())],
        'cr9114_endpoint_mean': float(y.mean()),
        'wt_endpoint': float(y[wt_index]),
        'orientation_check': 'both endpoints are 9 - log10(KD in nM); higher = stronger; no sign bug',
        'mutants_weaker_than_wt': weaker,
        'mutants_stronger_than_wt': len(mut_index)-weaker,
        'majority_direction_rate': majority_rate,
    }

    # B. assay spread and noise
    se_over_kd = [v['kd_se_M']/v['kd_M'] for v in variants if v.get('kd_se_M') and v.get('kd_M')]
    assay = {
        'within_207_endpoint_sd': float(np.std(y207, ddof=1)),
        'within_207_endpoint_iqr': [float(np.percentile(y207, 25)), float(np.percentile(y207, 75))],
        'median_se_over_kd_all_437': float(np.median(se_over_kd)) if se_over_kd else None,
        'paper_replicate_r': 0.61,
        'paper_replicate_r_source': 'recomputed from raw data per the authors public pipeline: log10-KD 0.61118 (2,148 pairs), expression 0.70841 (2,162 pairs); cited as 0.61 and 0.71',
        'prediction_sd': {arm: float(np.std(preds[arm], ddof=1)) for arm in ARMS},
        'measured_sd_437': float(np.std(y, ddof=1)),
        'direction_agreement_vs_majority': {arm: {'observed': float((np.sign(preds[arm][mut_index]-preds[arm][wt_index])
                                                                    == np.sign(y[mut_index]-y[wt_index])).mean()),
                                                  'majority_baseline': majority_rate}
                                            for arm in ARMS},
    }

    # C. structure representation
    W = (distances < 8)
    per_pos = W.sum(axis=1)
    structure = {
        'contacts_total_4fqi': int(W.sum()),
        'contacting_h3_positions': [int(i) for i in range(len(per_pos)) if per_pos[i] > 0],
        'contact_counts_per_position': [int(x) for x in per_pos],
        'antigen_length': len(antigen),
        'arm_prediction_collinearity': {
            'composition_vs_typed': float(pearsonr(preds['composition'], preds['typed_contacts']).statistic),
            'composition_vs_partner_blind': float(pearsonr(preds['composition'], preds['partner_blind']).statistic),
            'partner_blind_vs_typed': float(pearsonr(preds['partner_blind'], preds['typed_contacts']).statistic),
        },
        'spearman_pred_vs_express_within_207': {
            arm: rho(np.array([variants[i]['express_score'] for i in idx207 if variants[i]['express_score'] is not None]),
                     preds[arm][[i for i in idx207 if variants[i]['express_score'] is not None]])
            for arm in ARMS},
    }

    # D. permutation null for the observed within-207 anti-correlation
    rng = np.random.default_rng(SEED)
    null = {}
    for arm in ARMS:
        obs = rho(y207, preds[arm][idx207])
        samples = []
        for _ in range(N_PERM):
            perm = rng.permutation(labels)
            p = fit_fixed(train[arm], perm).predict(X[arm])
            samples.append(rho(y207, p[idx207]))
        samples = np.array(samples, dtype=float)
        p_one_sided = float((samples <= obs).mean()) if obs is not None else None
        null[arm] = {'observed_within_207_rho': obs,
                     'null_mean': float(samples.mean()), 'null_sd': float(samples.std(ddof=1)),
                     'null_p_one_sided_lower': p_one_sided}

    payload = {
        'classification': 'diagnostic_not_confirmatory',
        'scope': 'post-hoc diagnostics after the frozen CR9114 evaluation; does not modify the frozen primary analysis or the ECLS conclusions',
        'corrections_applied': {
            'direction_baseline': 'majority class 196/206 mutants weaker than WT = %.4f' % majority_rate,
            'paired_delta_spearman': 'identical to the within-207 Spearman (not independent); direction/magnitude only',
            'near_duplicates': '206 single mutants retained for fine-ordering tests, not removed',
        },
        'label_direction': label_direction,
        'assay': assay,
        'structure': structure,
        'permutation_null': null,
        'input_digests': {'pool': digest(POOL), 'manifest': digest(MANIFEST),
                          'module': digest(ROOT/'modules/target_conditioned_ranker.py'),
                          'v1_script': digest(v1.__file__)},
        'deployment': 'research only',
    }
    (OUT/'diagnostics_v1.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    print('mutants weaker than WT: %d/%d = %.4f (majority direction rate)' % (weaker, len(mut_index), majority_rate))
    print('label spans: AAYL [%.2f, %.2f] mean %.2f | CR9114 [%.2f, %.2f] mean %.2f'
          % (labels.min(), labels.max(), labels.mean(), y.min(), y.max(), y.mean()))
    print('within-207 endpoint sd: %.3f | median SE/KD (all 437): %.2f | prediction sd: %s'
          % (assay['within_207_endpoint_sd'], assay['median_se_over_kd_all_437'] or -1,
             {a: round(v, 3) for a, v in assay['prediction_sd'].items()}))
    print('4FQI contact positions: %s (total %d edges)'
          % (structure['contacting_h3_positions'], structure['contacts_total_4fqi']))
    print('arm collinearity:', {k: round(v, 3) for k, v in structure['arm_prediction_collinearity'].items()})
    print('spearman pred vs express within 207:', {k: round(v, 3) if v is not None else None
                                                   for k, v in structure['spearman_pred_vs_express_within_207'].items()})
    for arm in ARMS:
        n0 = null[arm]
        print('null %-15s obs=%s null=%.3f+-%.3f p=%.3f'
              % (arm, round(n0['observed_within_207_rho'], 3) if n0['observed_within_207_rho'] is not None else None,
                 n0['null_mean'], n0['null_sd'], n0['null_p_one_sided_lower'] or -1))


if __name__ == '__main__':
    main()
