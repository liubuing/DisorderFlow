"""Post-hoc input/feature audit; never fits a model or reruns frozen evaluation.

Outputs only aggregates, into a separate write-once diagnostic directory.
Exposed CR9114 labels cannot become independent confirmation for a future v2.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.target_conditioned_ranker import features
from scripts.evaluate_target_conditioned_ranker_v1 import geometry

OUT = ROOT / 'results/cr9114_representation_coverage_v1/audit.json'
INPUTS = {
    'pool': ROOT / 'data/cr9114_teo2023_v1/pool.json',
    'cohort': ROOT / 'data/aayl_original_retrospective_v1/cohort.json',
    'manifest': ROOT / 'data/abbibench_structural_audit_v1/structural_manifest.json',
    'module': ROOT / 'modules/target_conditioned_ranker.py',
    'v1_script': ROOT / 'scripts/evaluate_target_conditioned_ranker_v1.py',
    'control_script': ROOT / 'scripts/evaluate_target_conditioned_contact_control_v1.py',
    'evaluation': ROOT / 'results/target_conditioned_cr9114_v1/evaluation.json',
    'prereg': ROOT / 'docs/CR9114_H3_PANEL_PREREG_V1.md',
    'evaluation_script': ROOT / 'scripts/evaluate_target_conditioned_cr9114_v1.py',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(key):
    return json.loads(INPUTS[key].read_text(encoding='utf-8'))


def coverage(distances):
    contacts = distances < 8.0
    return {
        'h3_length': int(contacts.shape[0]),
        'observed_antigen_length': int(contacts.shape[1]),
        'ca_contact_edges': int(contacts.sum()),
        'h3_positions_with_contact': int(contacts.any(axis=1).sum()),
    }


def main():
    before = {key: digest(path) for key, path in INPUTS.items()}
    pool, cohort, manifest, evaluation = map(load, ('pool', 'cohort', 'manifest', 'evaluation'))
    matches = {key: before[key] == value for key, value in evaluation['input_digests'].items()}
    if not all(matches.values()):
        raise ValueError('Frozen evaluation inputs have changed')
    source_matches = {
        key: digest(ROOT / item['path']) == item['sha256']
        for key, item in pool['sources'].items()
    }
    if not all(source_matches.values()):
        raise ValueError('Pool source checksum mismatch')

    rows = pool['variants']
    parent = [v for v in rows if v['class'] in ('WT', 'CR9114 mutant')]
    wt = next(v for v in parent if v['class'] == 'WT')
    mutants = [v for v in parent if v['class'] == 'CR9114 mutant']
    rec = next(r for r in manifest['records'] if '4fqi' in r['file'].lower())
    distances = geometry(rec)  # Includes checksum and observed-chain-sequence checks.
    antigen = ''.join(rec['sequences'][c] for c in rec['antigen_chains'])
    xp = np.stack([
        features(v['sequence'], antigen, distances)['composition_contact'] for v in parent
    ])
    wt_vector = features(wt['sequence'], antigen, distances)['composition_contact']
    mutations_without_contact = 0
    for variant in mutants:
        changed = [i for i, (a, b) in enumerate(zip(variant['sequence'], wt['sequence'])) if a != b]
        if len(variant['sequence']) != len(wt['sequence']) or len(changed) != 1:
            raise ValueError('Expected one substitution for each parent mutant')
        mutations_without_contact += not bool((distances[changed[0]] < 8).any())

    _, inverse, counts = np.unique(xp, axis=0, return_inverse=True, return_counts=True)
    labels = np.array([v['endpoint'] for v in parent])
    spreads = [float(np.ptp(labels[inverse == i])) for i in np.flatnonzero(counts > 1)]
    structures = cohort['structures']
    dmap = {family: geometry(info) for family, info in structures.items()}
    train = np.stack([
        features(r['h3_sequence'], structures[r['family']]['antigen_sequence'],
                 dmap[r['family']])['composition_contact']
        for r in cohort['eligible']
    ])
    variable = np.ptp(train, axis=0) > 0
    target_active = np.any(xp != 0, axis=0)
    aayl_residual = max(
        abs(r['endpoint'] - (9 - np.median([o['original_log10_nM'] for o in r['observations']])))
        for r in cohort['eligible']
    )
    cr_residual = max(abs(v['endpoint'] + v['log10_kd_M']) for v in rows)
    kd_residual = max(abs(np.log10(v['kd_M']) - v['log10_kd_M']) for v in rows)
    if max(aayl_residual, cr_residual, kd_residual) > 1e-10:
        raise ValueError('Numeric endpoint conversion mismatch')

    payload = {
        'classification': 'posthoc_development_diagnostic_not_confirmatory',
        'model_fit_performed': False,
        'predictions_recomputed': False,
        'input_sha256': before,
        'frozen_evaluation_input_matches': matches,
        'pool_source_checksum_matches': source_matches,
        'label_conversion': {
            'orientation': 'higher = stronger; both use -log10(KD_M)',
            'aayl_max_abs_residual': float(aayl_residual),
            'cr9114_max_abs_residual': float(cr_residual),
            'cr9114_quality_kd_max_log10_residual': float(kd_residual),
            'scope': 'numeric conversion only; does not establish assay equivalence',
        },
        'target_geometry': coverage(distances),
        'parent_panel': {
            'n': len(parent),
            'single_mutants': len(mutants),
            'mutants_without_direct_ca_contact_at_changed_position': int(mutations_without_contact),
            'contact_vectors_equal_to_wt_including_wt': int(np.all(xp[:, 20:] == wt_vector[20:], axis=1).sum()),
            'unique_contact_vectors': int(len(np.unique(xp[:, 20:], axis=0))),
            'unique_full_vectors': int(len(counts)),
            'identical_full_feature_groups': int((counts > 1).sum()),
            'variants_in_identical_full_feature_groups': int(counts[counts > 1].sum()),
            'maximum_group_size': int(counts.max()),
            'maximum_within_identical_feature_endpoint_spread_log10': max(spreads, default=0),
            'mutants_weaker_than_wt': sum(v['endpoint'] < wt['endpoint'] for v in mutants),
            'mutants_stronger_than_wt': sum(v['endpoint'] > wt['endpoint'] for v in mutants),
        },
        'training_support': {
            'rows': len(cohort['eligible']),
            'parent_lineages': len(structures),
            'unique_antigen_sequences': len({s['antigen_sequence'] for s in structures.values()}),
            'rows_per_parent': dict(Counter(r['family'] for r in cohort['eligible'])),
            'geometry_per_parent': {f: coverage(d) for f, d in dmap.items()},
            'feature_columns': int(train.shape[1]),
            'variable_columns': int(variable.sum()),
            'target_active_contact_columns_constant_in_training': int((target_active[20:] & ~variable[20:]).sum()),
        },
        'interpretation_limits': [
            'Sparse direct contacts do not prove the cause of transfer failure.',
            'Identical features force identical predictions; observed differences may also include assay noise.',
            'Constant training columns provide no learnable Ridge effect after centering.',
            'Subtracting the common WT reference preserves Spearman ranks on the same 206 mutants; n=207 also includes WT.',
            'All exposed CR9114 analyses are development diagnostics for future model changes.',
        ],
    }
    if before != {key: digest(path) for key, path in INPUTS.items()}:
        raise ValueError('Protected input changed during audit')
    payload['protected_inputs_unchanged'] = True
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        if json.loads(OUT.read_text(encoding='utf-8')) != payload:
            raise ValueError('Existing audit differs; use a new diagnostic version')
    else:
        OUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: payload[k] for k in ('label_conversion', 'target_geometry', 'parent_panel', 'training_support', 'protected_inputs_unchanged')}, indent=2))


if __name__ == '__main__':
    main()
