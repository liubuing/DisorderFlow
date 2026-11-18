"""Fixed experimental-label baseline comparison, leave-one-parent-lineage-out.

Exposed retrospective dataset; neither prospective nor cross-antigen validation.
"""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
from Bio.PDB import PDBParser
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.target_conditioned_ranker import features, fit_fixed
from modules.h3_interface_contacts import AA3_TO_1

SOURCE = ROOT/'data/aayl_original_retrospective_v1/cohort.json'
OUT = ROOT/'results/target_conditioned_ranker_v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f'Frozen artifact differs: {path}')
    else:
        path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def geometry(info):
    path = ROOT/'data/abbibench_structural_audit_v1/structures'/Path(info['file']).name
    if digest(path) != info['sha256']:
        raise ValueError('Parent structure checksum mismatch')
    model = next(PDBParser(QUIET=True).get_structure('parent', path).get_models())
    coordinates = {}
    for chain_id in [info['heavy_chain'], *info['antigen_chains']]:
        residues = [r for r in model[chain_id] if r.resname in AA3_TO_1]
        seq = ''.join(AA3_TO_1[r.resname] for r in residues)
        if seq != info['sequences'][chain_id]:
            raise ValueError('Parent structure sequence mismatch')
        coordinates[chain_id] = np.array([r['CA'].coord for r in residues])
    h = coordinates[info['heavy_chain']][info['h3_indices_zero_based_observed_heavy']]
    a = np.concatenate([coordinates[c] for c in info['antigen_chains']])
    return np.linalg.norm(h[:, None]-a[None, :], axis=-1)


def weights_top(values, k):
    values = np.asarray(values)
    cutoff = np.sort(values)[-k]
    out = (values > cutoff).astype(float)
    ties = values == cutoff
    out[ties] = (k-out.sum())/ties.sum()
    return out


def metrics(y, pred):
    n = len(y)
    k = int(np.ceil(n*.2))
    return {'n': n, 'spearman': float(spearmanr(y, pred).statistic) if np.ptp(pred) and np.ptp(y) else None,
            'top20_recall': float(weights_top(y, k) @ weights_top(pred, k)/k),
            'random_expected_recall': k/n}


def main():
    data = json.loads(SOURCE.read_text())
    rows, structures = data['eligible'], data['structures']
    families = sorted(structures)
    if len({(r['heavy_sequence'], r['light_sequence']) for r in rows}) != len(rows):
        raise ValueError('Duplicate antibody sequences')
    distances = {f: geometry(s) for f, s in structures.items()}
    fold_plan = [{'test_parent': f, 'train_ids': sorted(r['poi'] for r in rows if r['family'] != f),
                  'test_ids': sorted(r['poi'] for r in rows if r['family'] == f)} for f in families]
    freeze(OUT/'protocol.json', {
        'classification': 'posthoc_development_on_exposed_labels',
        'source_sha256': digest(SOURCE), 'script_sha256': digest(__file__),
        'module_sha256': digest(ROOT/'modules/target_conditioned_ranker.py'),
        'endpoint': '9 minus median original log10 AlphaSeq-estimated Kd nM; higher stronger',
        'model': 'train-fold-only StandardScaler and Ridge alpha10 svd; no tuning',
        'features': 'H3 composition; three position bins; 400 residue-pair contact types at parent CA distance <8 A',
        'folds': fold_plan, 'primary': 'held-out-parent Spearman vs composition baseline; report every arm and fold',
        'secondary': 'tie-averaged recall of true top20% at ceil20% budget',
        'unique_antigens': len({s['antigen_sequence'] for s in structures.values()}),
        'limitations': 'same antigen; two parent lineages; inherited bound backbone; cannot establish target specificity, induced fit, IDP generalization or new binder success',
        'deployment': 'research only; current app/checkpoints unchanged',
    })
    vectors = [features(r['h3_sequence'], structures[r['family']]['antigen_sequence'], distances[r['family']]) for r in rows]
    y = np.array([r['endpoint'] for r in rows])
    results, predictions = {}, []
    for family in families:
        train = np.array([r['family'] != family for r in rows])
        test = ~train
        # Entire parent lineages, not randomly selected near-neighbor variants.
        if set(r['h3_sequence'] for r in rows if r['family'] == family) & set(r['h3_sequence'] for r in rows if r['family'] != family):
            raise ValueError('Exact H3 leakage across folds')
        results[family] = {}
        for arm in vectors[0]:
            x = np.stack([v[arm] for v in vectors])
            model = fit_fixed(x[train], y[train])
            pred = model.predict(x[test])
            results[family][arm] = metrics(y[test], pred)
            for index, value in zip(np.flatnonzero(test), pred):
                predictions.append({'family': family, 'poi': rows[index]['poi'], 'arm': arm,
                                    'prediction': float(value), 'observed_endpoint': float(y[index])})
        base = results[family]['composition']['spearman']
        for arm, value in results[family].items():
            value['delta_spearman_vs_composition'] = value['spearman']-base if value['spearman'] is not None and base is not None else None
    freeze(OUT/'evaluation.json', results)
    freeze(OUT/'predictions.json', predictions)
    freeze(OUT/'completion.json', {'status': 'completed', 'evaluated_rows': len(rows),
                                  'evaluation_sha256': digest(OUT/'evaluation.json'),
                                  'deployed': False})
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
