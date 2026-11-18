"""Replay the three historical arms and verify the original Windows JSON bytes."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_target_conditioned_ranker_v1 as v1

EXPECTED_SHA256 = '4e248d4d6ad3e0dcce68e640c90bab469f1d35a54967caa068dd0c886bdb52f3'
OUTPUT = v1.OUT.parent/'target_conditioned_ranker_contact_control_v1'/'evaluation.json'


def partner_blind(pair_features):
    """20 global H3 fractions, then 20 fractions of contact edges by H3 type."""
    composition = pair_features[:20]
    histogram = pair_features[20:].reshape(20, 20)
    return np.concatenate([composition, histogram.sum(axis=1)])


def reproduce():
    protocol_file = v1.OUT/'protocol.json'
    protocol = json.loads(protocol_file.read_text())
    for path, key in [(v1.SOURCE, 'source_sha256'), (v1.__file__, 'script_sha256'),
                      (ROOT/'modules/target_conditioned_ranker.py', 'module_sha256')]:
        if v1.digest(path) != protocol[key]:
            raise ValueError(f'Frozen input changed: {path}')
    cohort = json.loads(v1.SOURCE.read_text())
    rows = cohort['eligible']
    structures = cohort['structures']
    distances = {name: v1.geometry(info) for name, info in structures.items()}
    vectors = []
    for row in rows:
        family = row['family']
        vec = v1.features(row['h3_sequence'], structures[family]['antigen_sequence'],
                          distances[family])['composition_contact']
        vectors.append(vec)
    matrices = {'partner_blind': np.stack([partner_blind(vec) for vec in vectors]),
                'typed_contacts': np.stack(vectors), 'composition': np.stack(vectors)[:, :20].copy()}
    labels = np.array([row['endpoint'] for row in rows])
    folds = {}
    for fold in protocol['folds']:
        family = fold['test_parent']
        test = np.array([row['family'] == family for row in rows])
        for mask, id_key in [(test, 'test_ids'), (~test, 'train_ids')]:
            if sorted(row['poi'] for row, keep in zip(rows, mask) if keep) != fold[id_key]:
                raise ValueError(f'Frozen fold changed: {family}')
        scores = {}
        for name, matrix in matrices.items():
            prediction = v1.fit_fixed(matrix[~test], labels[~test]).predict(matrix[test])
            scores[name] = v1.metrics(labels[test], prediction)
        for name in ['typed_contacts', 'composition']:
            scores[name]['delta_spearman_vs_composition'] = scores[name]['spearman'] - scores['composition']['spearman']
        folds[family] = scores
    return {'scope': 'post hoc same-antigen diagnosis; same v1 folds, scaler and alpha; no candidate design',
            'source_sha256': protocol['source_sha256'], 'v1_protocol_sha256': v1.digest(protocol_file),
            'control': 'Sum 20x20 contact histogram over partner identity, keeping H3 contact degrees and global H3 composition; fit 40 features. Full arm has 420 features, so contrast is not causal.',
            'folds': folds}


if __name__ == '__main__':
    payload = (json.dumps(reproduce(), indent=2, allow_nan=False) + '\n').replace('\n', '\r\n').encode('ascii')
    if hashlib.sha256(payload).hexdigest() != EXPECTED_SHA256:
        raise ValueError('Recomputed evaluation differs from the historical SHA-256')
    if OUTPUT.exists():
        if OUTPUT.read_bytes() != payload:
            raise ValueError('Existing frozen artifact differs from recomputed bytes')
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open('xb') as stream:
            stream.write(payload)
    print(f'{len(payload)} bytes verified, SHA-256 {EXPECTED_SHA256}')
