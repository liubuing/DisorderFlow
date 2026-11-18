"""Score (antibody, A-beta construct) pairs from a v2 multi-study panel.

Generalizes the four-pair Piechotta check: every pair carries its own complex
structure, measurement and construct-match strictness. H3 delimitation uses
anarcii IMGT CDR3 as the primary source with the FR4-rule cross-check; when
anarcii is unavailable the FR4 rule is used and the fallback is recorded.
The three frozen arms are trained on all 508 AAYL rows exactly as in v1.

The panel may declare named pools (e.g. strict / expanded); metrics and the
rank of the measured strongest pair are reported per pool.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.target_conditioned_ranker import features, fit_fixed
from modules.h3_interface_contacts import AA3_TO_1
from scripts import evaluate_target_conditioned_ranker_v1 as v1
from scripts.evaluate_target_conditioned_contact_control_v1 import partner_blind
from scripts.evaluate_target_conditioned_abeta_spr_v1 import h3_from_heavy, residue_one, PCA_TO_ONE

PANEL = ROOT/'experiments/abeta_pairs_panel_v2/panel.json'
OUT = ROOT/'results/target_conditioned_abeta_pairs_v2'
ARMS = ('composition', 'partner_blind', 'typed_contacts')

_ANARCII = None


def anarcii_cdr3(sequence):
    """IMGT CDR3 (positions 105-117) via anarcii; None when unavailable or not a heavy chain."""
    global _ANARCII
    try:
        if _ANARCII is None:
            from anarcii import Anarcii
            _ANARCII = Anarcii(seq_type='antibody', mode='accuracy', cpu=True, verbose=False)
        result = _ANARCII.number([('q', sequence)])
        item = result.get('q') if isinstance(result, dict) else None
        if not item or item.get('chain_type') != 'H':
            return None
        return ''.join(aa for (pos, ins), aa in item['numbering'] if 105 <= pos <= 117 and aa != '-')
    except Exception:
        return None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_first_model(path):
    if Path(path).suffix == '.cif':
        return next(MMCIFParser(QUIET=True).get_structure('pair', path).get_models())
    return next(PDBParser(QUIET=True).get_structure('pair', path).get_models())


def score_pair(pair):
    spec = pair['structure']
    path = ROOT/spec['path']
    if 'sha256' in spec and digest(path) != spec['sha256']:
        raise ValueError(f"Structure checksum mismatch for {pair['pair_id']}")
    model = load_first_model(path)
    hres = [r for r in model[spec['heavy_chain']]
            if r.resname != 'HOH' and 'CA' in r and (r.resname in AA3_TO_1 or r.resname in PCA_TO_ONE)]
    ares = [r for r in model[spec['antigen_chain']]
            if r.resname != 'HOH' and 'CA' in r and (r.resname in AA3_TO_1 or r.resname in PCA_TO_ONE)]
    hseq = ''.join(residue_one(r.resname) for r in hres)
    antigen_mapped = ''.join(residue_one(r.resname) for r in ares)
    h3_fr4, start = h3_from_heavy(hseq)
    h3_anarcii = anarcii_cdr3(''.join(AA3_TO_1[r.resname] for r in hres if r.resname in AA3_TO_1))
    if h3_anarcii is not None:
        if h3_anarcii != h3_fr4:
            raise ValueError(f"H3 delimitation disagreement for {pair['pair_id']}: "
                             f"anarcii {h3_anarcii} vs FR4 {h3_fr4}")
        h3, source = h3_anarcii, 'anarcii+fr4_agree'
        if hseq.count(h3) != 1:
            raise ValueError(f"H3 not uniquely located for {pair['pair_id']}")
        start = hseq.index(h3)
    else:
        h3, source = h3_fr4, 'fr4_fallback'
    expected = pair.get('expected', {}).get('h3')
    if expected and expected != h3:
        raise ValueError(f"Expected H3 mismatch for {pair['pair_id']}: {expected} vs {h3}")
    hcoords = np.array([hres[start+k]['CA'].coord for k in range(len(h3))], dtype=float)
    acoords = np.array([r['CA'].coord for r in ares], dtype=float)
    d = np.linalg.norm(hcoords[:, None]-acoords[None, :], axis=-1)
    vector = features(h3, antigen_mapped, d)['composition_contact']
    return {'h3': h3, 'h3_source': source, 'antigen_mapped': antigen_mapped,
            'contacts_lt_8A': int((d < 8).sum()),
            'arms': {'composition': vector[:20].copy(),
                     'partner_blind': partner_blind(vector),
                     'typed_contacts': vector}}


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    panel = json.loads(PANEL.read_text())
    pairs = []
    for pair in panel['pairs']:
        if not pair.get('include'):
            continue
        measurement = pair['measurement']
        endpoint = 9.0-math.log10(measurement['KD_nM']) if measurement['KD_status'] == 'point_estimate' else None
        scored = score_pair(pair)
        pairs.append({'pair_id': pair['pair_id'], 'tier': pair.get('tier'),
                      'study_doi': pair.get('study', {}).get('doi'),
                      'antibody': pair.get('antibody', {}).get('name'),
                      'antigen_construct': pair.get('antigen', {}).get('construct'),
                      'measured_construct': pair.get('antigen', {}).get('measured_construct'),
                      'construct_strictness': pair.get('construct_match', {}).get('strictness'),
                      'construct_note': pair.get('construct_match', {}).get('note'),
                      'assay': measurement.get('assay'), 'assay_format': measurement.get('format'),
                      'kd_status': measurement['KD_status'], 'kd_nM': measurement.get('KD_nM'),
                      'endpoint': endpoint, 'h3_sequence': scored['h3'], 'h3_source': scored['h3_source'],
                      'antigen_mapped': scored['antigen_mapped'], 'contacts_lt_8A': scored['contacts_lt_8A'],
                      'arms': scored['arms']})

    cohort = json.loads(v1.SOURCE.read_text())
    rows = cohort['eligible']
    structures = cohort['structures']
    distances = {family: v1.geometry(info) for family, info in structures.items()}
    vectors = [v1.features(r['h3_sequence'], structures[r['family']]['antigen_sequence'],
                           distances[r['family']])['composition_contact'] for r in rows]
    labels = np.array([r['endpoint'] for r in rows])
    train = {'composition': np.stack([v[:20] for v in vectors]),
             'partner_blind': np.stack([partner_blind(v) for v in vectors]),
             'typed_contacts': np.stack(vectors)}
    arm_preds = {}
    for arm in ARMS:
        model = fit_fixed(train[arm], labels)
        arm_preds[arm] = model.predict(np.stack([p['arms'][arm] for p in pairs]))

    pools_def = panel.get('pools') or {'all': [p['pair_id'] for p in pairs]}
    known = {p['pair_id'] for p in pairs}
    unknown = {pid for ids in pools_def.values() for pid in ids} - known
    if unknown:
        raise ValueError(f'Pool references unknown pairs: {sorted(unknown)}')
    pools = {}
    for pool_name, pool_ids in pools_def.items():
        idx = [i for i, p in enumerate(pairs) if p['pair_id'] in pool_ids]
        point = [i for i in idx if pairs[i]['endpoint'] is not None]
        y = np.array([pairs[i]['endpoint'] for i in point])
        strongest = int(np.argmax(y))
        arms = {}
        for arm in ARMS:
            pred = arm_preds[arm][point]
            order = list(np.argsort(-pred))
            arms[arm] = {
                'predictions': [float(x) for x in pred],
                'predicted_order_strongest_first': [pairs[point[k]]['pair_id'] for k in order],
                'rank_of_measured_strongest': int(order.index(strongest)+1),
                'metrics_on_point_estimates': v1.metrics(y, pred),
            }
        pools[pool_name] = {'n_pairs': len(idx), 'n_point_estimates': len(point),
                            'measured_strongest_pair': pairs[point[strongest]]['pair_id'],
                            'chance_rank_of_strongest': 1.0/len(point), 'arms': arms}

    payload = {
        'classification': panel.get('classification', 'posthoc_qualitative_replication_check_v2'),
        'policies': panel.get('standing_policies'),
        'n_pairs_total': len(pairs),
        'pools': pools,
        'pairs': [{k: v for k, v in p.items() if k != 'arms'} for p in pairs],
        'limitations': [
            'post hoc; measured values known before scoring',
            'cross-study pooling ranks absolute binding strength across different antigen constructs and assay formats',
            'construct-match strictness recorded per pair; approximate matches inherit the construct gap',
            'small-n: chance level for rank-of-strongest is 1/n_point_estimates',
            'strict pool is SPR/monovalent on near-exact constructs; expanded pool adds MST/ITC and bivalent IgG',
        ],
        'input_digests': {
            'panel': digest(PANEL), 'cohort': digest(v1.SOURCE),
            'module': digest(ROOT/'modules/target_conditioned_ranker.py'),
            'v1_script': digest(v1.__file__),
            'control_script': digest(ROOT/'scripts/evaluate_target_conditioned_contact_control_v1.py'),
            'abeta_v1_script': digest(ROOT/'scripts/evaluate_target_conditioned_abeta_spr_v1.py'),
            'structures': {p['pair_id']: digest(ROOT/next(q['structure']['path'] for q in panel['pairs']
                                                          if q['pair_id'] == p['pair_id']))
                           for p in pairs},
        },
        'deployment': 'research only; app and checkpoints unchanged',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'evaluation.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    for pool_name, result in pools.items():
        print('== pool %s: n=%d, measured strongest=%s (chance rank 1/%d)'
              % (pool_name, result['n_pairs'], result['measured_strongest_pair'], result['n_point_estimates']))
        for arm in ARMS:
            r = result['arms'][arm]
            m = r['metrics_on_point_estimates']
            print('   %-15s rank_of_strongest=%d spearman=%s recall=%s'
                  % (arm, r['rank_of_measured_strongest'],
                     '%.3f' % m['spearman'] if m['spearman'] is not None else 'n/a',
                     '%.3f' % m['top20_recall']))


if __name__ == '__main__':
    main()
