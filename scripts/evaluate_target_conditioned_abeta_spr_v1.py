"""Post-hoc qualitative check of the three frozen arms on the Aβ SPR panel.

Only 4 of 18 Piechotta et al. (10.1074/jbc.M117.777839) SPR pairs carry a
same-clone pE3-bound structure, so the pre-registered top-20% recall metric
is not computable (ceil(0.2*4) = 1). This check is therefore explicitly
non-confirmatory: it exercises the scoring pipeline end to end on an
independent antigen and records how each arm orders the four clones.

Run with the system python (user-site packages), not the repo venv: the
frozen contact-control bytes are interpreter-sensitive and this script
reuses the same numerical stack.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.target_conditioned_ranker import features, fit_fixed
from modules.h3_interface_contacts import AA3_TO_1
from scripts import evaluate_target_conditioned_ranker_v1 as v1
from scripts.evaluate_target_conditioned_contact_control_v1 import partner_blind

PANEL = ROOT/'experiments/abeta_spr_panel_v1/panel.json'
MANIFEST = ROOT/'data/abbibench_structural_audit_v1/structural_manifest.json'
OUT = ROOT/'results/target_conditioned_abeta_spr_v1'
ARMS = ('composition', 'partner_blind', 'typed_contacts')
# All 4 rows with a same-clone, same-species pE3-bound structure.
CHECK_PAIRS = (
    ((6, 'human', 3, 18, True), '5MYO'),
    ((24, 'human', 3, 18, True), '5MYX'),
    ((17, 'human', 3, 18, True), '5MY4'),
    ((17, 'mouse', 3, 18, True), '5MYK'),
)
# Pre-specified for this check: pyroglutamate reads as glutamate.
PCA_TO_ONE = {'PCA': 'E'}
# FR4 JH motif; covers WGQGTLVTVSS, WGQGTTLTVSS, WGKGTTVTVSS, WGQGTSVTVSS and truncated tails.
FR4_RULE = re.compile(r'WG[QKRT]GT[A-Z][VL]TV')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def h3_from_heavy(sequence):
    """Audit convention: nearest framework Cys before the FR4 JH motif, exclusive on both ends."""
    matches = list(FR4_RULE.finditer(sequence))
    if len(matches) != 1:
        raise ValueError(f'Expected one FR4 JH motif, got {len(matches)}')
    w = matches[0].start()
    c = sequence.rfind('C', max(0, w-31), w-4)
    if c < 0:
        raise ValueError('No framework Cys before FR4 motif')
    h3 = sequence[c+1:w]
    if not 4 <= len(h3) <= 30:
        raise ValueError(f'Implausible H3 length {len(h3)}')
    return h3, c+1


def verify_h3_rule_on_audit():
    for record in json.loads(MANIFEST.read_text())['records']:
        if h3_from_heavy(record['vh_sequence'])[0] != record['cdr_h3_sequence']:
            raise ValueError(f"H3 delimitation disagrees with audit record {record['instance']}")


def residue_one(resname):
    if resname in AA3_TO_1:
        return AA3_TO_1[resname]
    if resname in PCA_TO_ONE:
        return PCA_TO_ONE[resname]
    raise ValueError(f'Unsupported residue {resname}')


def chain_residues(chain):
    residues = [r for r in chain if r.resname != 'HOH' and 'CA' in r
                and (r.resname in AA3_TO_1 or r.resname in PCA_TO_ONE)]
    sequence = ''.join(residue_one(r.resname) for r in residues)
    coords = np.array([r['CA'].coord for r in residues], dtype=float)
    return residues, sequence, coords


def pair_geometry(code, entry):
    path = ROOT/entry['source_file']
    if digest(path) != entry['sha256']:
        raise ValueError(f'Structure checksum mismatch: {code}')
    model = next(MMCIFParser(QUIET=True).get_structure(code, path).get_models())
    h_res, h_seq, h_coords = chain_residues(model[entry['selected_copy']['heavy']])
    a_res, a_seq, a_coords = chain_residues(model[entry['selected_copy']['antigen']])
    observed = entry['observed_antigen_CA_by_label_seq_id']
    if [r.resname for r in a_res] != [observed[k] for k in sorted(observed, key=int)]:
        raise ValueError(f'Antigen residues disagree with panel record: {code}')
    if a_res[0].resname != 'PCA' or entry['modified_N_terminus'] != 'PCA':
        raise ValueError(f'Expected pyroglutamate N-terminus: {code}')
    h3, start = h3_from_heavy(h_seq)
    h3_coords = h_coords[start:start+len(h3)]
    d = np.linalg.norm(h3_coords[:, None]-a_coords[None, :], axis=-1)
    return {'h3': h3, 'antigen_mapped': a_seq, 'distances': d}


def find_row(panel, key):
    clone, species, start, end, pyro = key
    hits = [i for i, r in enumerate(panel['rows'])
            if (r['clone'], r['species'], r['start'], r['end'], r['N_terminal_pyroglutamate']) == key]
    if len(hits) != 1:
        raise ValueError(f'Expected exactly one panel row for {key}, got {hits}')
    return hits[0]


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    panel = json.loads(PANEL.read_text())
    verify_h3_rule_on_audit()
    pairs = []
    for key, code in CHECK_PAIRS:
        row_index = find_row(panel, key)
        row = panel['rows'][row_index]
        entry = panel['structures'][code]
        if (entry['clone'], entry['species']) != (row['clone'], row['species']):
            raise ValueError(f'Panel structure/row mismatch: {code}')
        if row['KD_status'] != 'point_estimate' or code not in row['related_same_species_clone_modified_structures']:
            raise ValueError(f'Check pairs must be point estimates linked to their structure: {code}')
        geo = pair_geometry(code, entry)
        vector = features(geo['h3'], geo['antigen_mapped'], geo['distances'])['composition_contact']
        pairs.append({'structure': code, 'row_index': row_index, 'clone': row['clone'],
                      'species': row['species'], 'kd_nM': row['KD_nM'],
                      'endpoint': 9.0-math.log10(row['KD_nM']), 'h3_sequence': geo['h3'],
                      'antigen_mapped': geo['antigen_mapped'], 'arms': {
                          'composition': vector[:20].copy(),
                          'partner_blind': partner_blind(vector),
                          'typed_contacts': vector}})

    # Train the three frozen arms on all 508 AAYL rows; no Aβ data touches training.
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

    endpoints = np.array([p['endpoint'] for p in pairs])
    measured_order = [pairs[k]['structure'] for k in np.argsort(-endpoints)]
    arm_results = {}
    for arm in ARMS:
        model = fit_fixed(train[arm], labels)
        pred = model.predict(np.stack([p['arms'][arm] for p in pairs]))
        pairwise = []
        for i in range(len(pairs)):
            for j in range(i+1, len(pairs)):
                ps, ms = int(np.sign(pred[i]-pred[j])), int(np.sign(endpoints[i]-endpoints[j]))
                pairwise.append({'structures': [pairs[i]['structure'], pairs[j]['structure']],
                                 'predicted_sign': ps, 'measured_sign': ms,
                                 'status': 'agree' if ps == ms else ('tie' if ps == 0 else 'disagree')})
        arm_results[arm] = {
            'predictions': [float(x) for x in pred],
            'predicted_order_strongest_first': [pairs[k]['structure'] for k in np.argsort(-pred)],
            'spearman_n4': float(spearmanr(endpoints, pred).statistic),
            'kendall_tau_n4': float(kendalltau(endpoints, pred).statistic),
            'pairwise': pairwise,
            'pairwise_counts': {s: sum(1 for p in pairwise if p['status'] == s)
                                for s in ('agree', 'disagree', 'tie')},
        }
    payload = {
        'classification': 'posthoc_qualitative_nonconfirmatory_n4',
        'scope': 'AAYL-trained three frozen arms applied to the 4 structure-linked Piechotta SPR pairs; independent antigen; no screening claim',
        'primary_metric_note': 'Pre-registered top-20% recall is not computable: 4 pairs give ceil(0.2*4)=1. This check validates the pipeline and records clone ordering only.',
        'pair_selection': 'All 4 of 18 rows with a same-clone, same-species pE3-bound structure (5MYO, 5MYX, 5MY4, 5MYK). partner_blind is exempt from the PCA alphabet rule because its features are invariant to antigen residue identity by construction.',
        'training': 'All 508 AAYL eligible rows; StandardScaler + Ridge alpha 10 svd per frozen protocol; no tuning; no Aβ data in training.',
        'mapping_policy': {'PCA': 'E',
                           'note': 'Pre-specified for this check. Affects only typed_contacts; partner_blind sums over the antigen axis and is invariant to this mapping; composition never sees the antigen.'},
        'h3_delimitation': 'Nearest framework Cys before the FR4 JH motif (WG[QKRT]GT[A-Z][VL]TV), exclusive on both ends; reproduces all 12 abbibench_structural_audit_v1 cdr_h3_sequence values.',
        'measured_order_strongest_first': measured_order,
        'pairs': [{k: v for k, v in p.items() if k != 'arms'} for p in pairs],
        'arms': arm_results,
        'limitations': [
            'n=4, post hoc, non-confirmatory; measured values were known before this check',
            'observed antigen spans only pE3-8 to pE3-14 depending on structure (C-terminal disorder)',
            'geometry comes from the crystallized pE3-bound construct, including PEGb where present',
            'PCA->E approximates pyroglutamate chemistry in the typed arm',
            'single antigen family and 3 clones; endpoint scale transferred from AAYL AlphaSeq estimates',
            'composition cannot separate the two c#17 rows (identical H3) by construction',
        ],
        'input_digests': {
            'panel': digest(PANEL), 'cohort': digest(v1.SOURCE),
            'module': digest(ROOT/'modules/target_conditioned_ranker.py'),
            'v1_script': digest(v1.__file__),
            'control_script': digest(ROOT/'scripts/evaluate_target_conditioned_contact_control_v1.py'),
            'structures': {code: digest(ROOT/panel['structures'][code]['source_file']) for _, code in CHECK_PAIRS},
        },
        'deployment': 'research only; app and checkpoints unchanged',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'evaluation.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    print('measured strongest-first:', measured_order)
    for arm in ARMS:
        r = arm_results[arm]
        print(f"{arm:15s} order={r['predicted_order_strongest_first']} "
              f"spearman={r['spearman_n4']:+.3f} tau={r['kendall_tau_n4']:+.3f} "
              f"counts={r['pairwise_counts']}")


if __name__ == '__main__':
    main()
