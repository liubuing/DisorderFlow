"""Organize exposed A-beta endpoints by assay context; no training or scoring.

Historical v1/v2 artifacts stay unchanged. V2's five-record 'strict' pool is
retained as a provenance list, not a single comparable five-record ranking.
"""
import copy
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/abeta_pairs_panel_v3'
V1 = ROOT / 'experiments/abeta_spr_panel_v1/panel.json'
V2 = ROOT / 'experiments/abeta_pairs_panel_v2/panel.json'
HISTORICAL = [V1, V2,
    ROOT / 'results/target_conditioned_abeta_spr_v1/evaluation.json',
    ROOT / 'results/target_conditioned_abeta_pairs_v2/evaluation.json']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def endpoint(status, point=None, lower=None, upper=None, max_tested=None):
    """KD in nM; unbounded pKD endpoints use null, not invented numbers.

    A reported experimental range is not a confidence interval. Undetected
    response alone supplies no numeric KD bound without a detection model.
    """
    supplied = [x for x in (point, lower, upper, max_tested) if x is not None]
    if any(not math.isfinite(x) or x <= 0 for x in supplied):
        raise ValueError('Endpoint numbers must be finite and positive')
    value = {'status': status, 'KD_nM': None, 'KD_lower_nM': None, 'KD_upper_nM': None,
             'pKD_point': None, 'pKD_lower': None, 'pKD_upper': None,
             'pKD_lower_inclusive': None, 'pKD_upper_inclusive': None,
             'max_tested_nM': max_tested, 'usable_for_point_ranking': False}
    if status == 'point_estimate':
        if point is None or lower is not None or upper is not None:
            raise ValueError('Point estimate needs exactly one point value')
        value.update(KD_nM=point, pKD_point=9-math.log10(point), usable_for_point_ranking=True)
    elif status == 'reported_range':
        if point is not None or lower is None or upper is None or lower > upper:
            raise ValueError('Reported range needs ordered finite endpoints and no midpoint')
        value.update(KD_lower_nM=lower, KD_upper_nM=upper,
                     pKD_lower=9-math.log10(upper), pKD_upper=9-math.log10(lower),
                     pKD_lower_inclusive=True, pKD_upper_inclusive=True)
    elif status == 'lower_bound':
        if lower is None or point is not None or upper is not None:
            raise ValueError('Lower bound needs a lower limit only')
        value.update(KD_lower_nM=lower, pKD_upper=9-math.log10(lower), pKD_upper_inclusive=False)
    elif status == 'not_detected':
        if any(x is not None for x in (point, lower, upper)):
            raise ValueError('Do not infer KD from undetected binding')
    else:
        raise ValueError(f'Unknown endpoint status: {status}')
    return value


def write_once(path, text):
    if path.exists():
        if path.read_bytes() != text.encode('utf-8'):
            raise ValueError(f'Existing v3 output differs: {path}; use a new version')
    else:
        path.write_text(text, encoding='utf-8', newline='')


def main():
    before = {str(p.relative_to(ROOT)): digest(p) for p in HISTORICAL}
    old = json.loads(V1.read_text(encoding='utf-8'))
    panel = json.loads(V2.read_text(encoding='utf-8'))
    pairs = []
    for original in panel['pairs']:
        pair = copy.deepcopy(original)
        pair.pop('include', None)
        pair['historical_tier'] = pair.pop('tier', None)
        m = pair['measurement']
        pid = pair['pair_id']
        if pid.startswith('piechotta_'):
            species = 'mouse' if 'murine' in pid else 'human'
            group = f'piechotta2017_SPR_captured_intact_IgG_{species}_pE3_18'
            m['format'] = 'captured intact murine IgG; peptide analyte'
            orientation = 'anti-mouse capture -> intact antibody; soluble peptide analyte'
            antibody_valency = 2
            source = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC5535044/'
            locator = 'Table 1; Methods: Surface plasmon resonance; Table 2 crystal constructs'
            review = 'assay verified; approximate crystal/assay constructs retained explicitly'
        elif pid == 'three_d6_abeta1_40':
            group = 'arndt2018_SPR_Fab_over_Abeta1_40_biotin'
            orientation = 'immobilized Abeta1-40-biotin; Fab analyte'
            antibody_valency = 1
            source = 'https://www.nature.com/articles/s41598-018-24501-0'
            locator = 'Table 2; Figure 2'
            review = 'assay verified; C-terminal biotin retained as a construct difference'
        elif pid in ('aducanumab_abeta1_11', 'gantenerumab_abeta1_11'):
            group = 'arndt2018_MST_Fab_Abeta1_16'
            orientation = 'solution MST'
            antibody_valency = 1
            source = 'https://www.nature.com/articles/s41598-018-24501-0'
            locator = 'Results: affinity and avidity; Figure S3'
            review = 'assay verified; crystallized 1-11 differs from measured 1-16'
        else:
            group = f'review_only_{pid}'
            orientation, antibody_valency = 'requires source-level verification', None
            source = 'https://doi.org/' + pair['study']['doi']
            locator = 'historical v2 locator; detailed conditions require verification'
            review = 'reference inventory only; excluded from matched ranking'
        normalized = endpoint(m['KD_status'], point=m.get('KD_nM'))
        if pid == 'crenezumab_abeta11_25':
            normalized = endpoint('reported_range', lower=3.0, upper=5.0)
            normalized['range_semantics'] = 'reported experimental variation; not a confidence interval'
            m['historical_v2_midpoint_nM'] = m.pop('KD_nM')
            m['KD_status'] = 'reported_range'
            m['KD_range_nM'] = [3.0, 5.0]
            pair['antigen']['measured_construct'] = 'multiple soluble epitope-containing A-beta fragments; range not assigned to a single exact construct'
            orientation = 'immobilized A-beta; range reported for intact IgG4'
            antibody_valency = 2
            locator = 'Results: 3.0-5.0 nM monomer range; Methods: SPR; crystallization construct is modified Fab'
            review = 'range verified; do not equate intact IgG4 range with a single Fab/11-28 experiment'
        pair['measurement'] = m
        pair['endpoint'] = normalized
        pair['assay_context'] = {'group_id': group, 'orientation': orientation,
                                 'antibody_valency': antibody_valency,
                                 'source': source, 'source_locator': locator, 'review': review}
        pair['legacy_strict_member'] = pid in panel['pools']['strict']
        pair['eligible_for_matched_group_description'] = not group.startswith('review_only_')
        pair['exposure'] = 'labels and historical model predictions already exposed; development only'
        spec = pair['structure']
        if digest(ROOT / spec['path']) != spec['sha256']:
            raise ValueError(f'Structure checksum mismatch: {pid}')
        pairs.append(pair)

    inventory = []
    linked = {(int(p['antibody']['name'][2:]), 'mouse' if 'murine' in p['pair_id'] else 'human'): p
              for p in pairs if p['pair_id'].startswith('piechotta_')}
    for row in old['rows']:
        e = endpoint(row['KD_status'], point=row['KD_nM'], lower=row['KD_lower_bound_nM'],
                     max_tested=row['ND_max_tested_nM'])
        modified = row['N_terminal_pyroglutamate']
        linked_pair = linked.get((row['clone'], row['species'])) if modified else None
        inventory.append({'record_id': f"piechotta_c{row['clone']}_{row['species']}_{'pE' if modified else ''}{row['start']}_{row['end']}",
                          'pair_id': linked_pair['pair_id'] if linked_pair else None,
                          'study_doi': old['doi'], 'antibody': f"c#{row['clone']}",
                          'measured_construct': f"{row['species']} Abeta {'pE' if modified else ''}{row['start']}-{row['end']}",
                          'assay': 'SPR', 'antibody_format': 'captured intact murine IgG',
                          'structure_link_available': linked_pair is not None,
                          'source_locator': 'Table 1; dash footnote; Methods: SPR', **e})
    for pair in pairs:
        if not pair['pair_id'].startswith('piechotta_'):
            inventory.append({'record_id': pair['pair_id'], 'pair_id': pair['pair_id'],
                              'study_doi': pair['study']['doi'], 'antibody': pair['antibody']['name'],
                              'measured_construct': pair['antigen']['measured_construct'],
                              'assay': pair['measurement']['assay'], 'antibody_format': pair['measurement']['format'],
                              'structure_link_available': True,
                              'source_locator': pair['assay_context']['source_locator'], **pair['endpoint']})

    matched = {}
    for pair in pairs:
        if pair['eligible_for_matched_group_description']:
            matched.setdefault(pair['assay_context']['group_id'], []).append(pair['pair_id'])
    legacy_five_groups = {key: [pid for pid in ids if pid in panel['pools']['strict']]
                          for key, ids in matched.items()}
    legacy_five_groups = {k: v for k, v in legacy_five_groups.items() if v}
    payload = {
        'schema': 'abeta_matched_endpoint_inventory_v3',
        'classification': 'exposed_development_curation_not_new_validation',
        'model_fit_performed': False, 'scoring_performed': False,
        'historical_input_sha256': before,
        'legacy_priority_five': panel['pools']['strict'],
        'legacy_five_split_by_condition': legacy_five_groups,
        'matched_assay_groups': matched,
        'single_homogeneous_five_pair_pool_available': False,
        'global_cross_group_ranking_allowed': False,
        'exact_crystal_assay_construct_match_required_separately': True,
        'pairs': pairs, 'endpoint_inventory': inventory,
        'endpoint_status_counts': dict(Counter(r['status'] for r in inventory)),
        'interpretation': [
            'Matched assay grouping is not proof of identical molecular constructs or absence of avidity.',
            'The legacy five split into groups of 3, 1, 1; do not compute one pooled strongest binder.',
            'Intervals are retained without a midpoint; ND is not a KD bound.',
            'A-beta v1 four records are included in v2; these are not independent replications.',
        ],
    }
    if before != {str(p.relative_to(ROOT)): digest(p) for p in HISTORICAL}:
        raise ValueError('Historical input changed during curation')
    payload['historical_inputs_unchanged'] = True
    OUT.mkdir(parents=True, exist_ok=True)
    write_once(OUT/'panel.json', json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    columns = list(dict.fromkeys(k for row in inventory for k in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(inventory)
    write_once(OUT/'ENDPOINTS.csv', stream.getvalue())
    print(json.dumps({'pairs': len(pairs), 'endpoint_records': len(inventory),
                      'status_counts': payload['endpoint_status_counts'],
                      'legacy_five_group_sizes': [len(v) for v in legacy_five_groups.values()],
                      'historical_inputs_unchanged': True}, indent=2))


if __name__ == '__main__':
    main()
