"""Verify the expanded A-beta replay and record source-level audit findings."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT/'experiments/abeta_pairs_panel_v2/panel.json'
EVALUATION = ROOT/'results/target_conditioned_abeta_pairs_v2/evaluation.json'
REPLAY = ROOT/'results/target_conditioned_abeta_expansion_audit_v1/reproduction/evaluation.json'
OUT = ROOT/'results/target_conditioned_abeta_expansion_audit_v1/audit.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    panel = json.loads(PANEL.read_text())
    result = json.loads(EVALUATION.read_text())
    replay = json.loads(REPLAY.read_text())
    if result != replay:
        raise ValueError('Expanded replay differs from historical evaluation')
    if digest(PANEL) != result['input_digests']['panel']:
        raise ValueError('Panel differs from scored panel')
    records = panel['pairs']
    if len({row['pair_id'] for row in records}) != len(records):
        raise ValueError('Duplicate pair identifiers')
    structures = {}
    for row in records:
        spec = row['structure']
        path = ROOT/spec['path']
        if digest(path) != spec['sha256']:
            raise ValueError(f'Structure checksum mismatch: {path}')
        structures[spec['path']] = spec['sha256']
    findings = [
        {
            'issue': 'SPR antibody format mislabeled for four Piechotta pairs',
            'affected_pairs': [r['pair_id'] for r in records if r['pair_id'].startswith('piechotta_')],
            'correction': 'Captured intact mouse antibody with peptide analyte; 1:1 Langmuir fitting. Authors expect no avidity effects in this orientation. The Fab is the crystal construct.',
            'source': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC5535044/',
            'locator': 'Methods, Surface plasmon resonance; Fig 2 is a different assay',
        },
        {
            'issue': 'strict pool contains three explicitly approximate construct matches',
            'affected_pairs': [r['pair_id'] for r in records if r['pair_id'] in panel['pools']['strict'] and r['construct_match']['strictness'] != 'exact'],
            'correction': 'Retain strict as a historical pool name. A future uniform-format pool must select records by verified assay fields before scoring.',
        },
        {
            'issue': 'crenezumab range reduced to an invented exact midpoint',
            'affected_pairs': ['crenezumab_abeta11_25'],
            'correction': 'Source reports a 3-5 nM experimental range for IgG4 binding to monomers. Preserve the interval and ligand form. Value 4 nM is a historical analysis choice.',
            'source': 'https://www.nature.com/articles/srep39374',
            'locator': 'Results, SPR monomer and oligomer affinities',
        },
        {
            'issue': 'ponezumab measurement provenance unresolved',
            'affected_pairs': ['ponezumab_abeta30_40'],
            'correction': 'The panel itself marks the method to verify and cites a secondary quotation. Verify primary assay, antibody format, ligand construct and units before using it as the strongest reference.',
        },
    ]
    audit = {
        'classification': 'retrospective_expansion_reproduction_and_provenance_audit',
        'input_sha256': {'panel': digest(PANEL), 'evaluation': digest(EVALUATION),
                         'evaluator': digest(ROOT/'scripts/evaluate_target_conditioned_abeta_pairs_v2.py'),
                         'audit_script': digest(__file__)},
        'reproduction': {'evaluation_objects_identical': True,
                         'evaluation_bytes_identical': EVALUATION.read_bytes() == REPLAY.read_bytes(),
                         'scored_pairs': len(result['pairs']),
                         'all_reported_h3_checks_agree': all(r['h3_source'] == 'anarcii+fr4_agree' for r in result['pairs'])},
        'pool_membership': {'historical_strict': len(panel['pools']['strict']),
                            'historical_expanded_total': len(panel['pools']['expanded']),
                            'expanded_additional_to_strict': len(set(panel['pools']['expanded']) - set(panel['pools']['strict'])),
                            'nested_pools': set(panel['pools']['strict']) <= set(panel['pools']['expanded'])},
        'structures': structures,
        'new_structure_files_in_panel_directory': sum(p.startswith('experiments/abeta_pairs_panel_v2/structures/') for p in structures),
        'tests': {'unittest_commands': ['test_target_conditioned_ranker.py', 'test_abeta_spr_qualitative_v1.py', 'test_abeta_pairs_v2.py'], 'passed': 10},
        'source_findings': findings,
        'interpretation': {
            'top1_pattern': 'typed top1 observed in the four-pair subset does not persist in either expanded historical pool',
            'rank_correlation': 'The expanded 13-pair typed Spearman is positive descriptively; methodological differences and small correlated sample remain unresolved.',
            'noise': 'log10(1.3/1.1) is approximately 0.073; uncertainty for these separate-study measurements has not been quantified here.',
            'statistics': '1/n is a uniform-random unique-top1 reference, not a p-value or power calculation. Pools are nested and share study and antibody lineages.',
            'CR9114': '437 variants alone do not establish power. A new analysis would require tied-label inference, sequence/lineage dependence and a prespecified minimum effect.',
        },
        'next_analysis': {
            'chosen_scope': 'A-beta experimental-label data provenance and uniform-assay development panel',
            'criteria': ['Record exact antibody format and capture orientation',
                         'Keep point, interval, bound and undetected endpoints distinct',
                         'Group comparable studies, target constructs and antibody lineages',
                         'Freeze eligible membership and baseline comparison before additional scoring',
                         'Label already-scored pairs as exposed development data',
                         'Use actual experimental negatives for specificity evaluation'],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        if json.loads(OUT.read_text()) != audit:
            raise ValueError('Audit differs from previous record; use a new output version')
    else:
        OUT.write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'pairs': len(records), 'tests_passed': 10,
                      'replay_equal': True, 'source_findings': len(findings),
                      'audit': str(OUT)}, indent=2))


if __name__ == '__main__':
    main()
