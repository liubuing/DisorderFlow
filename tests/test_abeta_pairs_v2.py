import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AbetaPairsV2Tests(unittest.TestCase):
    def test_draft_panel_schema(self):
        path = ROOT/'experiments/abeta_pairs_panel_v2/panel.json'
        if not path.exists():
            self.skipTest('v2 panel not present')
        panel = json.loads(path.read_text())
        self.assertEqual(panel.get('schema'), 'abeta_pairs_panel_v2')
        for pair in panel['pairs']:
            for key in ('pair_id', 'structure', 'measurement', 'construct_match', 'include'):
                self.assertIn(key, pair)
            for key in ('path', 'heavy_chain', 'antigen_chain'):
                self.assertIn(key, pair['structure'])
            self.assertIn(pair['measurement']['KD_status'],
                          ('point_estimate', 'lower_bound', 'not_detected'))
            self.assertIn(pair['construct_match']['strictness'], ('exact', 'approximate', 'mismatch'))

    def test_anarcii_fr4_agreement_on_audit_when_available(self):
        manifest = ROOT/'data/abbibench_structural_audit_v1/structural_manifest.json'
        if not manifest.exists():
            self.skipTest('local structural manifest not available')
        from scripts.evaluate_target_conditioned_abeta_pairs_v2 import anarcii_cdr3
        records = json.loads(manifest.read_text())['records']
        checked = 0
        for record in records:
            got = anarcii_cdr3(record['vh_sequence'])
            if got is None:
                continue
            self.assertEqual(got, record['cdr_h3_sequence'],
                             'anarcii/audit disagreement for %s' % record['instance'])
            checked += 1
        if checked == 0:
            self.skipTest('anarcii unavailable')


if __name__ == '__main__':
    unittest.main()
