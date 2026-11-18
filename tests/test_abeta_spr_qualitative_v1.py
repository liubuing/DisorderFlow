import json
import unittest
from pathlib import Path

import numpy as np

from modules.target_conditioned_ranker import features
from scripts.evaluate_target_conditioned_contact_control_v1 import partner_blind
from scripts.evaluate_target_conditioned_abeta_spr_v1 import h3_from_heavy


class AbetaQualitativeV1Tests(unittest.TestCase):
    def test_partner_blind_is_blind_to_antigen_identity(self):
        d = np.array([[4., 12.], [12., 4.]])
        a = partner_blind(features('AC', 'DE', d)['composition_contact'])
        b = partner_blind(features('AC', 'ED', d)['composition_contact'])
        np.testing.assert_array_equal(a, b)

    def test_antigen_identity_change_touches_only_typed_arm(self):
        d = np.array([[4., 12.], [12., 4.]])
        mapped = features('AC', 'EE', d)['composition_contact']
        other = features('AC', 'DE', d)['composition_contact']
        np.testing.assert_array_equal(partner_blind(mapped), partner_blind(other))
        self.assertFalse(np.array_equal(mapped, other))

    def test_h3_delimitation_reproduces_audit(self):
        manifest = Path(__file__).resolve().parents[1]/'data/abbibench_structural_audit_v1/structural_manifest.json'
        if not manifest.exists():
            self.skipTest('local structural manifest not available')
        for record in json.loads(manifest.read_text())['records']:
            self.assertEqual(h3_from_heavy(record['vh_sequence'])[0], record['cdr_h3_sequence'])


if __name__ == '__main__':
    unittest.main()
