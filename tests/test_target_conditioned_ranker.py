import unittest
import numpy as np
from modules.target_conditioned_ranker import features, fit_fixed
from scripts.evaluate_target_conditioned_ranker_v1 import metrics


class RankerTests(unittest.TestCase):
    def test_composition_fixed_but_pairing_changes(self):
        d = np.array([[4., 12.], [12., 4.]])
        first = features('AC', 'DE', d)
        changed = features('AC', 'ED', d)
        np.testing.assert_array_equal(first['composition'], changed['composition'])
        self.assertFalse(np.array_equal(first['composition_contact'], changed['composition_contact']))

    def test_pair_feature_invariant_to_consistent_reindexing(self):
        d = np.array([[4., 12.], [12., 4.]])
        np.testing.assert_array_equal(features('AC', 'DE', d)['composition_contact'],
                                      features('CA', 'DE', d[::-1])['composition_contact'])

    def test_constant_score_gets_chance_recall(self):
        result = metrics(np.arange(11.), np.zeros(11))
        self.assertIsNone(result['spearman'])
        self.assertAlmostEqual(result['top20_recall'], 3/11)

    def test_scaler_only_sees_training_data(self):
        model = fit_fixed(np.arange(6.).reshape(-1, 1), np.arange(6.))
        model.predict([[100000.]])
        self.assertEqual(model[0].mean_[0], 2.5)

    def test_no_contact_rejected(self):
        with self.assertRaises(ValueError):
            features('AC', 'DE', np.full((2, 2), 20.))


if __name__ == '__main__':
    unittest.main()
