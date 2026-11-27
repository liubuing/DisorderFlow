import unittest
import numpy as np
from scripts.compute_screening_power_v1 import ideal_power, permutation_metrics, holm


class ScreeningStatisticsTests(unittest.TestCase):
    def test_exact_top1_random_p(self):
        result = permutation_metrics([1,2,3,4,5], [1,2,3,4,5], ['a']*5, np.random.default_rng(0))
        self.assertAlmostEqual(result['global_uniform_pair_null']['top20_one_sided_p'], .2)
        self.assertAlmostEqual(result['global_uniform_pair_null']['spearman_one_sided_p'], 1/120)

    def test_constant_score_has_chance_recall(self):
        result = permutation_metrics([1,2,3,4,5], [0]*5, ['a']*5, np.random.default_rng(0))
        self.assertAlmostEqual(result['top20_recall'], .2)
        self.assertEqual(result['global_uniform_pair_null']['top20_one_sided_p'], 1.)

    def test_unique_study_blocks_leave_only_identity(self):
        result = permutation_metrics([1,2,3,4], [1,2,3,4], list('abcd'), np.random.default_rng(0))
        self.assertEqual(result['within_study_exchangeability_null']['draws'], 1)
        self.assertEqual(result['within_study_exchangeability_null']['spearman_one_sided_p'], 1.)

    def test_power_increases_and_controls_size(self):
        result = ideal_power(437, .05, [.25,.3,.4])
        self.assertLessEqual(result['actual_null_size'], .05)
        self.assertEqual(result['budget'], 88)
        self.assertTrue(all(a['power'] < b['power'] for a,b in zip(result['alternatives'], result['alternatives'][1:])))

    def test_holm_adjustment(self):
        np.testing.assert_allclose(holm([.01,.04,.03]), [.03,.06,.06])


if __name__ == '__main__':
    unittest.main()
