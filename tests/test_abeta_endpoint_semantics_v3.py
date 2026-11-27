import json
import math

import pytest

from scripts.prepare_abeta_matched_panel_v3 import OUT, endpoint, write_once


def test_point_converts_nm_without_a_second_logarithm():
    result = endpoint('point_estimate', point=10.0)
    assert result['pKD_point'] == 8.0
    assert result['usable_for_point_ranking']


def test_reported_range_reverses_bounds_without_midpoint():
    result = endpoint('reported_range', lower=3.0, upper=5.0)
    assert result['pKD_lower'] == pytest.approx(9-math.log10(5))
    assert result['pKD_upper'] == pytest.approx(9-math.log10(3))
    assert result['KD_nM'] is None
    assert result['pKD_point'] is None
    assert not result['usable_for_point_ranking']


def test_kd_lower_limit_becomes_open_pkd_upper_limit():
    result = endpoint('lower_bound', lower=30000.0)
    assert result['pKD_upper'] == pytest.approx(9-math.log10(30000))
    assert result['pKD_upper_inclusive'] is False
    assert result['pKD_lower'] is None


def test_undetected_is_not_a_kd_lower_bound():
    result = endpoint('not_detected', max_tested=1000.0)
    assert result['max_tested_nM'] == 1000
    assert result['KD_lower_nM'] is None
    assert result['pKD_upper'] is None
    with pytest.raises(ValueError, match='Do not infer KD'):
        endpoint('not_detected', lower=1000.0, max_tested=1000.0)


@pytest.mark.parametrize('kwargs', [
    {'status': 'point_estimate', 'point': 0},
    {'status': 'point_estimate', 'point': float('nan')},
    {'status': 'reported_range', 'lower': 5, 'upper': 3},
    {'status': 'reported_range', 'lower': 3, 'upper': 5, 'point': 4},
])
def test_invalid_or_invented_values_raise(kwargs):
    with pytest.raises(ValueError):
        endpoint(**kwargs)


def test_curated_five_are_grouped_and_censoring_preserved():
    if not (OUT/'panel.json').exists():
        pytest.skip('Local v3 inventory unavailable')
    panel = json.loads((OUT/'panel.json').read_text(encoding='utf-8'))
    assert sorted(len(v) for v in panel['legacy_five_split_by_condition'].values()) == [1, 1, 3]
    assert not panel['global_cross_group_ranking_allowed']
    assert panel['endpoint_status_counts'] == {
        'point_estimate': 16, 'lower_bound': 3, 'not_detected': 7, 'reported_range': 1,
    }
    crene = next(p for p in panel['pairs'] if p['pair_id'] == 'crenezumab_abeta11_25')
    assert crene['endpoint']['KD_nM'] is None
    assert crene['measurement']['historical_v2_midpoint_nM'] == 4.0
    assert panel['historical_inputs_unchanged']


def test_csv_reproduction_preserves_line_endings(tmp_path):
    path = tmp_path/'endpoint.csv'
    csv_text = 'status,KD_nM\r\nnot_detected,\r\n'
    write_once(path, csv_text)
    write_once(path, csv_text)
    with pytest.raises(ValueError, match='Existing v3 output differs'):
        write_once(path, 'status,KD_nM\r\nnot_detected,1000\r\n')
