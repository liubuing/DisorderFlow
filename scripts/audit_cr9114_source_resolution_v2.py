"""Resolve published S4 labels against released replicate tables; no model fit.

Reproduce joins/filtering/correlations in the authors' plot_CDRH3_QC.R, not
the frozen ranking evaluation. Keep expression and log10-KD distinct.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/cross_assay_calibration_v1/S4_RESOLUTION_AUDIT_v2_20261119.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    candidates = (ROOT/'teo2023_data', Path(tempfile.gettempdir())/'teo2023_data',
                  Path.home()/'AppData/Local/Temp/teo2023_data')
    default = next((p for p in candidates if len(list((p/'zen').glob(
        'nicwulab-CR9114_LC_CDRH3_screen-*'))) == 1), candidates[0])
    parser.add_argument('--source-dir', type=Path, default=default)
    args = parser.parse_args()
    source = args.source_dir
    repositories = list((source/'zen').glob('nicwulab-CR9114_LC_CDRH3_screen-*'))
    if len(repositories) != 1:
        raise ValueError('Provide one extracted pinned source repository')
    repository = repositories[0]
    files = {name: repository/'result'/name for name in (
        'CDRH3_express_table_summary.csv', 'CDRH3_KD_table_summary_rep.csv',
        'CDRH3_KD_table_summary_class.csv')}
    files['plot_QC_source'] = repository/'code/plot_CDRH3_QC.R'
    files['fit_source'] = repository/'code/CDRH3_Tite_seq_plot.Rmd'
    files['S3'] = ROOT/'data/cr9114_teo2023_v1/TableS3.xlsx'
    files['pool'] = ROOT/'data/cr9114_teo2023_v1/pool.json'
    files['source_xml'] = source/'teo_pmc.xml'
    frozen = {
        'evaluation': ROOT/'results/target_conditioned_cr9114_v1/evaluation.json',
        'prereg': ROOT/'docs/CR9114_H3_PANEL_PREREG_V1.md',
        'geometry': ROOT/'results/target_conditioned_cr9114_v1/geometry_sensitivity_v1.json',
    }
    before = {key: digest(path) for key, path in {**files, **frozen}.items()}
    a = pd.read_csv(files['CDRH3_express_table_summary.csv'])
    b = pd.read_csv(files['CDRH3_KD_table_summary_class.csv'])
    c = pd.read_csv(files['CDRH3_KD_table_summary_rep.csv'])
    if any(frame['ID'].duplicated().any() for frame in (a, b, c)):
        raise ValueError('Ambiguous source IDs')
    # dplyr inner_join with unspecified by uses all shared column names.
    keys = sorted(set(a) & set(b))
    joined = a.merge(b, on=keys, how='inner', validate='one_to_one')
    keys2 = sorted(set(joined) & set(c))
    joined = joined.merge(c, on=keys2, how='inner', validate='one_to_one')
    log_kd = np.log10(joined['Kd'])
    retained = joined[((log_kd < -8) & (joined['p.value'] < .2)) | (log_kd >= -8)]
    retained = retained[retained['avg_input_freq'] > 0]
    s3 = pd.read_excel(files['S3'], sheet_name='KD and expression scores')
    if set(retained['ID'].astype(str)) != set(s3['Variant ID'].astype(str)):
        raise ValueError('QC selection differs from Table S3')
    correlations = {}
    for name, x, y, logged in (
        ('expression', 'Exp_score_1', 'Exp_score_2', False),
        ('KD_log10', 'Kd.x', 'Kd.y', True),
    ):
        values = retained[[x, y]].copy()
        if logged:
            values = np.log10(values)
        values = values.replace([np.inf, -np.inf], np.nan).dropna()
        correlations[name] = {'n_complete_pairs': len(values),
                              'pearson_r': float(values.corr().iloc[0, 1])}
    if round(correlations['KD_log10']['pearson_r'], 2) != .61:
        raise ValueError('Released data do not reproduce S4B rounded label')
    if round(correlations['expression']['pearson_r'], 2) != .71:
        raise ValueError('Released data do not reproduce S4A rounded label')
    pool = json.loads(files['pool'].read_text())['variants']
    pool_by_id = {v['variant_id']: v for v in pool}
    quality = b.set_index('ID')
    fp = s3.loc[s3['Variant ID'].eq('MN283038.1')].iloc[0]
    if int(fp['Length']) != 22 or 'MN283038.1' in pool_by_id:
        raise ValueError('False-positive membership check failed')
    selected_ids = ['MN283038.1', 'AB826546.1', 'MK900817.1', 'CR9114_H3I']
    top = {r['variant_id'] for r in sorted(pool, key=lambda r: r['endpoint'], reverse=True)[:88]}
    record_checks = {}
    for variant_id in selected_ids:
        row = quality.loc[variant_id]
        record_checks[variant_id] = {
            'in_S3_2162': bool(s3['Variant ID'].eq(variant_id).any()),
            'in_frozen_pool': variant_id in pool_by_id,
            'in_observed_true_top88': variant_id in top,
            'length': int(row['CDRH3_len']), 'KD_M': float(row['Kd']),
            'KD_SE_M': float(row['Kd_SE']), 'SE_over_KD': float(row['Kd_SE']/row['Kd']),
            'KD_parameter_p_value': float(row['p.value']),
        }
    xml = files['source_xml'].read_text(encoding='utf-8')
    fit_code = files['fit_source'].read_text(encoding='utf-8')
    if not all(term in xml for term in ('phCMV3', 'pCTcon2_CR9114_GL')):
        raise ValueError('Published vector names absent from source XML')
    if 'filter(term=="Kd")' not in fit_code or 'tidy(nls(' not in fit_code:
        raise ValueError('Recheck interpretation of parameter p.value')
    payload = {
        'classification': 'source_label_resolution_and_input_quality_audit_not_new_validation',
        'source_doi': '10.1016/j.celrep.2023.113410',
        'correlations': correlations,
        'retained_source_rows': len(retained), 'retained_IDs_match_S3': True,
        'correlation_scope': 'authors QC selection; WT included at printed correlation step; pairwise finite values; KD log10 transformed',
        'citation_resolution': {'KD_S4B': .61, 'expression_S4A': .71,
                                'main_text_order_inconsistent_with_figures_and_released_data': True},
        'record_checks': record_checks,
        'p_value_semantics': 'broom::tidy(nls) parameter p.value for term Kd; not an omnibus residual fit-quality test or probability of true binding',
        'published_construct_details': {'Fab_vector': 'phCMV3',
                                        'display_vector': 'pCTcon2_CR9114_GL',
                                        'full_construct_sequence_or_map_identity_verified': False},
        'interpretation_limits': [
            'Low concentration coverage and short observation windows motivate identifiability checks, not a proven direction of bias.',
            'A clean titration fit plus soluble N.B. does not identify multivalency as the cause.',
            'Unknown orthogonal binding of top88 grafts does not make them validated negative controls.',
        ],
        'input_sha256': before, 'script_sha256': digest(Path(__file__)),
        'model_fitting_or_scoring_performed': False,
    }
    if before != {key: digest(path) for key, path in {**files, **frozen}.items()}:
        raise ValueError('Source or frozen file changed during audit')
    payload['source_and_frozen_files_unchanged'] = True
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        if json.loads(OUT.read_text(encoding='utf-8')) != payload:
            raise ValueError('Existing resolution differs; use a new version')
    else:
        OUT.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'correlations': correlations, 'records': record_checks,
                      'protected_files_unchanged': True}, indent=2))


if __name__ == '__main__':
    main()
