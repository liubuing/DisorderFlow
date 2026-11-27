"""Pin the Teo 2023 CR9114 CDR-H3 table and derive the frozen evaluation pool.

Verifies the draft counts that the power calculation depends on:
- 437 candidates = length-14, standard-AA variants of Table S3 (2,162 rows)
- 207 parent+mutants (206 CR9114 single mutants + WT)
- 85 of the 207 inside the true top-20% (k = 88)
- class-baseline tie-averaged recall = 85/207 = 41.1%

Also reports exact duplicate sequences and near-sequence structure (Hamming
distances to WT) before the evaluation rules are frozen.
"""
import csv
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import openpyxl

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/cr9114_teo2023_v1'
XLSX_SRC = Path(r'C:/Users/34342/AppData/Local/Temp/teo2023_data/els-mmc4.xlsx')
CSV_SRC = Path(r'C:/Users/34342/AppData/Local/Temp/teo2023_data/zen/nicwulab-CR9114_LC_CDRH3_screen-6a1f040/result/CDRH3_KD_table_summary_class.csv')
XLSX_SHA = 'e41f7490c4432bb80773a877dc9f92faca4354dec23499da080fbbd25cb684ad'
STANDARD = set('ACDEFGHIKLMNPQRSTVWY')
PARENT_CLASSES = {'CR9114 mutant', 'WT'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sha(XLSX_SRC) != XLSX_SHA:
        raise ValueError('Table S3 xlsx checksum mismatch')
    shutil.copyfile(XLSX_SRC, OUT/'TableS3.xlsx')
    shutil.copyfile(CSV_SRC, OUT/'kd_quality.csv')

    rows = list(openpyxl.load_workbook(XLSX_SRC, read_only=True)['KD and expression scores'].iter_rows(values_only=True))
    header = [str(c).strip() for c in rows[0]]
    records = [dict(zip(header, r)) for r in rows[1:] if r[0] is not None]
    pool = [r for r in records if r['Length'] == 14 and r['Sequence'] and not set(str(r['Sequence'])) - STANDARD]

    with open(CSV_SRC, newline='', encoding='utf-8-sig') as f:
        quality = {r['ID']: r for r in csv.DictReader(f)}

    variants = []
    for r in pool:
        vid = str(r['Variant ID']).strip()
        log10kd = float(r['log10(KD)'])
        q = quality.get(vid, {})
        variants.append({
            'variant_id': vid,
            'class': str(r['Class']).strip(),
            'sequence': str(r['Sequence']).strip(),
            'length': int(r['Length']),
            'residue_98': str(r['Residue 98']).strip(),
            'express_score': float(r['Express score']) if r['Express score'] is not None else None,
            'log10_kd_M': log10kd,
            'endpoint': -log10kd,
            'kd_nM': 10.0**(log10kd+9.0),
            'kd_M': float(q['Kd']) if q.get('Kd') else None,
            'kd_se_M': float(q['Kd_SE']) if q.get('Kd_SE') else None,
            'p_value': float(q['p.value']) if q.get('p.value') else None,
        })
    variants.sort(key=lambda v: v['endpoint'], reverse=True)
    n = len(variants)
    k = math.ceil(n*0.2)
    classes = Counter(v['class'] for v in variants)
    parent = [v for v in variants if v['class'] in PARENT_CLASSES]
    top = variants[:k]
    parent_in_top = sum(1 for v in top if v['class'] in PARENT_CLASSES)
    class_recall = parent_in_top/len(parent)
    wt = [v for v in variants if v['class'] == 'WT']
    wt_seq = wt[0]['sequence'] if wt else None

    dup = Counter(v['sequence'] for v in variants)
    dups = {s: c for s, c in dup.items() if c > 1}
    hamming = Counter()
    if wt_seq:
        for v in variants:
            d = sum(a != b for a, b in zip(v['sequence'], wt_seq)) + abs(len(v['sequence'])-len(wt_seq))
            hamming[d] += 1
    single_mutants = [v for v in variants if v['class'] == 'CR9114 mutant' and wt_seq
                      and sum(a != b for a, b in zip(v['sequence'], wt_seq)) == 1]

    print('pool n = %d  (k = %d)' % (n, k))
    print('class counts:', dict(classes))
    print('parent+mutant n = %d' % len(parent))
    print('parent+mutant inside true top-%d = %d' % (k, parent_in_top))
    print('class-baseline tie-averaged recall = %d/%d = %.4f' % (parent_in_top, len(parent), class_recall))
    print('random expected recall = %d/%d = %.4f' % (k, n, k/n))
    print('exact duplicate sequences: %d groups' % len(dups))
    print('Hamming distance to WT:', dict(sorted(hamming.items())))
    print('single-mutant variants with exactly one substitution from WT: %d' % len(single_mutants))
    print('WT:', wt[0] if wt else 'MISSING')

    payload = {
        'schema': 'cr9114_pool_v1',
        'sources': {
            'xlsx': {'path': 'data/cr9114_teo2023_v1/TableS3.xlsx', 'sha256': sha(OUT/'TableS3.xlsx')},
            'kd_quality_csv': {'path': 'data/cr9114_teo2023_v1/kd_quality.csv', 'sha256': sha(OUT/'kd_quality.csv'),
                               'derived_from': 'Zenodo 8382109 nicwulab/CR9114_LC_CDRH3_screen v1.0.0'},
        },
        'policy': {
            'include': 'Length==14 and standard 20-AA sequence (threads onto the 14-residue 4FQI H3)',
            'exclude': {'length_ne_14': len(records)-len(pool)-14,
                        'nonstandard_deletion': 14},
            'endpoint': 'endpoint = -log10(kd_M) = 9 - log10(kd_nM); higher is stronger',
        },
        'counts': {'n': n, 'k': k, 'classes': dict(classes), 'parent_mutants': len(parent),
                   'parent_in_true_top': parent_in_top,
                   'class_baseline_recall': class_recall, 'random_recall': k/n,
                   'duplicate_sequence_groups': len(dups),
                   'hamming_to_wt': dict(sorted(hamming.items()))},
        'variants': variants,
    }
    (OUT/'pool.json').write_text(json.dumps(payload, indent=1, allow_nan=False)+'\n', encoding='utf-8')
    print('written:', OUT/'pool.json')


if __name__ == '__main__':
    main()
