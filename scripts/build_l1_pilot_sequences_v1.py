"""Emit the L1 pilot H3 sequence sheet (FASTA + provenance JSON) for the
feasibility request. Sources: the frozen pool (data/cr9114_teo2023_v1/pool.json)
and the Zenodo quality table (data/cr9114_teo2023_v1/kd_quality.csv) for the
external 22-mer. Full gHC/gLC backbone sequences are deliberately NOT asserted
here; their identity check belongs to the experimental side (bridge draft sec 2.1).
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/cross_assay_calibration_v1'
POOL = ROOT/'data/cr9114_teo2023_v1/pool.json'
QUALITY = ROOT/'data/cr9114_teo2023_v1/kd_quality.csv'

IDS = ['CR9114_WT', 'CR9114_D13E', 'CR9114_D13Q', 'AB826546.1', 'MK900817.1']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    pool = {v['variant_id']: v for v in json.loads(POOL.read_text())['variants']}
    quality = {r['ID']: r for r in csv.DictReader(open(QUALITY, newline='', encoding='utf-8-sig'))}
    entries = []
    for vid in IDS:
        v = pool[vid]
        entries.append({'variant_id': vid, 'h3_length': len(v['sequence']),
                        'h3_sequence': v['sequence'], 'kd_nM_pool': v['kd_nM'],
                        'in_frozen_pool': True})
    q = quality['MN283038.1']
    entries.append({'variant_id': 'MN283038.1', 'h3_length': len(q['seq']),
                    'h3_sequence': q['seq'], 'kd_nM_zenodo': float(q['Kd'])*1e9,
                    'in_frozen_pool': False, 'note': 'external discordance control; graft onto gHC backbone per Teo Figure S4E'})

    fasta = []
    for e in entries:
        fasta.append('>%s len=%d %s' % (e['variant_id'], e['h3_length'],
                                        'frozen_pool' if e['in_frozen_pool'] else 'external_zenodo'))
        fasta.append(e['h3_sequence'])
    (OUT/'L1_PILOT_H3_SEQUENCES.fasta').write_text('\n'.join(fasta)+'\n', encoding='utf-8')

    payload = {
        'schema': 'l1_pilot_sequences_v1',
        'purpose': 'H3 sequences for the L1 pilot feasibility request; backbones are lab-side choices (identity check per bridge draft sec 2.1)',
        'sources': {'pool_sha256': sha(POOL), 'quality_sha256': sha(QUALITY)},
        'entries': entries,
    }
    (OUT/'L1_PILOT_H3_SEQUENCES.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(OUT/'L1_PILOT_H3_SEQUENCES.fasta')
    for e in entries:
        print('  %-14s len=%2d %s' % (e['variant_id'], e['h3_length'], e['h3_sequence']))


if __name__ == '__main__':
    main()
