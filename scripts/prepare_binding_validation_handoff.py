"""Prepare an auditable external-assay handoff; never infer wet-lab results.

Legacy sequence files remain unchanged. Variable-domain-only scFv sequences
are explicit proposals requiring laboratory review before any synthesis.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/wetlab_bli_v2_20261118'
SOURCES = {
    'proteinmpnn': 'results/design_v1_20261101/order_list_v1.csv',
    'antifold': 'experiments/wetlab_bli_v1/antifold_arm_order_list.csv',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    constructs, audits, fasta = [], [], []
    seen = set()
    for arm, relative in SOURCES.items():
        with (ROOT/relative).open(encoding='utf-8-sig', newline='') as handle:
            records = list(csv.DictReader(handle))
        for row in records:
            key = arm+':'+row['design_id']
            if key in seen:
                raise ValueError('Duplicate arm/sample key '+key)
            seen.add(key)
            heavy, light = row['fab_vh_seq'], row['fab_vl_seq']
            h_anchor, l_anchor = 'WGQGTLVTVSS', 'FGQGTKVEIK'
            if heavy.count(h_anchor) != 1 or light.count(l_anchor) != 1:
                raise ValueError('Variable-domain boundary requires manual review: '+key)
            h_end = heavy.index(h_anchor)+len(h_anchor)
            l_end = light.index(l_anchor)+len(l_anchor)
            vh, vl = heavy[:h_end], light[:l_end]
            proposal = vh+'GGGGSGGGGSGGGGS'+vl+'HHHHHH'
            if heavy.count(row['h3']) != 1 or proposal.count(row['h3']) != 1:
                raise ValueError('H3 does not map uniquely '+key)
            # Source scFv takes 130 heavy-chain residues and 115 light-chain residues,
            # retaining partial constant-region tails. Do not silently call it approved.
            expected_legacy = heavy[:130]+'GGGGSGGGGSGGGGS'+light[:115]+'HHHHHH'
            if expected_legacy != row['scfv_seq']:
                raise ValueError('Unexpected legacy construct '+key)
            constructs.append({
                'arm':arm, 'sample_id':row['design_id'], 'role':row['role'], 'h3':row['h3'],
                'source_csv':relative, 'source_sha256':digest(ROOT/relative),
                'legacy_scfv_aa':len(row['scfv_seq']), 'proposed_vh_aa':len(vh),
                'proposed_vl_aa':len(vl), 'proposed_scfv_aa':len(proposal),
                'proposal_sha256':hashlib.sha256(proposal.encode()).hexdigest(),
                'construct_approved':'pending_laboratory_review',
            })
            audits.append({'arm':arm, 'sample_id':row['design_id'],
                           'legacy_heavy_tail_after_VH':heavy[h_end:130],
                           'legacy_light_tail_after_VL':light[l_end:115],
                           'issue':'partial_constant_region_tails_in_legacy_scfv',
                           'resolution':'variable_only_proposal_created; laboratory_review_required'})
            fasta.extend([f'>{arm}|{row["design_id"]}|PROPOSAL_NOT_APPROVED|VH{len(vh)}_GS15_VL{len(vl)}_His6', proposal])
    write_csv(OUT/'selected_constructs.csv', list(constructs[0]), constructs)
    write_csv(OUT/'sequence_boundary_audit.csv', list(audits[0]), audits)
    (OUT/'scfv_proposals_PENDING_REVIEW.fasta').write_text('\n'.join(fasta)+'\n',encoding='utf-8')
    receipts = [{k:row.get(k,'') for k in ['arm','sample_id','role','h3']} |
                {k:'' for k in ['approved_construct_sha256','expression_format','laboratory_id','synthesis_receipt','expression_qc','monomer_qc','measured','raw_data_path','result_status','notes']}
                for row in constructs]
    write_csv(OUT/'sample_receipts_TO_FILL.csv', list(receipts[0]), receipts)
    measurement_fields = ['run_id','arm','sample_id','construct_sha256','target_id','negative_control_id',
                          'concentration_nM','replicate','sensor_id','response_nm','kon_M_inv_s_inv',
                          'koff_s_inv','Kd_nM','fit_model','fit_qc','raw_data_file','raw_data_sha256','notes']
    write_csv(OUT/'measurements_TO_FILL.csv', measurement_fields, [])
    control_fields = ['control_id','control_role','identity','source_or_lot','same_batch_as_designs','qc_receipt','status']
    write_csv(OUT/'controls_TO_CONFIRM.csv', control_fields, [
        dict(zip(control_fields,['4HIX-native','native_reference','4HIX antibody format to be confirmed','','','','pending'])),
        dict(zip(control_fields,['4HIX-H3scramble','composition_matched_counterfactual','saved scrambled H3','','','','pending; not an established non-binder'])),
        dict(zip(control_fields,['unrelated_antibody','experimental_negative','to be selected by laboratory','','','','missing'])),
        dict(zip(control_fields,['blank_reference','reference_subtraction','to be specified by laboratory','','','','pending'])),
    ])
    status = {
        'schema_version':1, 'date':'2026-11-18', 'stage':'pre_assay_handoff_pending_laboratory_and_construct_review',
        'laboratory_contact':None, 'synthesis_arranged':None, 'assay_arranged':None,
        'selected_arm_sample_entries':len(constructs), 'selected_unique_sample_ids':len({r['sample_id'] for r in constructs}),
        'designs_by_arm':{arm:sum(r['arm']==arm and r['role']=='design' for r in constructs) for arm in SOURCES},
        'legacy_constructs_with_partial_constant_region_tails':len(audits),
        'proposed_construct_length_aa':sorted({r['proposed_scfv_aa'] for r in constructs}),
        'proposal_sequences_approved':False, 'wetlab_performed':False, 'new_binding_evidence':False,
        'results_count':0, 'sources':{p:digest(ROOT/p) for p in SOURCES.values()},
        'blocking_items':['laboratory/contact and assay access pending',
                          'laboratory review of variable-domain boundaries and expression format',
                          'matched unrelated-antibody negative control not yet selected',
                          'facility-reviewed assay, fitting and specificity criteria',
                          'synthesis/expression receipts and raw measurement files absent'],
        'claim_boundary':'Candidate selection and proposed sequences only. No synthesis, expression, binding hit, measured Kd, or hit rate is established.',
    }
    (OUT/'handoff_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'README.md').write_text('''# 4HIX 候选结合验证交付包

日期：2026-11-18。当前为送检前准备；实验单位、负责人、合成与测量安排均待定。
本包包括 ProteinMPNN 首批 8 条设计和 AntiFold 首批 10 条设计，并分别保留 native 与组成打乱对照。
两臂合计 22 个样本条目、20 个不同样本 ID；native/scramble 在两臂各列一次，不增加独立样本数。

## 本轮核对发现

旧 266 aa scFv 使用固定的 heavy 前 130 aa 和 light 前 115 aa，包含 VH 后的 ASTKGPSVFPLA 与 VL 后的 RTV 部分常数区尾段。
这影响全部 22 个条目，不能直接认定为已审核的表达构建。
本包另给出按保存序列 J 区末端边界截取的 VH118、VL112、GS15、His6 共 251 aa 建议序列；没有改变 H3 或既有生成结果。
这些是待实验方确认的构建建议，不是已批准的合成单。旧序列、候选选择和全部源文件保持原样以便追溯。

## 实验方需确认

先审核可变区边界、表达格式、标签和天然参考是否能在同批条件下正常工作，再确定合成与测量安排。
无关抗体实验阴性仍需选定。H3 scramble 是组成匹配反事实，不能预设其不结合；其信号高也不能单独宣布设计不具特异性。
旧 v1 的两浓度筛查和数值阈值仅为草案，未通过实际数据校准；实验方需要在测量前确认适用的检测限、拟合质量标准和独立反筛方案。
低于检测限、样本质量不足、实验无效、有效阴性和可量化结合应分别记录。
不将固定 chi-square 数字跨仪器套用，也不强制所有曲线接受 1:1 拟合；模型、单位、残差和不确定性需随原始曲线保存。
新的预定判据应在取得结果前另存带日期的版本。原 v1 方案不得被当作已验证规程。

## 数据与报告

selected_constructs.csv 记录每个样本的来源哈希与待确认状态；sequence_boundary_audit.csv 记录旧构建尾段。
scfv_proposals_PENDING_REVIEW.fasta 为建议序列；未经实验方确认不可标记为已批准或已合成。
sample_receipts_TO_FILL.csv 用于回填合成、表达、单体质量及可测性分母；measurements_TO_FILL.csv 当前仅有表头，没有虚构测量值。
测量主键使用 run_id、arm、sample_id、target_id、concentration_nM、replicate，避免两臂共享对照被混记。
kon 单位为 M^-1 s^-1，koff 为 s^-1，Kd 为 nM，响应 nm 与浓度 nM 严格区分。
原始曲线、批次、参考扣除方法、失败记录和文件哈希应随数据保存。未报告的结果保持空值，不填零。
报告必须保留“拟合成→已合成→表达成功→可溶单体→可测→量化结合”的各级分母。

## 交付边界

当前没有新湿实验、没有新设计结合体、没有实测 Kd，也没有可报告命中率。
计算似然、ECLS、PAE 或复合物置信度均不能填入实验结果栏。
本包准备完毕不代表合成订单已提交、仪器预约已完成或实验已执行。
''',encoding='utf-8')
    entries = []
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name not in {'MANIFEST.json','binding_validation_handoff.zip'}:
            entries.append({'path':path.name,'bytes':path.stat().st_size,'sha256':digest(path)})
    manifest = {'schema_version':1,'stage':status['stage'],'files':entries}
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    archive = OUT/'binding_validation_handoff.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in [*(r['path'] for r in entries),'MANIFEST.json']:
            info = zipfile.ZipInfo(name,(2026,11,18,0,0,0)); info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info,(OUT/name).read_bytes())
    with zipfile.ZipFile(archive) as z:
        for row in entries:
            assert hashlib.sha256(z.read(row['path'])).hexdigest() == row['sha256']
    print(json.dumps({**{k:status[k] for k in ['stage','designs_by_arm','results_count','legacy_constructs_with_partial_constant_region_tails']},'archive_sha256':digest(archive)},indent=2))


if __name__ == '__main__':
    build()
