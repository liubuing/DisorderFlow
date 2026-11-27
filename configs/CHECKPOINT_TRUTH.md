# Checkpoint 真相表

> 生成：2026-09-27。本文件是"哪个模型是当前真相"的唯一权威索引。
> 原则：改 checkpoint 指向时必须同步更新本表并留原值注释。

## 当前主力（日常设计/评分用）

| 用途 | 路径 | 指向它的配置 |
|---|---|---|
| App + CLI 通用 BFN 设计 | `logs/bfn_disorder_v4_afdb_supervised_2026_08_05__17_22_45_disorder_v4_balanced_long_s2032/checkpoints/best.pt` | `app_config.yaml → models.bfn.checkpoint`；`configs/demo_design.yml`（2026-09-27 纠偏，原值 v6_phase2_2026_05_18） |

覆盖方式：环境变量 `DISORDERFLOW_CHECKPOINT=/绝对路径/best.pt`（`get_bfn_ckpt()` 最高优先级）。

## 论文冻结资产（不可改动，只读）

| 资产 | 路径 | 说明 |
|---|---|---|
| PAE 代理三种子部署 | `logs/bfn_candidate_interface_multiscaffold_dual_sem_v2_2026_09_01__*/checkpoints/{1000,800,800}.pt` | 冻结校准映射在 `publication/candidate_interface_pae_deployment_v1.json`；PAE 当前目标为 PLOS Computational Biology，见 2026-09-30 期刊路由记录；ECLS 保留 Bioinformatics |
| ECLS 冻结结果 | `publication/ECLS_SCOPE_FREEZE.yml` + 结果文件 sha256 | 禁止 temporal-final 重跑 |

## 历史版本（不删，但不是"当前"）

| 模型 | 状态 |
|---|---|
| `logs/bfn_confidence_combined_v6_phase2_2026_05_18__14_05_03/` | 2026-05 置信度头早期版本；曾是 demo_design.yml 默认（2026-05-18 ~ 2026-09-27），已让位 |
| `logs/` 下其余 `bfn_*` 时间戳目录 | 演化档案；新任务一律从"当前主力"出发，不回退 |

## Disorder lookup 真相表（2026-11-14 新增）

背景：2026-11-14 去循环化审计发现，SAbDab 抗原无序档案存在两类无效来源——
V18 自蒸馏表（教师=学生循环）与"experimental"表（来源不可考，与 metapredict
CSV 中位相关仅 0.098）。消融脚本与 v2_fixed 配置已改指向下表"当前认可"条目。

| 状态 | 文件 | 来源 | 说明 |
|---|---|---|---|
| **当前认可（抗原条件注入用）** | `data/phase3_v5_1_routing_train_dev_v2/disorder_profile_{train,dev}_metapredict_v3.pkl` | metapredict 3.0.2 CPU，`scripts/build/build_external_disorder_lookup.py` 打包 | sha256 血缘 + `.audit.json`；train 2867 / dev 83 条；`residue_fraction≥0.5 = 1.5%`（抗原多为折叠域，预期内） |
| 当前认可（备用镜像） | `data/phase3_v5_1_routing_train_dev/disorder_profile_{train,dev}_metapredict_v3.pkl` | 同上（v1 划分） | ID 指纹与 v2 不同，二者取其一，勿混用 |
| 历史专用（仅 v4 主力训练谱系） | `data/disorder_supervision/train_afdb_balanced_v3.pkl` | disprot/mobidb 实验(1.0) + afdb_plddt_ordered_proxy(0.25) | 自注 `teacher_sources_are_ground_truth: false`；**2026-11-14 起新训练改用** `data/disorder_supervision/train_afdb_atlas_v1.pkl`（+atlas_md_rmsf 0.65 物理档），见 `docs/DISORDER_LABEL_TIER_AUDIT_20261114.md` |
| **弃用（历史配置只读引用）** | `data/sabdab_disorder_lookup.pkl` | V18 BFN 无序头自蒸馏（`scripts/build/build_disorder_lookup.py`） | 教师=学生循环；v18/v19/v20/v5_1_stage4-6 历史配置按原样保留为运行记录，**禁止新运行引用** |
| **已隔离** | `_archive_local/quarantine_unknown_provenance_20261114/sabdab_disorder_lookup_experimental.pkl` | 不可考 | 2026-07-30 生成，无构建脚本；见隔离目录 README |

规则（沿用下方总规则 1–3，另见总规则第 4 条）：

## 规则

1. 换主力模型 = 改 `app_config.yaml` + 本表记一行 + 原值注释留在被改的配置里。
2. 任何 config 里的 checkpoint 字段只允许指向"当前主力"或"论文冻结资产"，不允许第三种状态。
3. 疑惑时以本表为准；本表与实际不符时，以修表为第一动作。
4. 新训练/消融引用无序档案时，只允许指向 Disorder lookup 真相表"当前认可"条目；改指向必须更新该表并在被改文件留原值注释。
