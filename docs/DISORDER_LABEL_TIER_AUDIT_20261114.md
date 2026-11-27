# Disorder 标签分级审计 —— 物理教师选型（2026-11-14）

> 性质：标签基础设施审计，不含训练结果、不含设计主张。冻结资产
> （`ECLS_SCOPE_FREEZE.yml`、temporal-final、PAE 冻结校准映射）不受影响；
> v4 主力 checkpoint 的训练谱系文件按原样保留。

## 1. 问题

`bfn_conformation_v5`（1,289 蛋白）的 disorder 标签 = 5 个 AF2 种子 Cα RMSF
的 `tanh(RMSF/2)`。V5.1 计划自设的解锁门是"对 solution-NMR 系综的中位
Spearman ≥ 0.30"。该门控是否通过、以及更强的教师是什么，本审计给出一并裁决。

## 2. 证据（全部来自库内已冻结审计，未新增模型结果）

| 教师 | 对照 | 中位 Spearman | n | 裁决 | 出处 |
|---|---|---:|---:|---|---|
| **AF2-seed RMSF（v5 标签）** | solution-NMR 系综 | **0.217** | 121 | **FAIL 门控 0.30 → verdict `rank_only`** | `data/confidence_conformation_v5/rmsf_calibration.md` |
| AF2-seed RMSF | 同上（IDP 注记子集） | 0.165 | 19 | 更弱 | 同上 |
| AF2 pLDDT | ATLAS 3×100 ns MD RMSF | 0.730（IQR 0.615–0.808） | 1,938 | 强排序信号 | `results/flex_a2_atlas_plddt_audit_v2/summary.json` |
| **ATLAS MD RMSF** | solution-NMR 系综 | **0.725** | 129 审计子集 | **pass_physical_label（门 0.30）** | `results/flex_a2_atlas_nmr_audit_v2/summary.json` |

结论：三个候选教师里 **ATLAS MD RMSF 是唯一同时通过 NMR 校准和大规模一致性
检验的物理教师**；AF2-seed RMSF 是最弱的一个。AF2 pLDDT（0.73）显著强于
AF2-seed RMSF（0.217），这与 M5 教训（弱标签烧训练周期）的机理一致：
单次预测的置信度编码了比种子间方差更多的柔性信息。

## 3. 决策（自本文件起生效）

1. **AF2-seed RMSF 降级**：保留 `rank_only` 用途，不再作为新训练的 disorder
   教师来源；`disorderflow/disorder_supervision.py` 不给新增权重（维持既有
   `rmsf_proxy` 0.55 档，且新证据不再生成该来源）。
2. **注册 `atlas_md_rmsf` 来源**：物理测量档，权重 **0.65**（与
   `nmr_ensemble_proxy` / `missing_density_proxy` 同档）。
3. **新监督集落盘**（v4 谱系不动，供下一次训练用）：
   - `data/disorder_supervision/train_afdb_atlas_v1.pkl`：828 序列 / 799 聚类
     / 121,074 监督残基（v3 为 120,749，+325 残基来自 ATLAS 匹配段）
   - `data/disorder_supervision/dev_afdb_atlas_v1.pkl`：97 序列 / 15,130 残基
   - 证据层：`data/disorder_supervision/atlas_md_rmsf_evidence_v1/{train,dev}.jsonl`
     （+ `audit.json`，RMSF 从 ATLAS 轨迹 featureId 解析原始 Å 值，
     transform `tanh(RMSF/2.0 Å)` 与旧标签同族，构建脚本
     `scripts/build/build_atlas_rmsf_evidence_v1.py`）
4. **下一个训练配置**指向 `*_afdb_atlas_v1.pkl`（配置名建议
   `bfn_disorder_v5_atlas_supervised.yml`，从当前主力 checkpoint 起步）。

## 4. 覆盖率诚实声明

ATLAS parsable 子集（2023-03-09 快照，1,938 条，在线 API 与本地快照字节一致）
与本项目人群的子串匹配覆盖率：

| 人群 | 匹配 |
|---|---|
| DisProt 监督集（train 828 / dev 97） | **14 / 2** |
| v5 构象集（1,289） | 11 |
| SAbDab 抗原（train 2,950） | 65 |

IDP 全长序列在 ATLAS 中天然稀少（MD 需要稳定折叠骨架），因此 ATLAS 的角色
是**物理锚点**而非覆盖率方案：在匹配处给最高置信物理证据，在其余处保持
DisProt 实验证据（1.0）主导。扩大物理覆盖需引入全库 ATLAS（~11,771 条）或
更长 MD 语料——列为后续项，不在本审计内执行。

## 5. Claim boundary

本文件只裁决"哪个教师物理有效"。不主张：任何模型 AUC 变化、设计收益、
CAID3 排名变化。下一次训练若换用 `*_afdb_atlas_v1.pkl`，其 dev 指标变化
属于模型结果，须另行预注册后才能引用。

## 6. 待办（移交）

- [ ] `bfn_disorder_v5_atlas_supervised.yml` 配置 + 从主力 checkpoint 微调
      （GPU 空闲时执行；与 M3 seed3 ep20 评估共用 3080 排队）
- [ ] 全库 ATLAS 索引探查（超出 parsable 的 ~9,800 条能否逐条取 analysis）
- [ ] SAbDab 抗原 65 条物理 RMSF 并入抗原条件查找表（与 metapredict 分档并存）
