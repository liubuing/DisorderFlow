# PAE-v2 置信度校准预注册 v1（序列共折叠三模型）

状态：**frozen_before_scoring**，2026-11-14。机器可读副本：
`results/pae_v2_confcal_v1/preregistration.json`。本文件在任何模型预测
（Boltz-2 / AF2-multimer-v3 / Chai-1）运行之前冻结；冻结后不得修改规则，
只能追加运行记录。

## 问题

序列共折叠模型的界面置信度（不提供任何结构模板、不提供真实 MSA）能否把
**实测结合变体**与**实测非结合变体**区分开？三个模型分别给出多大程度的
区分力，其置信度分数彼此相关性如何？

这是对 PAE 线 v4/v20 核心局限（"旧评估消费 AF2 输出坐标，不建立 pre-AF2
筛选"）的直接修正：本研究的全部输入只有序列。

## 面板（资格规则先于任何选择）

来源：AbBiBench Antibody_Binding_Benchmark_Dataset revision
`556fd6913aa231c0d342a8658818be8f963fd582`（全部 CSV 已与 acquisition
receipts sha256 核验一致，2026-11-14）。

资格规则（自动应用，不做人工挑选）：
1. 靶点 CSV 已本地获取且 receipt sha256 匹配；
2. 在 `data/abbibench_structural_audit_v1/structural_manifest.json` 中有
   结构实例（提供抗原链 ID 与序列）；
3. 变体行数 ≥ 200；
4. 分数可解析为浮点（按 endpoint dictionary：仅做 rank 用途，
   `higher_is_better_benchmark_declared_not_numerically_verified`）。

入选靶点（4 个）：

| 靶点 | 结构实例 | 抗原链 | 行数 | 测量类型 |
|---|---|---|---:|---|
| 1mlc | ABB002 | E | 1,229 | selection_enrichment |
| 1n8z | ABB003 | C | 419 | Kd affinity assay |
| 2fjg | ABB004 | V | 2,223 | selection_enrichment |
| 4fqi_h1 | ABB006 | A,B | 65,094 | yeast_display_titration |

被规则排除：1mhp_LC（69 行 < 200）；3gbn、4d5_her2、5a12、g6、AAYL 系列
（CSV 未获取或无结构实例）。

## 臂（每靶点，确定性构建）

- **binder 臂**：按 `binding_score` 降序取前 25（score ≈ 9 − log10 KD_nM，
  高 = 强结合；单调变换不影响排名）；
- **non-binder 臂**：升序取后 25；
- 平分按 (heavy, light) 序列字典序决胜（确定性）；
- 按 (heavy, light) 全序列去重后再取臂；
- 4 靶点 × 50 = **200 个预测对象 / 每模型**。

## 模型与输入（pre-AF2 筛选定义）

三模型输入一律为**纯序列**：变体重链 + 变体轻链（CSV 提供）+ 抗原链序列
（structural manifest 提供）。无模板、无结构文件输入、无 MSA（Boltz-2 用
仅查询 a3m；AF2 用 single-sequence 模式；Chai-1 用无 MSA 模式）。

| 模型 | 环境 | 指标 |
|---|---|---|
| Boltz-2 (2.2.1, `--no_kernels`) | `venv_wsl_boltz` | iptm, ptm, complex_plddt, complex_ipae/pde, pair_chains_iptm, protein_iptm |
| AF2-multimer v3 model_1（现有 WSL runner，单序列模式） | `venv_wsl` | ipTM, 接口 PAE 均值, pLDDT |
| Chai-1 (chai-lab) | `venv_wsl_chai` | 其输出置信度集（与上面对齐映射） |

## 主终点与决策规则（预注册）

主终点：**每模型 pooled AUROC（binder vs non-binder）**，靶点聚类
bootstrap 95% CI（B=2000，按靶点重采样），外加每靶点 AUROC。

| 结果 | 规则 | 解释 |
|---|---|---|
| 区分力建立 | pooled AUROC ≥ 0.70 且 CI 下限 > 0.60 且 ≥3/4 靶点 AUROC > 0.6 | 该模型的序列共折叠置信度具有 pre-screen 判别力（仍非亲和力预测） |
| 描述性 | 方向为正但未达上表 | 报告数字，不做工具性主张 |
| 阴性 | pooled AUROC ≤ 0.55 或方向翻转 | 记录为置信度不可用证据（与 AF2 ipTM 已知不可靠一致） |

次级：模型间分数 Spearman 相关；shuffle 臂对照（组成匹配打乱，沿用
`benchmark_h3_scorer_sanity.py::composition_shuffles` 协议）作为方法学参照，
不参与主终点。

## 功效说明（M7 教训）

200 个预测对象、4 个靶点聚类：80% 功效下最小可检测 AUROC ≈ 0.65–0.70
（粗算）。低于主规则的结果一律声明为描述性，不做显著性表述。

## Claim boundary

- 无湿实验；AbBiBench 标签仅 rank 用途（endpoint dictionary 政策）；
- 不主张亲和力预测、不主张设计能力；ECLS 冻结结果、PAE v30/冻结部署映射
  不受影响、不混写；
- 这是新线（pae_v2_confcal_v1），不接 v31 编号（M6：新线新名）；
- 若主规则通过，允许的表述上限是"序列共折叠置信度对实测 binder/non-binder
  具有排序区分力"，仍需独立面板复现才能做筛选工具主张。

## 运行记录（追加）

- 2026-11-14：预注册冻结；Chai-1 安装启动；Boltz-2 冒烟已完成（见
  `docs/BOLTZ2_DEPLOYMENT_20261114.md`）。
