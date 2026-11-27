# PAE-v2 置信度校准 —— 预注册终点结果（2026-11-15）

> 预注册：`docs/PAE_V2_CONFIDENCE_CALIBRATION_PREREG_V1.md`（frozen_before_scoring，
> 面板 sha256 见 preregistration.json）。本文件按预注册主终点报告，不做规则外探索。
> 无湿实验；AbBiBench 标签仅 rank 用途；非亲和力预测、非设计能力主张。

## 主终点：序列共折叠 ipTM 区分实测 binder vs non-binder（4 靶点 × 50+50，靶点聚类 bootstrap B=2000）

| 模型 | pooled AUROC | 95% CI | 1mlc | 1n8z | 2fjg | 4fqi_h1 | 预注册裁决 |
|---|---:|---|---:|---:|---:|---:|---|
| **Boltz-2** | **0.601** | [0.554, 0.705] | 0.554 | 0.720 | 0.688 | 0.842 | **descriptive** |
| AF2-multimer v3 | 0.508 | [0.434, 0.582] | 0.629 | 0.638 | 0.368 | 0.558 | **null** |
| Chai-1 | 0.487 | [0.417, 0.545] | 0.453 | 0.358 | 0.594 | 0.374 | **null** |

（ipTM 方向：高=更可能结合；主规则 = pooled ≥0.70 且 CI 下限 >0.60 且 ≥3/4 靶点 >0.6 才判
discrimination_established；0.55–0.70 为 descriptive；其余 null。）

## 次级：模型间主指标 Spearman（逐 stem 对齐，n=200）

af2–boltz2 0.404 ｜ af2–chai1 0.401 ｜ boltz2–chai1 **−0.394**

三模型置信度两两相关性都弱，Boltz-2 与 Chai-1 甚至反向——三个模型对同一
变体集合的置信度排序基本不一致，"换一个共折叠模型做裁判"不是 interchangeable 的。

## 结论（严格按预注册规则）

1. **没有任何模型达到"区分力建立"档**。最好的 Boltz-2 也只是 descriptive：
   方向为正（4fqi 0.84、1n8z 0.72、2fjg 0.69 驱动），但 pooled 0.601 未过 0.70，
   CI 下限 0.554 未过 0.60。
2. **AF2 v3 ipTM ≈ 随机（0.508）**——在实测标签上定量确认了 v20 时代"ipTM 对
   抗体不可靠"的担忧；且 2fjg 靶点方向翻转（0.368）。
3. **Chai-1 ipTM ≈ 随机（0.487）**，两个靶点方向翻转。
4. **允许的表述上限**："序列共折叠置信度（无模板无 MSA）对实测 binder/non-binder
   的区分力不足或仅弱阳性，且模型间不可互换"——不构成任何 pre-screening 工具主张。
   这与 2025 年文献对 AF3/Boltz-2/Chai-1 置信度判别力的质疑一致，但本结果是
   在真实测量标签 + 严格序列-only 输入下的预注册定量确认。

## 与既有结论的关系

- 直接回应 v4/v20 核心局限（"旧评估消费 AF2 输出坐标，不建立 pre-AF2 筛选"）：
  本研究的输入全部只有序列，排除结构泄漏，仍得到 null/descriptive——
  **pre-AF2 置信度筛选的不可行性现在是带实测标签的证据**，不只是审慎推断。
- 为 FLEX-BINDER 战役的 M2 教训（"裁判未经验证就当裁判"）提供了三模型定量化背书。
- ECLS 冻结结果、PAE v30 冻结映射不受影响。

## 执行透明性备注

- 200×3 预测全部成功（0 失败）。Chai-1 批次两次被系统休眠中断、一次因 WSL VM
  内存压力降速，均以断点续跑恢复；推理输入与臂构造全程未变。
- 指标收集层发现三处 bug（target 标签晚绑定、chai shape-(1,) 标量处理、
  Mann-Whitney 秩基）——全部在任何主张做出之前修复并重算；decision.json
  由修正后的收集一次性产出。AUROC 实现经 6 组手工用例核验（含并列与方向翻转）。

## 产物

- `results/pae_v2_confcal_v1/decision.json`（本文件数字的机器可读版）
- `results/pae_v2_confcal_v1/{boltz2,af2,chai1}/*_results.jsonl`（逐对象指标）
- `results/pae_v2_confcal_v1/inputs/`（200 个预测对象的序列包 + a3m，sha256 已入 panel.json）
- 次级（未达预注册探索门槛，仅存档）：各模型其余置信度字段（complex_plddt、
  pde、aggregate_score 等）在结果 jsonl 中，供未来单独预注册的分析使用。

## 追记（2026-11-16）：亲和力头臂关闭——发布管线不支持蛋白 binder

预注册修正案（preregistration.json `affinity_arm`）原计划在同一冻结面板上测试
Boltz-2 专用亲和力头。启动前验证发现：**boltz 2.2.1 发布管线的亲和力路径
只接受 ligand binder，蛋白链直接被 schema 拒绝**（"Affinity is currently only
supported for ligands"）。批次在 3/200 处停止、无任何数字产出、半成品已删，
预注册修正案按可行性边界关闭并保留为记录。

这本身是一个边界事实：2025 前沿开源栈中唯一的开放权重亲和力头，不经重实现
无法用于蛋白-蛋白 binder 排序——发布工具链对 AbBiBench 类蛋白抗体基准的
"亲和力预测"主张实际上是不可达的。
