# Aβ v3：条件分组与端点语义清单

2026-11-19；已暴露数据的事后整理，**没有重新训练或评分**。历史 v1/v2 面板和结果未改。

原先称为“严格池”的 5 对全部保留为 `legacy_priority_five`，但不能合成一个“同条件 5 对”排行榜：

| 可比较的测定条件组 | 记录 | 数量 |
|---|---|---|
| Piechotta 2017；捕获完整小鼠 IgG、可溶性 human pE3–18 肽为分析物 | c#6、c#24、c#17 | 3 |
| 同研究与固定方向；mouse pE3–18 肽 | c#17 | 1 |
| Arndt 2018；固定 Aβ1–40-biotin、Fab 为分析物 | 3D6 | 1 |

第一组抗体包含不同 IgG 亚型；按作者方法使用同一捕获格式，不等于同一常数区或已经证明无多价影响。前三种抗体的晶体与测量肽构建体匹配程度也各异，必须继续逐条保留，不能把“同测定组”解释成“精确结构匹配”。原文 SPR 使用完整捕获抗体，Fab 是晶体构建体。[Piechotta et al., Table 1/2 与 SPR 方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC5535044/)；3D6 则为固定肽上的 Fab 测量。[Arndt et al., Table 2 与 Figure 2](https://www.nature.com/articles/s41598-018-24501-0)

同一抗体 c#17 的两种肽不是两个独立抗体；Aβ v1 四条结构关联记录全部出现在 v2 中，因此版本之间不构成独立复制。此处没有对这 5 条重新计算合并指标。

`panel.json` 保存 13 条历史结构关联记录、测定分组、构建体差异、来源位置和暴露标记。aducanumab 和 gantenerumab 的两条 Aβ1–16 测量可在同一 MST 实验内比较。2026-12-01 复核发现，历史数据文件中的 Fab 标注有误，作者补充方法明确写的是完整嵌合单抗与荧光标记的可溶性 Aβ1–16。读数分别为 1,800 和 97 nM。同论文中使用 Fab 的是另一项 Aβ1–40 SPR 实验。[原文补充方法第 3–4 页及图 S3](https://s3.amazonaws.com/pmc-oa-opendata/PMC5913127.1/41598_2018_24501_MOESM1_ESM.pdf) · [更正记录](../abeta_within_study_rank_v1/measurements.json)

`ENDPOINTS.csv` 汇集 27 条不重复测量记录：16 个点估计、3 个单侧下界、7 个未检出、1 个报告范围。包含原始 Piechotta 18 条 SPR 记录；缺乏相应复合物结构的测量保留在端点清单，不伪造结构。

| 端点类型 | 存储与允许用途 |
|---|---|
| 点估计 KD=x nM | `pKD_point=9−log10(x)`；只在可比条件内作描述排序 |
| 报告范围 KD∈[a,b] | pKD∈[9−log10(b),9−log10(a)]；没有中点、没有点排名；实验范围不等于置信区间 |
| 原文 KD>L | pKD<9−log10(L)，开区间；不是精确值 |
| 未检出至 Cmax | 保留 `not_detected` 与 Cmax；KD、pKD 及其界限为空；不从浓度上限推断 KD 下界 |

Crenezumab 原文的 3–5 nM 是完整 IgG4 对不同可溶性单体片段的实验范围；v2 中的 4 nM 只作为历史选择记录，v3 不再把它当作实测点，也不将这个范围绑定为单个 Fab/11–28 构建体的测量。[Ultsch et al., Results 与 SPR 方法](https://www.nature.com/articles/srep39374)

复现整理：`python scripts/prepare_abeta_matched_panel_v3.py`。输出采用内容一致检查；若来源或规则改变，建立新版本。下一次评分前需另写开发协议，选定组内比较与删失处理；本清单不提供新的成功判定或跨测定换算。
