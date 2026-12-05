# Aβ 抗体的同条件排序复核

2026-12-01。用 DisorderFlow 已保存的预测，与三篇论文中六种有历史评分的抗体逐组比对。四个实验条件中，接触类型评分都没有比仅用 H3 氨基酸组成排对更多抗体对。Basi 组实测最强者排到最后。Arndt 和 Linse 的单体测量中，三种评分都排对了有分数的三个抗体。由此仍无法确定新候选的命中率。

| 论文和测量条件 | 有评分抗体中的实测顺序，强到弱（Kd，nM） | 接触类型排对 | H3 组成排对 | 忽略抗原残基类型的接触分排对 |
|---|---|---:|---:|---:|
| Basi，完整抗体对固定 Aβ1–10，SPR 双价拟合 | 12A11（8.4）、12B4（24.5）、10D5（54.5） | 1/3 | 1/3 | 0/3 |
| Arndt，Fab 对固定 Aβ1–40，SPR | 3D6（1.1）、gantenerumab（23）、aducanumab（约 9000） | 3/3 | 3/3 | 3/3 |
| Linse，溶液中的 Aβ42 单体，微流控扩散测量 | 3D6（36）、gantenerumab（490）、aducanumab（9200） | 3/3 | 3/3 | 3/3 |
| Linse，同一研究的 Aβ42 纤维，微流控扩散测量 | 3D6（0.32）、aducanumab（1.5）、gantenerumab（29） | 2/3 | 2/3 | 2/3 |

每行比较 3 种抗体的 3 个两两顺序。Linse 与 Arndt 组的后三个分数来自相同三种抗体的同一套历史预测，表中按各自实验的点估计排列。这里的 aducanumab 和 gantenerumab 在实验中使用嵌合抗体或其 Fab；3D6 是 bapineuzumab 的亲本。m266 在两篇研究中均有测量，但缺少对应的历史预测。它在 Linse 单体实验中实测最强（4.4 nM），未计入该行的 3/3。纤维实验中的 m266 为未检出。[Arndt 表 2、图 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5913127/#Tab2) · [Linse 表 1、图 3](https://www.nature.com/articles/s41594-020-0505-6#Tab1) · [Linse 作者原始数据](https://doi.org/10.5061/dryad.79cnp5hsn)

## 哪些结果改变了判断

- Basi 组的接触类型评分依次为 12B4、10D5、12A11，Spearman ρ 为 −0.50。三个抗体有不同的 H3，各有同一研究解析的 Fab–Aβ1–7 复合物。逐一核对了历史评分使用的重链与肽链（3IFL H/P、3IFP A/Q、3IFO A/Q）。每种抗体只占一行；抗体在 H2 等处也有差异，实验使用的抗体形式和肽长度与晶体不同。[Basi 表 1、表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2823416/)
- Arndt 表 2 的 Fab SPR 实验补齐了 gantenerumab 和 aducanumab 在同条件下的读数。历史面板曾使用这两种抗体的另一组 MST 读数，原有实验形式字段误记为 Fab。补充方法记载该 MST 实验使用完整嵌合抗体及标记的 Aβ1–16。[补充方法与图 S3](https://s3.amazonaws.com/pmc-oa-opendata/PMC5913127.1/41598_2018_24501_MOESM1_ESM.pdf)
- Linse 的测量来源未进入原 13 条评分面板。对同一批抗体，gantenerumab 和 aducanumab 在单体与纤维上的强弱顺序互换。用原有短肽复合物得到的同一组分数，无法同时反映这个变化。Basi 组的标签在历史评分时已经可见；Linse 提供新实验读数，但重复使用了 Arndt 组的抗体。因此不合并四行计算“总准确率”。[Linse 表 1](https://www.nature.com/articles/s41594-020-0505-6#Tab1)

## 本项目的盲测状态

截至本次核查，18 个设计候选有抽样登记。操作表含 18 个候选位和 3 个对照位，21 个不同盲号的测量状态、读数、单位和原始数据引用均为空。文件哈希与抽样登记时一致。按有效盲号搜索项目本地实验与结果目录也只找到这张空表，全程未打开盲底。因此目前有可核验回传的设计候选为 0/18，实际命中率待测。[抽样登记](../../results/abeta_source_sample_v1/registration.json) · [实验操作表](../../results/abeta_source_sample_v1/operator/blank_measurement_form.csv)

## 复算

从项目根目录运行 `python -B scripts/verify_abeta_within_study_ranks.py`。脚本校验历史分数、来源面板和六份坐标文件的 SHA-256，按抗体标识核对数值与原排序，并在每个实验条件内分别计算三种方法的两两顺序和 Spearman 相关。此次复核未重新拟合模型。[原始测量摘录与出处](measurements.json) · [各组逐项结果](evaluation.json)
