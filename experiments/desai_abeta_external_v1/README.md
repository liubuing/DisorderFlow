# Aβ 纤维抗体外部数据复核

Desai 等人公开了亲本抗体 97、5 个预先筛选的变体及 2 个临床抗体对照的结合数据。原始读数可以复现作者的结果。这个家族提供了同一实验中可比较的强弱顺序，但变异都在 H1 和 L2，超出 DisorderFlow 现有 H3 评分直接读取的范围。因此，此次复核没有给项目增加一次独立的排序验证。[论文图 1、图 3](https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2025.1655893/full) · [作者固定版本数据](https://github.com/Tessier-Lab-UMich/druglike-abeta-antibodies/tree/50c9a2c3ee4c35515f1f7bbe134ed2fb0b675785)

## 结合实验

以流式细胞术测量完整 IgG1 与微球上固定的 Aβ 纤维结合的荧光读数。对 8 种抗体分别拟合两次独立实验，每条曲线有 8 个浓度点，共 128 个读数。逐次拟合后计算的均值和样本标准差，与作者表格的最大绝对差均低于 0.000001 nM。下表按家族内平均表观 EC50 排列，数值越低，达到半最大结合信号所需的抗体浓度越低。[原始工作簿](https://github.com/Tessier-Lab-UMich/druglike-abeta-antibodies/blob/50c9a2c3ee4c35515f1f7bbe134ed2fb0b675785/data/97_maturation_fibril_binding.xlsx) · [作者拟合表](https://github.com/Tessier-Lab-UMich/druglike-abeta-antibodies/blob/50c9a2c3ee4c35515f1f7bbe134ed2fb0b675785/results/Figure-3-Fits.csv)

| 抗体 | 第一次 EC50（nM） | 第二次 EC50（nM） | 平均 EC50（nM） |
|---|---:|---:|---:|
| 97A34 | 0.275 | 0.159 | 0.217 |
| 97A7 | 0.469 | 0.283 | 0.376 |
| 97A5 | 1.385 | 0.550 | 0.968 |
| 97A3 | 1.695 | 0.921 | 1.308 |
| 97A35 | 1.580 | 1.257 | 1.418 |
| 97（亲本） | 5.388 | 4.079 | 4.734 |

亲本的平均表观 EC50 是 97A34 的 21.8 倍。6 种家族成员有 15 对，两次实验中有 14 对的相对顺序一致，只有 97A3 与 97A35 互换。两种临床对照的均值为 aducanumab 0.739 nM 和 crenezumab 6.809 nM。单体竞争实验和非特异性结合实验各有独立读数，保存在结果的实验清单中。

## 作者的筛选分数能否排列这五个变体

仅在同时有筛选分数和单独结合曲线的 5 个入选变体中比较。下表给出筛选分数与实测强弱的 Spearman 秩相关，正值表示高分倾向于对应较低的表观 EC50。核对了克隆标识，并用两个测序重复的计数和频率重建各轮频率及富集倍数。[作者补充图 S8 分析](https://github.com/Tessier-Lab-UMich/druglike-abeta-antibodies/blob/50c9a2c3ee4c35515f1f7bbe134ed2fb0b675785/notebooks/figure-S8.ipynb)

| 作者的筛选指标 | 第 6 轮 | 第 7 轮 |
|---|---:|---:|
| 序列评分 PSERM | −0.20 | 0.00 |
| 克隆频率 | −0.10 | −0.20 |
| 相对第 2 轮的富集 | −0.30 | −0.40 |
| 相对上一轮的富集 | +0.80 | −0.30 |

两轮 PSERM 都把 97A3 排第一，实测均值把它排在五个变体中的第四。10 个变体对中，两轮分别排对 4 对和 5 对。相邻轮次的富集分数在第 6 轮排对 8 对，第 7 轮排对 4 对。作者已用筛选结果挑过这五个变体，因此这些数字只能描述入选者内部的排序，整个库的命中率和强结合者召回率仍未知。

## 与 DisorderFlow 既有结果的关系

现有组成分和接触类型分读取抗体 H3、抗原以及 H3 到抗原的接触几何。这一家族的 H3 相同。若共用同一抗原和亲本几何，6 个成员的输入特征将完全相同。作者归档中没有各变体匹配的复合物坐标，本次未计算这些变体的结构分数。[项目特征实现](../../modules/target_conditioned_ranker.py) · [项目评分入口](../../scripts/evaluate_target_conditioned_abeta_pairs_v2.py)

先前 3 个抗体的结果是在可溶性修饰肽 pE3–18 上测量的 SPR 解离常数 Kd。这次测量的是固定化纤维上的表观 EC50，抗体家族也不同。两项实验的数值保留在各自的比较组内。此批外部资料为项目提供了带实验重复的参考数据，项目自己的 18 个盲测候选仍待实测。

## 复算

从[固定提交归档](https://codeload.github.com/Tessier-Lab-UMich/druglike-abeta-antibodies/zip/50c9a2c3ee4c35515f1f7bbe134ed2fb0b675785)下载 ZIP，放入项目内 `results/desai_abeta_external_v1/source/`，文件名为 `50c9a2c3ee4c35515f1f7bbe134ed2fb0b675785.zip`。本次归档的 SHA-256 为 `531098c293665186ebe36cef114646d5eaaec1842dd63cb2d351d137e4c2331d`。

在装有 NumPy、SciPy 和 openpyxl 的 Python 环境中，从项目根目录运行以下命令。脚本读取原始工作簿、计数表和作者笔记本保存的结果，将各次拟合值、核对误差及逐轮比较写入 [evaluation.json](evaluation.json)。

```powershell
python -B scripts/audit_desai_abeta_external.py
```
