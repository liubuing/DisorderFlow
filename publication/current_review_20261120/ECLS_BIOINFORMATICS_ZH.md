# 抗体逆折叠中肽段坐标对天然 H3 识别和候选排序的贡献

*Peptide contributions to native H3 recognition and candidate ranking in antibody inverse folding*

Bioinformatics · Structural Bioinformatics · Original Paper 中文审阅稿 · 2026 年 11 月 26 日

## 摘要

**研究动机**　抗体重链第三互补决定区（H3）的天然序列与其结合态骨架相容，逆折叠模型仅凭抗体坐标就可能给它高分。加入肽段坐标后，模型对天然 H3 的偏好增加了多少？这部分增量能否让天然 H3 在生成候选中排得更靠前？

**结果**　我们在同一抗体骨架上分别保留和移除肽段，对每条 H3 评分。在按时间留出的 15 个抗原簇中，与组成相同的打乱序列相比，肽段给天然 H3 带来的平均优势为 0.172 nats/残基（95% 置信区间 0.059 至 0.292）。AntiFold 在同一批簇上也呈现正的平均效应。在另七个开发簇中，改用配对分数后，天然序列在 ProteinMPNN 候选池中的平均排名上升，在 BFN 和 ESM-IF 候选池中的平均排名下降。合并后的归一化排名增益为 +0.056（95% 置信区间 −0.192 至 0.272）。另一项回顾性分析使用较早的模型检查点，其评分与实测亲和力在两个谱系内的秩相关都接近零。肽段坐标能解释模型对天然 H3 的部分偏好，而这部分信息对检索的价值随候选序列的来源而变。

**可用性与实现**　[项目代码库](https://github.com/liubuing/DisorderFlow)。保存评分的归档尚待公开核验。

**通讯联系**　通讯作者待确认。

**补充信息**　见[补充方法、数据表及补充图](ECLS_BIOINFORMATICS_SUPPLEMENT_ZH.md)。

**关键词**　抗体逆折叠，CDR-H3，结构生物信息学，肽段抗原，候选排序

## 1　引言

在一个已解析的抗体–肽复合物中，天然 H3 序列和容纳它的抗体骨架来自同一结构。如果逆折叠模型把这条序列排在第一位，移除肽段后仍然可见的骨架特征就可能解释这个排名。把评分用于选择候选时，还要多问一步：即使可以量化肽段的贡献，这一增量是否足以改变天然序列与具体候选之间的次序？

已有研究采用了三种不同的读出。[Høie 等（2025）](#ref-hoie-2025)用不同数据集分别评估 CDR 序列恢复和有实测读出的变体排序。[Li 等（2025）](#ref-li-y-2025)在包含 203 个 Fab 和 61 个单域抗体结构的基准中，比较保留和移除抗原时生成的 CDR 序列，发现移除抗原后 AntiFold 生成序列与天然序列的相似度变化很小。[Janusz 等（2026）](#ref-janusz-2026)检验结构输入怎样影响逆折叠评分，并用实验标签评价模型能否富集结合体。这些结果引出一个适用于肽段抗原的具体问题：固定抗体骨架与待测 H3 时，相对于一条氨基酸组成完全相同的替代序列，加入肽段坐标能使天然 H3 多获得多少支持？

ProteinMPNN、ESM-IF 和 AntiFold 都根据结构估计序列概率（[Dauparas 等，2022](#ref-dauparas-2022)；[Hsu 等，2022](#ref-hsu-2022)；[Høie 等，2025](#ref-hoie-2025)）。抗体序列库和序列语言模型也记录了独立于复合物坐标的序列偏好（[Kovaltsuk 等，2018](#ref-kovaltsuk-2018)；[Olsen 等，2022](#ref-olsen-2022)）。因此，我们让同一条 H3 分别在含肽和去肽两套输入上接受评分。在时间留出集上，用天然 H3 的打乱序列估计肽段带来的相对支持。在另一组开发数据上，把对照换成三个生成器给出的候选，以完整复合物似然为基线比较天然序列的排名。最后，在有公开亲和力测量的谱系中，单独检验较早的模型能否排出变体的结合强弱。

## 2　系统与方法

### 2.1　配对评分算法

设 $B$ 为复合物中的抗体侧骨架，$P$ 为肽段坐标，$s$ 为待评分的 H3。以负自然对数概率在 H3 残基上的均值表示 NLL，定义

$$
\mathrm{ECLS}(s)=\mathrm{NLL}(s\mid B,P)-\mathrm{NLL}(s\mid B).
$$

两次计算使用相同的 H3 位置、序列和抗体坐标。ECLS 越低，表示加入肽段坐标后该序列获得的相对支持越大。对每个结构实例，将天然序列的 ECLS 与其所有打乱序列的平均 ECLS 作配对比较，天然优势 $A=\overline{\mathrm{ECLS}}_{\rm shuffle}-\mathrm{ECLS}_{\rm native}$。因此 **ECLS 越低越有利，天然优势 A 越高越有利**。两者单位均为 nats/残基。移除肽段后的参考仍保留结合态几何。所得差值的物理含义限于模型输入变化引起的序列似然变化。

### 2.2　天然识别的时间留出集、统计单位与模型复核

冻结的 ProteinMPNN 终评采用 v_48_020 检查点和骨架条件概率评分。候选记录的时间晚于其训练文档所列的 2021 年 8 月 2 日快照（[Dauparas，2022](#ref-dauparas-doc-2022)）。采用 SAbDab 的重链与 H3 注释及保留插入码的坐标映射（[Dunbar 等，2014](#ref-dunbar-2014)；[Dunbar 和 Deane，2016](#ref-dunbar-deane-2016)；[Capel 等，2026](#ref-capel-2026)）。286 条记录晚于训练快照，经既往记录隔离、簇重叠及序列同源性筛选后剩余 103 条，再按 H3 的结构可测性筛选。H3 位置须能映射到重链坐标，且至少存在一对距离不超过 4.5 Å 的 H3–肽段重原子。最终 31 个合格实例来自 21 个 PDB 条目，其中 21 个实例含轻链，10 个实例的轻链字段为空。计算保留各实例实际具有的抗体链。

每个终评实例使用 200 条唯一的非天然 H3 排列。先在实例内计算 A，再在抗原簇内平均，最后给 15 个簇相同权重。95% 区间采用簇级自助法（[Efron，1979](#ref-efron-1979)），使用 10,000 次有放回抽样。主要判断须同时满足三项条件：簇中位优势至少为 0.1，至少 70% 的簇优势为正，且簇均值区间下限大于零。46 簇适应面板已经参与开发，独立列于补充表 S1。结构划分与逐簇结果见补充表 S2。

为检验对模型和训练路径的依赖，在同一面板上进行两项复核。第一项直接使用 AntiFold，并按其登记的效应方向、均值区间、正向簇数和相对幅度判据评价。第二项使用从头训练的 ProteinMPNN 风格网络 M3。M3 从 4,506 个早期训练 PDB 条目中按 VH 三肽相似性代理或精确 H3 匹配剔除 36 个，在剩余 4,470 个条目上训练三个种子。各种子在五个固定轮次按上述三项结构判据评价。所有复核均复用主要终评的 15 个簇，度量的是该面板上的模型与训练路径依赖。时间截断与同源过滤分别控制 ProteinMPNN 和 M3 的训练暴露；AntiFold 的预训练历史未经核验。

### 2.3　在生成候选池内检索天然 H3

候选检索使用另一个已用于开发的七簇面板。每簇分别用 BFN、ProteinMPNN 和 ESM-IF 生成候选（[Dauparas 等，2022](#ref-dauparas-2022)；[Hsu 等，2022](#ref-hsu-2022)；[Graves 等，2023](#ref-graves-2023)）。每个生成器使用三个预设种子，去重后加入一次天然 H3，形成 63 个检索池。每个池只含一条已知的天然序列；生成的替代序列没有结合测量标签。对同一池分别按 ECLS 和完整复合物 NLL 从低到高排序。若天然序列在含 $N$ 条序列的池中名列第 $r$，其归一化天然排名为 $1-(r-1)/(N-1)$。天然居首得 1，末位得 0，并列取平均秩。先在生成器内平均种子，再对生成器等权平均，以抗原簇估计区间。预设通过条件要求平均增益至少为 0.05、至少两个生成器获益，且平均增益的 95% 区间下限大于零。

### 2.4　在有测量的变体中检验亲和力排序

已有基准将变体排序与实验读出逐项对应（[Notin 等，2023](#ref-notin-2023)；[Zhao 等，2025](#ref-zhao-2025)）。这里的亲和力分析使用 [Engelhart 等（2022）](#ref-engelhart-2022) 发表的 AlphaSeq 数据，以及 [Zhao 等（2025）](#ref-zhao-2025) 在 AbBiBench v2 中提供的亲本结构。两个谱系均针对同一抗原，AAYL49 有 281 条 H3 变体，AAYL51 有 227 条。采用较早的未过滤 M3 检查点，在 AlphaFold 3 预测的亲本骨架上评分（[Abramson 等，2024](#ref-abramson-2024)）。对每条变体，将以 nM 表示的 Kd 估计转换为 $9-\mathrm{median}(\log_{10} K_d)$，数值越高代表估计结合越强。各谱系分别报告原始 ECLS 与该端点的 Spearman ρ。按两轴定义，有利方向一致对应负相关。早期登记给出的单侧正相关阈值方向相反，本稿据此将相关系数作为描述性结果报告，详见补充材料。

## 3　结果

### 3.1　在组成相同的序列之间，肽段坐标平均更支持天然 H3

以按标识符排序的首条合格记录 7RQR（A/B 副本）为例。在相同的抗体坐标上加入肽段后，天然 H3 的负对数似然下降了 0.030 nats/残基，而 200 条打乱序列的负对数似然平均上升了 0.023。两者相减，这个结构实例的天然优势为 0.053 nats/残基（图 1A、B）。在整个时间留出集上，15 个抗原簇中有 12 个更支持天然 H3。各簇等权的平均优势为 0.172（95% 置信区间 0.059 至 0.292），中位数为 0.119，达到三项预设标准（图 1C）。结构最多的 E19 簇包含八个实例，平均优势仅为 0.019。每次剔除一个簇后，总体均值介于 0.142 和 0.200 之间。

![抗体–肽复合物及天然 H3 识别和检索的结果](../figures/ecls_structure_evidence.png)

**图 1　肽段坐标、天然 H3 识别与候选检索。** A 为评分所用 7RQR 可变区和结合肽段。B 旋转并放大框选区域，以棒状显示 H3（青绿）与肽段（橙色）的主链原子。C 中每个点为一个时间留出抗原簇，正值表示肽段给天然 H3 的支持高于组成匹配的打乱对照，菱形为簇等权均值。D 使用另一组开发簇，正值表示与完整复合物负对数似然相比，ECLS 使天然序列排名上升。圆点为各生成器的均值，菱形对三个生成器等权。C、D 的横线均为按抗原簇重采样的 95% 置信区间。

肽段增加了对天然序列的支持，天然序列在打乱对照中的名次又怎样变化？15 个簇中，完整复合物 NLL 得到的天然分位数均高于 ECLS，两者的簇级中位数分别为 1.000 和 0.8125（图 2）。例如，在 E181 中，完整复合物 NLL 把天然 H3 排在打乱对照的最高分位（1.000），而肽段平均更支持打乱序列，天然优势为 −0.054。补充材料列出逐簇数据、符号翻转检验、抽样 P 值修正及两个全局检验的多重比较调整（[Benjamini 和 Hochberg，1995](#ref-benjamini-1995)；[Phipson 和 Smyth，2010](#ref-phipson-2010)）。

![图2　15 个抗原簇内两种评分的天然 H3 分位数](../figures/ecls_native_percentiles.png)

**图 2　同一簇内天然 H3 的两种分位数。** 每行配对比较天然 H3 在组成匹配打乱序列中的位置。先在每个结构实例内计算分位数，再在簇内取均值。空心圆表示完整复合物 NLL，菱形表示 ECLS。值越高，天然序列排名越靠前。底行给出 15 个簇各自等权的中位数。

在同一面板上将评分模型换为 AntiFold 后，仍可观察到天然 H3 的平均优势。AntiFold 的簇均值为 0.306928 nats/残基（95% 区间 [0.124085, 0.497105]），中位数为 0.308123。AntiFold 与 ProteinMPNN 均有 12 个正向簇，但逐簇比较只有 11/15 个簇的效应符号相同。两模型簇级优势的 Spearman 相关为 0.739286。两个预训练模型在同一面板上均复现了平均效应；逐簇判断则仍随模型而变。

M3 的完整训练轨迹则显示了明显更不稳定的结果（图 3）。在第 10 轮，三个种子的平均优势分别为 0.188379、0.200147 和 0.013169，前两个通过三项结构判据。到第 20 轮，只有第二个种子继续通过。第一个种子的均值仍为正（0.125565），其正向簇数从 11 个降至 10 个，低于 70% 的比例门槛。第三个种子在全部五个轮次均未通过。只报告训练效果最好的种子或只看均值符号，都会高估从头训练的稳定性。

![图3　跨模型效应与三个训练种子的完整轨迹](../figures/ecls_replication_seeds.png)

**图 3　同一面板内的模型复核和训练变异。** 左图比较 ProteinMPNN、AntiFold 与第 10 轮的三个 M3 种子。右图展示第 1、3、5、10、20 轮的结果，实心点表示达到对应判据。区间描述一次运行内 15 个抗原簇之间的变异。各单元数值见补充表 S4。

在另六个开发组中，若只交换两个残基位置以保留更多天然序列特征，天然优势均值为 0.020 nats/残基（描述性 95% 区间 −0.009 至 0.049，四组为正，补充图 S1A）。这些组在开发时已经分析过。由于样本组和对照序列同时改变，两次估计的差异无法单独归因于对照难度。

### 3.2　在生成候选池内，天然 H3 的排名随生成器而升降

如果对手换成生成的 H3，扣除去肽骨架项能否帮助找到天然序列？在七个开发簇中，ProteinMPNN 候选池的平均归一化天然排名从 0.000 升至 0.608。BFN 和 ESM-IF 池的完整复合物 NLL 已将天然序列排在首位，改用 ECLS 后平均排名分别降至 0.845 和 0.714（图 4A）。合并增益为 +0.056（95% 置信区间 −0.192 至 0.272，图 1D）。只有一个生成器获益，且区间跨零，未达到预设的跨生成器标准。

![在两种评分下的天然排名及各抗原簇的配对变化](../figures/ecls_cluster_retrieval.png)

**图 4　两种评分下天然 H3 的排名及逐簇变化。** A 在相同候选池上比较平均归一化天然排名，1 表示排名第一。B 每格给出一个生成器在一个抗原簇内的排名变化，取三个种子的均值。正值表示改用 ECLS 后天然序列排名上升。各行按抗原簇编号排序，全部格子均采用探索性校准前的评分。

ESM-IF 的排名损失集中在两个簇。天然 H3 在 E8 和 E17 中都从首位降至末位，在另外五个簇中排名持平。仅看 E8，BFN、ESM-IF、ProteinMPNN 的排名变化分别为 −0.96、−1.00、+0.47（图 4B）。候选池的大小有助于理解这一幅度：21 个 ESM-IF 池中，11 个只有一条非天然候选，10 个有两条。当池内总共只有两条序列时，一次顺序互换就会跨过整个归一化刻度。分种子统计，ProteinMPNN 的 21 个池中有 18 个天然排名上升、三个持平。BFN 与 ESM-IF 则各有六个下降、15 个持平（图 5，补充表 S3）。

![图5　各生成器的候选池大小与天然 H3 排名升降](../figures/ecls_pool_diagnostics.png)

**图 5　候选池的大小与天然 H3 的排名变化。** A 按去重后的非天然候选数统计池数，空格表示零。B 统计同一池从完整复合物 NLL 改用 ECLS 后，天然 H3 排名下降、持平或上升的池数。每个生成器均有 21 个池，来自同样的七个开发簇、每簇三个种子。池数用于描述，图 1D 的区间按抗原簇计算。

开发后探索性校准将 ProteinMPNN 池的去肽段项权重调至 1.75。校准后，相对随机排名的增益为 0.353175（95% 区间 [0.166667, 0.496032]），相对完整复合物 NLL 的增益为 0.186508（95% 区间 [−0.001984, 0.329365]）。随机检索与现有似然基线回答不同问题。对已经可以计算完整复合物 NLL 的使用者，这一增量在开发数据上的区间跨零。

### 3.3　以亲和力为标签，两个谱系内的排序相关均接近零

在生成候选池中，已知的是哪条 H3 与结构一起被提交。要检验结合强弱的排序，我们转向每条变体均有结合读出的两个谱系。此处使用较早的未过滤 M3 检查点，在各谱系的预测亲本骨架上评分。原始 ECLS 与亲和力端点的 Spearman ρ 在 AAYL49（281 条变体）中为 +0.0094，在 AAYL51（227 条变体）中为 −0.0016（图 6）。按变体重采样得到的 95% 区间分别为 −0.109 至 0.127 和 −0.143 至 0.136。两个谱系都针对同一抗原。在这些条件下，较早的 M3 评分与结合强度均缺乏明显的单调关系。

![两个谱系内每条变体的评分、测量值与分箱中位数](../figures/ecls_lineage_affinity.png)

**图 6　两个抗体谱系内的结构评分与结合测量。** 每个点代表一条在预测亲本骨架上评分的 H3 变体。折线连接七个 ECLS 分位箱内 AlphaSeq 衍生端点的中位数，阴影为按变体重采样的 95% 区间（2,000 次，种子 20260916），虚线为各谱系的总中位数。子图标题给出 Spearman ρ 及其自助区间。原始 ECLS 越低，结构支持越强。测量端点为 9 − median(log₁₀ Kd，Kd 以 nM 表示)，数值越高，估计结合越强。

仅保留重复测量范围互不重叠的变体对后，ECLS 将结合较强的变体排在前面的比例，在 AAYL49 中为 0.481，在 AAYL51 中为 0.382（随机参考值 0.5，补充图 S1B）。这个配对统计仍只评价较早的检查点在这两个谱系内的排序。

## 4　讨论

在结合态骨架上移除肽段，可以检验模型为何偏好天然 H3。用于候选排序时，则要判断扣除这个去肽分数是否有益。E8 直接展示了两者的区别：在同一个抗原簇中，扣除骨架项后，天然 H3 在 ProteinMPNN 候选中上升，却在另两组候选中下降（图 4B）。抗原簇和评分方法相同，竞争序列改变了天然 H3 的起始名次，也改变了它能上升或下降的幅度。

[Li 等（2025）](#ref-li-y-2025)观察到，移除抗原后 AntiFold 的生成序列相似度几乎没有变化。这里用 AntiFold 却测到正的天然优势。两项研究度量的是概率分布的不同特征：模型给两条指定序列分配的概率可以发生可检测的变化，而它最常选中的残基、从而序列恢复率保持相近。两项研究的抗体样本和采样方式也不同，不能据数值大小比较模型表现。我们还保留肽段坐标并打乱其残基身份，所测仅骨架输入实现的天然 H3 评分变化绝对值约为 10⁻⁸ 至 2×10⁻⁷。因此，该对照支持模型对邻近肽段几何敏感，而抗原序列特异性在本实验中未经检验。

[Janusz 等（2026）](#ref-janusz-2026)在有实验标签的候选中统计结合体富集，并观察到模型与结构输入都会影响结果。我们的七簇候选池只知道哪一条是天然序列。排在天然之前的生成候选本身也可能结合。AAYL 补上了缺失的变体级结合测量，但更换了模型检查点，并让同一谱系的所有变体共用一套预测亲本骨架。结构预测可补充缺少实验结构的样本（[Jumper 等，2021](#ref-jumper-2021)；[Abanades 等，2023](#ref-abanades-2023)；[Abramson 等，2024](#ref-abramson-2024)），共享骨架仍无法反映每条变体可能引起的局部重排。因此，谱系内相关近零与此前报告的结合体富集并不矛盾。这一近零结果限定的是早期 M3 在这批数据上的用途，不能据此对其他模型在其他体系上的结合体富集作同条件检验。

要知道排名靠前的候选是否结合得更强，需要测量入选序列的结合读出（[Li 等，2023](#ref-li-l-2023)；[Hie 等，2024](#ref-hie-2024)）。比较两种筛选策略，还需要在相同检测名额下比较它们各自选出的序列。本研究支持在解释天然 H3 识别时同时报告配对分数和完整复合物似然。在本次评估的候选池内，扣除骨架项只改善了 ProteinMPNN 候选中的天然序列检索。对于已有亲和力测量的两个谱系，较早的 M3 检查点的评分与亲和力排序几乎无关。

## 实现、数据可用性与作者声明

论文所用主要效应来自[冻结终评决策](../../results/publication/h3_ecls_temporal_final_v1/final_decision.json)，同面板复核及亲和力图的数据见[扩展图源](../../release/ecls_v1/extension_figure_source_data.json)。[中文补充材料](ECLS_BIOINFORMATICS_SUPPLEMENT_ZH.md)提供四张完整数表、实验判据、分组与敏感性分析细节。本地归档支持从保存评分复核效应、区间和排名。代码见[项目仓库](https://github.com/liubuing/DisorderFlow)。

本稿供作者审阅。作者署名、单位映射、通讯作者、贡献、资助与利益冲突声明待作者确认，公开归档状态待核验。此前版本已记录 OpenAI Codex 协助中文撰写。本轮在已有中英文稿上完成结构编辑、翻译、原文比较和数值一致性核对，详见补充材料的工具使用说明。

## 参考文献

<a id="ref-abanades-2023"></a>Abanades,B. et al. (2023) ImmuneBuilder: Deep-Learning models for predicting the structures of immune proteins. *Communications Biology*, **6**, 575. [doi:10.1038/s42003-023-04927-7](https://doi.org/10.1038/s42003-023-04927-7).

<a id="ref-abramson-2024"></a>Abramson,J. et al. (2024) Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature*, **630**, 493–500. [doi:10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w).

<a id="ref-benjamini-1995"></a>Benjamini,Y. and Hochberg,Y. (1995) Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological)*, **57**, 289–300. [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).

<a id="ref-capel-2026"></a>Capel,H.L. et al. (2026) SAbDab2: the structural antibody database in the age of machine learning. *Nucleic Acids Research*, gkag1091. Advance online publication. [doi:10.1093/nar/gkag1091](https://doi.org/10.1093/nar/gkag1091).

<a id="ref-dauparas-doc-2022"></a>Dauparas,J. (2022) ProteinMPNN training documentation. GitHub, training/README.md, revision 8806741 (26 October 2022). [Training README](https://github.com/dauparas/ProteinMPNN/blob/main/training/README.md) (accessed 21 November 2026).

<a id="ref-dauparas-2022"></a>Dauparas,J. et al. (2022) Robust deep learning–based protein sequence design using ProteinMPNN. *Science*, **378**, 49–56. [doi:10.1126/science.add2187](https://doi.org/10.1126/science.add2187).

<a id="ref-dunbar-2014"></a>Dunbar,J. et al. (2014) SAbDab: the structural antibody database. *Nucleic Acids Research*, **42**, D1140–D1146. [doi:10.1093/nar/gkt1043](https://doi.org/10.1093/nar/gkt1043).

<a id="ref-dunbar-deane-2016"></a>Dunbar,J. and Deane,C.M. (2016) ANARCI: antigen receptor numbering and receptor classification. *Bioinformatics*, **32**, 298–300. [doi:10.1093/bioinformatics/btv552](https://doi.org/10.1093/bioinformatics/btv552).

<a id="ref-efron-1979"></a>Efron,B. (1979) Bootstrap methods: another look at the jackknife. *The Annals of Statistics*, **7**, 1–26. [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552).

<a id="ref-engelhart-2022"></a>Engelhart,E. et al. (2022) A dataset comprised of binding interactions for 104,972 antibodies against a SARS-CoV-2 peptide. *Scientific Data*, **9**, 653. [doi:10.1038/s41597-022-01779-4](https://doi.org/10.1038/s41597-022-01779-4).

<a id="ref-graves-2023"></a>Graves,A. et al. (2023) Bayesian Flow Networks. *arXiv* preprint, [arXiv:2308.07037](https://arxiv.org/abs/2308.07037).

<a id="ref-hie-2024"></a>Hie,B.L. et al. (2024) Efficient evolution of human antibodies from general protein language models. *Nature Biotechnology*, **42**, 275–283. [doi:10.1038/s41587-023-01763-2](https://doi.org/10.1038/s41587-023-01763-2).

<a id="ref-hoie-2025"></a>Høie,M.H. et al. (2025) AntiFold: improved structure-based antibody design using inverse folding. *Bioinformatics Advances*, **5**, vbae202. [doi:10.1093/bioadv/vbae202](https://doi.org/10.1093/bioadv/vbae202).

<a id="ref-hsu-2022"></a>Hsu,C. et al. (2022) Learning inverse folding from millions of predicted structures. In: *Proceedings of the 39th International Conference on Machine Learning*. Proceedings of Machine Learning Research, **162**, 8946–8970. [PMLR proceedings](https://proceedings.mlr.press/v162/hsu22a.html).

<a id="ref-janusz-2026"></a>Janusz,B. et al. (2026) Benchmarking antigen-aware inverse folding methods for antibody design. *Bioinformatics Advances*, **6**, vbag081. [doi:10.1093/bioadv/vbag081](https://doi.org/10.1093/bioadv/vbag081).

<a id="ref-jumper-2021"></a>Jumper,J. et al. (2021) Highly accurate protein structure prediction with AlphaFold. *Nature*, **596**, 583–589. [doi:10.1038/s41586-021-03819-2](https://doi.org/10.1038/s41586-021-03819-2).

<a id="ref-kovaltsuk-2018"></a>Kovaltsuk,A. et al. (2018) Observed Antibody Space: a resource for data mining next-generation sequencing of antibody repertoires. *The Journal of Immunology*, **201**, 2502–2509. [doi:10.4049/jimmunol.1800708](https://doi.org/10.4049/jimmunol.1800708).

<a id="ref-li-l-2023"></a>Li,L. et al. (2023) Machine learning optimization of candidate antibody yields highly diverse sub-nanomolar affinity antibody libraries. *Nature Communications*, **14**, 3454. [doi:10.1038/s41467-023-39022-2](https://doi.org/10.1038/s41467-023-39022-2).

<a id="ref-li-y-2025"></a>Li,Y. et al. (2025) Benchmarking inverse folding models for antibody CDR sequence design. *PLOS ONE*, **20**, e0324566. [doi:10.1371/journal.pone.0324566](https://doi.org/10.1371/journal.pone.0324566).

<a id="ref-notin-2023"></a>Notin,P. et al. (2023) ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design. In: *Advances in Neural Information Processing Systems*, **36**, 64331–64379. [doi:10.52202/075280-2810](https://doi.org/10.52202/075280-2810).

<a id="ref-olsen-2022"></a>Olsen,T.H. et al. (2022) AbLang: an antibody language model for completing antibody sequences. *Bioinformatics Advances*, **2**, vbac046. [doi:10.1093/bioadv/vbac046](https://doi.org/10.1093/bioadv/vbac046).

<a id="ref-phipson-2010"></a>Phipson,B. and Smyth,G.K. (2010) Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology*, **9**, Article 39. [doi:10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585).

<a id="ref-zhao-2025"></a>Zhao,X. et al. (2025) AbBiBench: A Benchmark for Antibody Binding Affinity Maturation and Design. *arXiv* preprint, [arXiv:2506.04235v2](https://arxiv.org/abs/2506.04235v2).
