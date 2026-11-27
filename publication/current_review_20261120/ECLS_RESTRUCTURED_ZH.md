# 肽段坐标对天然抗体 H3 识别与候选排序的贡献

*Peptide-context likelihood for native antibody H3 recognition and candidate ranking*

Bioinformatics Advances · Structural Bioinformatics · Original Article 中文审阅稿 · 2026 年 11 月 21 日

## 摘要

**研究动机**　在抗体–肽段复合物中，逆折叠模型常能找回结构中实际观察到的重链第三互补决定区（CDR-H3）。其中有多少优势来自肽段坐标？这部分信息能否进一步改善候选排序？

**结果**　固定结合态抗体骨架，以加入肽段前后的 H3 每残基负对数似然之差定义表位条件似然偏移量（ECLS）。在 ProteinMPNN 仅评价一次的时间留出集中，31 个结构实例来自 15 个抗原簇。12 个簇的天然 H3 比组成匹配的打乱序列获得更多支持，平均优势为 0.172 nats/残基（95% 簇自助置信区间 0.059 至 0.292）。AntiFold 在同一批结构上复现了总体方向。在七个开发簇的生成候选池内，ECLS 相对完整复合物似然的归一化天然排名平均提高 0.056（95% 区间 −0.192 至 0.272），仅一个生成器获益。对两个亲本谱系共 508 条有测量的变体，早期从头训练模型所得评分与亲和力端点的谱系内秩相关分别为 0.009 和 −0.002。肽段坐标对天然 H3 识别有可测贡献；排序增益则取决于候选生成器与评价终点。

**关键词**　抗体逆折叠，CDR-H3，结构生物信息学，肽段抗原，候选排序

## 1　引言

在一组抗体候选中，下一条该测哪条？已解析的复合物提供了一条已知能以所观察构象出现的 H3 序列。模型给它高分，可能因为这条序列与自身骨架相容。要把这个观察用于选择候选，需要回答两个递进的问题。扣除抗体骨架本身的贡献，能否让天然 H3 在同一批合理候选中排得更靠前？在每条变体都有结合测量的条件下，评分能否分辨同一亲本下结合较强和较弱的变体？

[Li 等（2025）](#ref-li-y-2025)在含 203 个 Fab 和 61 个单域抗体结构的基准中评估了四种逆折叠模型，比较保留和移除抗原时的残基恢复，并另行评价突变效应。移除抗原后，AntiFold 生成序列与天然序列的相似度几乎不变。[Janusz 等（2026）](#ref-janusz-2026)改变结构输入，比较逆折叠困惑度，并在包括 HER2 抗体在内的带实验标签数据上考察结合体富集。由此可以把本文的问题界定得更精确：对于同一骨架上两条组成相同的既定 H3，加入肽段坐标会使模型对哪一条增加更多支持？

ProteinMPNN（[Dauparas 等，2022](#ref-dauparas-2022)）、ESM-IF（[Hsu 等，2022](#ref-hsu-2022)）和 AntiFold（[Høie 等，2025](#ref-hoie-2025)）用结构估计序列概率。天然抗体序列及其语言模型也包含不依赖复合物坐标的序列偏好（[Kovaltsuk 等，2018](#ref-kovaltsuk-2018)；[Olsen 等，2022](#ref-olsen-2022)）。我们先在按时间留出的结构上用配对似然差量化肽段坐标对天然 H3 的额外贡献。随后把对手换成生成的 H3，在完全相同的候选池内与直接使用完整复合物似然比较。最后，将唯一的天然身份标签换成每条变体的实测读出，检验排序是否与谱系内亲和力一致。三个实验依次改变对照和标签，因此各自能回答的问题也不同。

## 2　研究设计与方法

### 2.1　固定坐标的配对评分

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

按抗原簇等权汇总，天然优势 A 的均值为 **0.172281 nats/残基**，95% 区间为 **[0.059156, 0.291920]**，中位数为 0.118699。15 个簇中 12 个为正，三项冻结门槛均通过（图 1）。按簇等权尤其重要：实例最多的 E19 簇包含 8 个结构实例，其平均优势只有 0.019270。若按实例合并，这一个簇就占据总权重的四分之一以上。

![图1　肽段坐标对照与时间终评的簇级效应](../figures/ecls_study_design.png)

**图 1　同一抗体骨架上的配对比较。** 左图以按标识符排序的首条记录 7RQR 展示两种坐标输入。右图给出全部 15 个簇的天然优势，菱形及横线表示簇等权均值及其 95% 区间。每个簇的结构数及天然序列分位数见补充表 S2。

逐簇计算天然分位数时，15 个簇中，完整复合物 NLL 的天然分位数均高于 ECLS。两种评分的簇级中位数分别为 1.000 和 0.8125（图 2）。主要结果是肽段坐标的平均贡献；在个别簇内，减去骨架项可能降低天然检索排名。以 E181 为例，天然 H3 在完整复合物 NLL 上处于打乱对照的最高分位（1.000），其 ECLS 天然优势却为 −0.054341。逐簇剔除后的总体均值介于 0.141769 与 0.199818，说明总体方向不由某一个簇决定。该敏感性分析基于已保存评分，原始判断使用预设的三个门槛。补充材料另报告符号翻转检验、抽样 P 值的加一修正及两个全局检验的多重比较调整（[Benjamini 和 Hochberg，1995](#ref-benjamini-1995)；[Phipson 和 Smyth，2010](#ref-phipson-2010)）。

![图2　15 个抗原簇内两种评分的天然 H3 分位数](../figures/ecls_native_percentiles.png)

**图 2　同一簇内天然 H3 的两种分位数。** 每行配对比较天然 H3 在组成匹配打乱序列中的位置。先在每个结构实例内计算分位数，再在簇内取均值。空心圆表示完整复合物 NLL，菱形表示 ECLS。值越高，天然序列排名越靠前。底行给出 15 个簇各自等权的中位数。

在同一面板上将评分模型换为 AntiFold 后，仍可观察到天然 H3 的平均优势。AntiFold 的簇均值为 0.306928 nats/残基（95% 区间 [0.124085, 0.497105]），中位数为 0.308123。AntiFold 与 ProteinMPNN 均有 12 个正向簇，但逐簇比较只有 11/15 个簇的效应符号相同。两模型簇级优势的 Spearman 相关为 0.739286。两个预训练模型在同一面板上均复现了平均效应；逐簇判断则仍随模型而变。

M3 的完整训练轨迹则显示了明显更不稳定的结果（图 3）。在第 10 轮，三个种子的平均优势分别为 0.188379、0.200147 和 0.013169，前两个通过三项结构判据。到第 20 轮，只有第二个种子继续通过。第一个种子的均值仍为正（0.125565），其正向簇数从 11 个降至 10 个，低于 70% 的比例门槛。第三个种子在全部五个轮次均未通过。只报告训练效果最好的种子或只看均值符号，都会高估从头训练的稳定性。

![图3　跨模型效应与三个训练种子的完整轨迹](../figures/ecls_replication_seeds.png)

**图 3　同一面板内的模型复核和训练变异。** 左图比较 ProteinMPNN、AntiFold 与第 10 轮的三个 M3 种子。右图展示第 1、3、5、10、20 轮的结果，实心点表示达到对应判据。区间描述一次运行内 15 个抗原簇之间的变异。各单元数值见补充表 S4。

### 3.2　在生成候选池内，天然 H3 的排名随生成器而升降

在七簇开发面板上，ECLS 相对完整复合物 NLL 的平均归一化排名增益为 **0.055952**（95% 区间 **[−0.191667, 0.271825]**）。点估计达到预设的 0.05，但只有一个生成器出现正增益，且区间跨零，因此跨生成器判据未通过。

![图4　三种生成器的天然排名及相对基线的配对增益](../figures/ecls_generator_rank_comparison.png)

**图 4　三种生成器候选池的天然 H3 排名及增益。** A 在同一刻度上连接完整复合物 NLL 与 ECLS 的平均归一化天然排名，1 表示天然居首。B 显示配对排名差及按七个抗原簇计算的 95% 自助置信区间。横虚线下为生成器等权汇总；三角表示开发后探索性校准。两种汇总增益的区间均跨零。

分生成器观察可以解释为何总均值接近零（图 4）。在 BFN 和 ESM-IF 候选池中，完整复合物 NLL 已把天然 H3 排在首位，平均归一化排名均为 1.000。改用 ECLS 后分别降至 0.845238 和 0.714286。ProteinMPNN 候选池呈现相反情况：天然的基线排名为末位（0.000），使用 ECLS 后升至 0.608333。同一配对评分在一个候选分布中纠正了基线的偏好，在另两个候选分布中却降低了天然检索表现。图 5 展示了各池的差异。ProteinMPNN 的 21 个池中有 18 个天然排名上升，3 个持平。BFN 与 ESM-IF 则各有 6 个下降、15 个持平。ESM-IF 的 11 个池只有一条替代序列，另外 10 个池有两条，因此一次次序交换就可能造成较大的归一化排名变化。

![图5　各生成器的候选池大小与天然 H3 排名升降](../figures/ecls_pool_diagnostics.png)

**图 5　候选池的大小与天然 H3 的排名变化。** A 按去重后的非天然候选数统计池数，空格表示零。B 统计同一池从完整复合物 NLL 改用 ECLS 后，天然 H3 排名下降、持平或上升的池数。每个生成器均有 21 个池，来自同样的七个开发簇、每簇三个种子。池数用于描述，图 4 的区间按抗原簇计算。

开发后探索性校准将 ProteinMPNN 池的去肽段项权重调至 1.75。校准后，相对随机排名的增益为 0.353175（95% 区间 [0.166667, 0.496032]），相对完整复合物 NLL 的增益为 0.186508（95% 区间 [−0.001984, 0.329365]）。随机检索与现有似然基线回答不同问题。对已经可以计算完整复合物 NLL 的使用者，这一增量在开发数据上的区间跨零。

### 3.3　以亲和力为标签，两个谱系内的排序相关均接近零

将评价标签从天然序列身份换成变体自身的测量端点后，AAYL49 的原始 ECLS 与估计亲和力端点间的 Spearman ρ 为 **+0.0094**，AAYL51 为 **−0.0016**（图 6）。两个谱系的数值均接近零。分谱系评价保留了实际选择问题：给定一个亲本，在其 H3 变体中能否分辨哪些具有较强的结合读出？在这个检查点和这两个谱系中，评分未表现出可用于这种选择的单调关系。全部 508 条测量来自同一抗原的两个亲本，仅用早期 M3 检查点评分；它们不提供跨靶标重复，也未检验 AntiFold 或三个过滤后的种子。

![图6　两个谱系内的结构评分与公开亲和力端点（分箱平坦证据版）](../figures/ecls_affinity_flatness_v2.png)

**图 6　全部 508 条变体的谱系内关联。** 淡色散点为单条 H3 变体（预测亲本骨架）。折线与丝带为 7 个 ECLS 分位箱内 AlphaSeq 衍生端点的中位数及其 95% 变体 bootstrap 区间（2,000 次重采样，种子 20260916）；虚线为各谱系的总中位数。子图标题给出 Spearman ρ 及同法重采样的区间，两区间均跨零。横轴原始 ECLS 越低越有利；纵轴端点越高代表估计结合越强。端点定义：9 − median(log10 Kd，nM)。数值为 AF3 预测骨架上的公开 assay 衍生估计；未报告新 SPR/BLI 测量或设计结合子验证。

### 3.4　近天然对照下天然优势收缩至零

天然优势能延伸到多接近天然序列的对照，用两类已存档对照检验（图 7A）。在冻结时间面板上，组成匹配的置换给出平均天然优势 0.172 nats/残基（95% 簇 bootstrap 区间 0.059 至 0.292；15 簇中 12 簇为正）。保持 H3 长度与组成的双残基交换在六个已查看过的开发组件上给出 0.020（描述性组件 bootstrap 区间 −0.009 至 0.049；6 组件中 4 个为正）；该区间跨零，且这些组件不构成独立验证。在两个有测量的谱系内，ECLS 未能正向排序变体：不重叠重复范围配对上的配对准确率为 0.481（AAYL49）与 0.382（AAYL51），对照机会水平 0.5；而全复合物与 apo 似然基线略高于机会（图 7B）。因此，随着对照接近天然序列，可检出的天然偏好收缩至零；谱系内排序仍未被 ECLS 解析。这些对照检验的是固定骨架上的序列相容性，而非结合特异性；近天然对照不带结合标签。

![三类对照下的天然优势与谱系内配对准确率](../figures/ecls_control_gradient.png)

**图 7　三类对照下的天然优势。** A 面板以小点给出每个时间簇（青；15 个抗原簇，冻结留出）与每个开发组件（橙；六个已查看组件），菱形为等权均值与 95% 区间；实心菱形表示区间不含零，空心表示区间含零。第一个区间为存档的 10,000 次簇 bootstrap；第二个为描述性组件 bootstrap，其三个评分种子是敏感性检查而非生物学重复。B 面板给出六个存档评分在不重叠重复范围配对（AAYL49 3,934 对；AAYL51 3,369 对）上的配对准确率，虚线为 0.5 机会线；序列基线使用全训练预算。全部数值来自存档分数分析，未重跑模型推理。对照检验固定骨架序列相容性，而非结合特异性。

## 4　讨论

配对实验保留了同一抗体的结合态几何，因此可以在天然 H3 已与自身骨架相容的前提下，估计模型从肽段坐标获得的额外信息。这个增量在 15 个时间留出簇中平均为正。另一方面，完整复合物似然已经在部分候选池把天然排到首位。减去骨架项可能揭示肽段依赖的偏好，也可能降低天然检索排名；评分对肽段有响应，并不能预测它会如何重排一组具体候选（图 1、图 4）。

[Li 等（2025）](#ref-li-y-2025)观察到，移除抗原后 AntiFold 的生成序列相似度几乎没有变化。这里用 AntiFold 却测到正的天然优势。两项研究度量的是概率分布的不同特征：模型给两条指定序列分配的概率可以发生可检测的变化，而它最常选中的残基、从而序列恢复率保持相近。两项研究的抗体样本和采样方式也不同，不能据数值大小比较模型表现。我们还保留肽段坐标并打乱其残基身份，所测仅骨架输入实现的天然 H3 评分变化绝对值约为 10⁻⁸ 至 2×10⁻⁷。因此，该对照支持模型对邻近肽段几何敏感，而抗原序列特异性在本实验中未经检验。

[Janusz 等（2026）](#ref-janusz-2026)在有实验标签的候选中统计结合体富集，并观察到模型与结构输入都会影响结果。我们的七簇候选池只知道哪一条是天然序列。排在天然之前的生成候选本身也可能结合。AAYL 补上了缺失的变体级结合测量，但更换了模型检查点，并让同一谱系的所有变体共用一套预测亲本骨架。结构预测可补充缺少实验结构的样本（[Jumper 等，2021](#ref-jumper-2021)；[Abanades 等，2023](#ref-abanades-2023)；[Abramson 等，2024](#ref-abramson-2024)），共享骨架仍无法反映每条变体可能引起的局部重排。因此，谱系内相关近零与此前报告的结合体富集并不矛盾。这一近零结果限定的是早期 M3 在这批数据上的用途，不能据此对其他模型在其他体系上的结合体富集作同条件检验。

抗体设计实验可以直接测量每条入选序列的结合读出（[Li 等，2023](#ref-li-l-2023)；[Hie 等，2024](#ref-hie-2024)）。若要比较两种评分分配检测名额的能力，需要在同一检测预算下比较各自入选候选的实测结果。现有研究内尚无这类前瞻测量。根据这批实验，ECLS 可用于量化模型看到结合态肽段后对天然 H3 的偏好如何改变。相对于已有完整复合物似然，七簇内的排序收益随生成器变化。在有标签的两个亲本谱系内，所测检查点也未给出可用于亲和力排序的单调关系。上述结论分别适用于 15 个时间留出簇、七个开发簇和两个有测量的谱系。

## 数据、代码与声明

论文所用主要效应来自[冻结终评决策](../../results/publication/h3_ecls_temporal_final_v1/final_decision.json)，同面板复核及亲和力图的数据见[扩展图源](../../release/ecls_v1/extension_figure_source_data.json)。[中文补充材料](ECLS_SUPPLEMENT_RESTRUCTURED_ZH.md)提供四张完整数表、实验判据、分组与敏感性分析细节。本地归档支持从保存评分复核效应、区间和排名。代码见[项目仓库](https://github.com/liubuing/DisorderFlow)。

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
