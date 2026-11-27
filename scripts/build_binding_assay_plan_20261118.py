"""Prepare a prospective 4HIX binding-assay plan and masked sample allocation.

No laboratory procedure is executed and no result, approval or order is inferred.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/binding_validation_plan_20261118'
SOURCE = ROOT/'experiments/wetlab_bli_v2_20261118/selected_constructs.csv'

PLAN = r'''# 4HIX 设计抗体结合验证实验方案

版本 1，2026 年 11 月 18 日。状态为可供实验平台讨论的前瞻性方案；尚未执行、尚未锁定实验参数。实验单位、负责人、预算和仪器型号待定。

本轮目标是在既有 4HIX 抗体框架上，验证重新设计 H3 的候选能否保留可重复、可定量的 Aβ N 端结合。采用“构建和样品质控→BLI 筛查→SPR 定量→未标记抗原及表位复核”的路径。项目建议成功标准是至少 1 条设计经过独立制备重复、可解释的亲和力定量及未标记抗原复核；没有结果前不宣布结合体或命中率。

默认资源为重组单价 Fab 表达、分析 SEC、BLI 和 SPR 共享平台。BLI 不可用时可由 SPR 做初筛；若仅有 BLI，须补同平台反向固定或溶液竞争等独立几何条件的复核，并如实降低“跨方法验证”的表述。

## 1 科学问题与证据范围

第一问题是“候选是否结合目标”，第二问题是“结合是否依赖预期表位”，第三问题是“能否在未标记的较长抗原上复现”。亲和力是否优于原抗体是次要问题，必须在相同格式、条件和独立批次下比较。

本批设计来自 ProteinMPNN 8 条、AntiFold 10 条，依据各生成器自身分数和可开发性选择。即使本批获得结合体，也不能据此验证 ECLS/BFN 是通用亲和力排序器。18 条设计和单一母体骨架也不足以作生成器优劣的正式比较。结果只适用于本批候选、指定抗原及已测对照面板。

| 实验模块 | 回答的问题 | 必须保存的结果 |
|---|---|---|
| 序列和样品质控 | 表达构建是否正确、样品是否足够纯且单分散 | 审核后的序列、质谱/身份依据、凝胶、SEC 原图及浓度 |
| BLI 浓度初筛 | 是否存在值得复核的目标相关响应 | 原始曲线、参考传感器曲线、空白和重复 |
| SPR 浓度系列 | 是否能定量 Kd，是否有可辨识的动力学 | 全部传感图、拟合模型、残差、逐批结果 |
| 竞争与对照面板 | 是否支持 N 端表位依赖、是否有明显非特异结合 | 竞争曲线、修饰/截短对照、无关抗体及无关抗原响应 |
| 未标记 Aβ1–40 复核 | 是否超出带标签短肽的呈递条件 | 抗原批次及状态记录、独立测量和适用范围 |

## 2 样本与构建

全部 18 条设计均进入拟制备清单，另加天然参考、H3 scramble 和无关抗体，共 21 个不同抗体样本。天然参考和 scramble 在两个生成器臂中共享，不作为两个独立样本重复计数。

| 类别 | 样本 | 数量 | 作用 |
|---|---|---:|---|
| ProteinMPNN | 4HIX-D001 至 D008 | 8 | 第一组 H3 设计 |
| AntiFold | 4HIX-AF001 至 AF010 | 10 | 第二组 H3 设计 |
| 天然参考 | 4HIX-native | 1 | 同格式、同批次的流程阳性参考 |
| 组成反事实 | 4HIX-H3scramble | 1 | 检验 H3 组成与顺序的贡献，不预设不结合 |
| 实验阴性 | 无关 Fab，具体克隆待平台确认 | 1 | 同格式、同标签的非目标抗体背景 |

优先采用单价 Fab，与 4HIX 结构背景对应，也减少 IgG 双价效应对亲和力解释的影响。重链、轻链可变区先经序列编号与人工复核，再接统一且完整的 CH1、CL、分泌信号和适宜标签；不得把 PDB 中观察到的链片段直接当成已完成的表达载体。推荐交由具备抗体表达经验的平台制备，首批参考样品和无关 Fab 应先验证。

现有 266 aa scFv 含部分常数区尾段。上一交付包的 251 aa scFv 仅是待审建议。若因条件选择 scFv，先用天然参考验证该格式的表达、单体性和结合，再将全部候选与对照统一为同一经审核格式；不能将候选 scFv 的 Kd 与参考 Fab/IgG 的 Kd 直接作为优劣比较。

最节省资源的前置步骤是先完成天然参考和无关抗体的构建及方法开发，再启动全部候选的大批量制备。建议初筛每个样本备 0.2–0.5 mg，天然参考另备约 1 mg 用于条件摸索和过程质控。此为资源估算，不代表已知表达产量；具体需求由平台按仪器体积和回收情况核算。

## 3 抗原与标签位置

4HIX 对应抗体的结合口袋识别 Aβ 游离 N 端，N 端 Asp1 的暴露非常重要。[1,2] 因此主抗原必须保留 N 端游离氨基，不能默认使用 N 端生物素化或 N 端乙酰化的 Aβ 作为唯一阳性目标。

主筛选靶标选 Aβ1–16，序列 DAEFRHDSGYEVHHQK。固定用建议结构为“游离 N 端–Aβ1–16–PEG4–额外 Lys(侧链单点 biotin)–酰胺 C 端”；要求供应商明确连接位点，Aβ 原有 Lys16 不随机生物素化。该 C 端延伸是降低 N 端遮挡的方案选择，其相容性仍需天然参考预实验验证。

| 编号 | 抗原或对照 | 用途 |
|---|---|---|
| T01 | 游离 N 端 Aβ1–16，C 端定点连接生物素 | BLI 主筛选靶标 |
| T02 | 未标记 Aβ1–16 | SPR 定量与溶液竞争，复核标签/表面影响 |
| T03 | 未标记 Aβ1–40 | 较长抗原复核，使用有状态记录的可溶制备物 |
| C01 | N 端乙酰化 Aβ1–16，C 端连接方式与 T01 相同 | N 端修饰敏感性，作为机制对照 |
| C02 | Aβ2–16，保留其游离 N 端，C 端连接方式相同 | Asp1 截短敏感性，作为机制对照 |
| C03 | 固定 Asp1 和末端 Lys、其余残基组成打乱的 16 肽 | 序列顺序反事实，不预设实验阴性 |
| C04 | GSGSGSGSGSGSGSGS，匹配 C 端连接方式 | 无关可溶性肽背景；仍需实际测量 |
| C05 | 无靶标的同类传感器/参考表面 | 固相、载体和标签相关背景 |

短肽建议供应商提供 HPLC 纯度至少 95%、质谱身份和明确的 N/C 端修饰说明。这是本项目建议入组规格。C01/C02 不应被写成所有候选必须不结合：H3 改造可能改变其识别边界，需要逐一解释。

全长 Aβ 的聚集状态是独立变量。由平台按其已验证方法制备和记录批次、处理时间、储存与测量间隔，采用适用的分析 SEC/HPLC 等方法记录分布；ThT 可作为补充但阴性不能单独证明纯单体。未能确认单体时，只能报告对该批已表征制备物的结合，不能将多价聚集体的曲线作为单体 Kd。Aβ1–42 的状态更需单独表征，建议在首轮成功后再扩展。

## 4 样品质控与进入测量的条件

每个抗体保留独立的合成、表达、纯化和编号记录。建议采用适合 Fab 的表达纯化服务；确定系统后再编写宿主、载体和纯化的执行 SOP。

项目建议的入组标准为 SDS-PAGE 纯度至少 90%、分析 SEC 主峰面积至少 90%、工作浓度下无可见沉淀或明显新增高分子峰。浓度以构建对应的消光系数和吸光测量核算，不能统一套用 IgG 的换算系数。必要时以质谱或其他身份检测确认样品。

这些数值是本方案提出的质量门槛，须在候选结果产生前经平台确认。任何样本不达标应记为“不可评价/样品质控失败”，不能算作实验不结合。允许一次预先规定的制备重试；仍失败则保留失败和分母，不以另一条候选替换而不记录。

## 5 天然参考预实验与参数锁定

预实验只使用天然参考、无关抗体和空白，避免按候选表现选择有利条件。起始缓冲液可为 PBS pH 7.4、150 mM NaCl、0.02% Tween-20，温度 25°C。PBS 已含盐时按最终配方核算，避免重复加盐。若改用含 BSA 的商业缓冲液，不再把 BSA 当成独立反筛证据。

BLI 采用低密度固定 T01、溶液中单价 Fab 的方向，使被检测的分子质量来自较大的抗体。以 3 个配体加载条件摸索，例为 5、20、80 nM 肽各接触 120 s；这些是起始浓度而非固定的最终装载量。选择天然参考信号足够、背景低且密度依赖较小的最低可用条件，不沿用大分子抗原的高加载响应作为短肽标准。[3,4]

天然参考用 0、10、30、100、300、1000 nM 范围检查响应和重复性。比较至少两个低装载水平；正式亲和力测量还需检查流速/搅拌和表面密度改变是否显著影响结果。文献中的天然 Fab 亲和力是特定方法和 Aβ 制备条件下的结果，不是本平台必须命中的校准数值。[1]

预实验结束后保存缓冲液、抗原标签、固定密度、接触时间、参考扣除方式、空白分布、样品质控标准和筛选门槛。设计负责人和平台确认后，更新 study_design.json 中的参数状态并锁定版本；之后条件变更另记日期和原因。该文件当前明确为“未锁定”。

## 6 全候选 BLI 初筛

正式初筛采用同一批合格抗原、同一抗体格式和统一缓冲液。21 个抗体各测 30、300、1000 nM，每个浓度两份独立分装的技术重复，共 126 个样品条件。两份重复放在分别随机化的样品板中，避免把生成器、浓度或所有对照放在固定边缘位置。

| 条件 | 每块样品板 | 两块合计 |
|---|---:|---:|
| 21 抗体 × 3 浓度 × 1 技术重复 | 63 | 126 |
| 明码天然参考，300 nM | 3 | 6 |
| 缓冲液空白 | 6 | 12 |
| 合计样品孔 | 72 | 144 |

已生成 SCREEN_SAMPLE_PLATES.csv：每块 96 孔板使用 72 个样品孔，剩余孔标记未分配。该文件是抗体样品板，不是完整仪器方法文件。基线、加载、洗涤、解离等试剂槽/板需由平台按具体 BLI 型号另行配置；仪器测量顺序也需错开对照以覆盖运行前、中、后。

起始运行参数建议为基线 60 s、结合 120 s、解离 300 s、每孔 200 μL、25°C；搅拌可从 1000 rpm 开始并按平台适用范围确认。传感器水化及兼容性按厂家说明执行。初筛优先使用新传感器，避免未知再生条件选择性损伤抗原。[3]

每个被评估的浓度需取得加载目标的曲线及相应无目标参考曲线，再用缓冲液空白作双重扣除。保守资源估算为 144 个样品条件各配一条目标和一条参考传感器曲线，即约 288 次传感器使用，另加预实验；若平台能经验证合并参考或再生，数量可减少，但不可省掉参考数据。

初筛指标定义为结合末端 10 s 的平均响应相对其基线，并完成参考及空白扣除。门槛在天然参考预实验后锁定。建议初始规则为校正响应超过空白均值加 5 倍空白标准差，且重复一致、浓度变化方向合理，参考表面与无关抗体背景不能解释该信号。该规则是项目提出的筛查标准，不是厂家通用阈值，也不提供 Kd。

对明显高于背景的信号可用技术重复 CV 不超过 20% 作操作性检查；接近零或检测边界时不使用 CV 或“几倍阴性”的比值硬判，改标记边界并独立复测。若空白噪声估计接近零，必须采用平台量化下限，不能把任意小正数计为命中。

每板天然参考必须显示预期的可重复响应，空白及无关抗体应在已锁定范围内。天然参考不工作或背景异常时，先判该轮实验无效，不解释设计优劣。所有曲线均保存，包括阴性、异常和被排除的数据。

## 7 SPR 亲和力与动力学定量

初筛阳性全部列入复核队列。资源有限时首批可做最多 3 条设计，加天然参考和无关 Fab；选择依据在揭盲前按重复可测性、背景和可解释的浓度依赖锁定，不按 ECLS/PAE 再挑选。其余初筛阳性保持“待定量”，不能记为阴性。

优先采用与 BLI 不同的呈递方向：通过远离结合面的标签/捕获体系固定单价 Fab，注入未标记 Aβ1–16，避免把生物素肽作为唯一结合证据。参考表面采用相同捕获体系及匹配的无关 Fab。捕获标签、配体活性、浓度和空白必须记录。[3,5]

起始设置可为 Fab 捕获 300–800 RU、流速 30 μL/min、结合 180 s、解离 900 s。装载量要结合抗原/抗体分子量与有效活性核算，并比较较低密度及 60 μL/min 条件检查传质影响；这些起始值须按实际平台调整。不能仅为增强信号不断增加密度。[5]

初始浓度系列为 0、6.25、12.5、25、50、100、200、400、800 nM；在系列中重复一次 100 nM，作操作重复。若响应尚未覆盖足够动态范围，可依照预先记录的规则扩展到 0、31.25、62.5、125、250、500、1000、2000、4000 nM，前提是该范围内样品质量和非特异背景仍合格。各样本实际范围必须报告。

每条进入最终结论的设计和天然参考，目标为 3 个独立表达纯化批次，各批测一条完整浓度系列并含中间浓度重复。若只有同一储备样品在 3 天测量，记为 3 次测量重复，不能称为 3 个独立蛋白制备批次。

仅在曲线、残差、表面密度/流速检查和参数辨识性支持时使用 1:1 动力学模型。快速结合/解离且达到平衡时，可用稳态模型估计 Kd。不能因软件返回数值就接受 kon、koff 或 Kd；禁止跨仪器套用固定 chi-square 数值。[5,6]

报告逐批 Kd、有效浓度范围和质量检查，以及几何均值和范围；有足够数据时报告合适的不确定性估计。kon 单位为 M^-1 s^-1，koff 为 s^-1，Kd 为 M 或 nM，并明确换算。没有饱和、解离时间不足、明显聚集或不可辨识的曲线应报告“当前条件下不能定量”，不能自动填成最高测试浓度的 Kd 或无限 Kd。

## 8 未标记全长抗原与表位复核

对已定量候选，至少在有批次和状态记录的未标记 Aβ1–40 上复核。可沿用经验证的 Fab 捕获 SPR 方向；若出现状态相关多价行为，则只描述对该制备物的结合，不套用单体 1:1 Kd。短肽阳性而较长抗原未复现时，应保留为短肽结合结果，不能宣布全长 Aβ 结合。

表位复核至少包含溶液竞争和 N 端修饰/截短两项。竞争起始方案为固定 300 nM 抗体，与未标记 Aβ1–16 的 0、0.03、0.3、3、30 μM 系列预孵育约 20 min 后测 T01 响应；同时测无关肽竞争。先以天然参考确认平衡和呈递条件。抗体浓度可按已测 Kd 调整并对同一候选固定。竞争 IC50 不直接当作 Kd。

比较 T01 与 C01/C02/C03/C04 的响应时，要使用相同连接方式并核对配体装载与活性，不能把不同负载下的原始响应比直接解释为特异性。N 端封闭或截短导致参考结合下降符合原结构认识；设计若表现不同，可能是识别边界改变，需要实测解释。[1,2]

可增加 BSA 和一种无关可溶性蛋白的反筛作为非特异性风险检查；若缓冲液已含 BSA，则选择其他适合的反筛。反筛阳性需定量或复核，不把一个任意 20% 响应比当成普遍的特异性标准。结论限定为“在所测试面板中”的选择性。

结合和竞争不能证明候选选择了某一种 Aβ 构象。若稿件需要构象选择的主张，需另增 NMR 或复合物结构等直接证据。若需要抗聚集或细胞保护的主张，则另设计带样品自身荧光/散射、抗体无关作用和独立重复控制的功能实验；它们不是本轮“结合验证”的替代品。

## 9 成功判据与停止规则

| 观察结果 | 归类 | 下一步 |
|---|---|---|
| 天然参考不工作或参考背景失控 | 实验无效 | 排查构建、抗原状态、标签与方法，不判候选 |
| 构建/纯度/单体性不达标 | 样本不可评价 | 按记录的规则重制一次，保留分母 |
| 有效筛查未见可重复目标响应 | 当前范围未检出 | 保存曲线，不写成绝对不结合 |
| 只有带标签短肽呈阳性 | 呈递相关/待复核 | 用未标记短肽与较长抗原复核 |
| 未标记短肽可定量，全长尚未复现 | 短肽结合证据 | 限定主张，检查较长抗原状态 |
| 独立批次定量、未标记全长复核及表位证据均成立 | 本轮建议成功终点 | 报告具体候选、条件、Kd 与适用范围 |

本轮不把 Kd ≤100 nM 作为“是否存在结合”的分界。它可以事先列为更高亲和力的次要开发目标，但可重复的较弱结合也应如实报告。若称优于天然参考，需要同格式、同条件、独立批次的配对比较和不确定性支持；一次测得较小 Kd 不足以宣布改进。

若所有合格设计均无有效信号，首先确认参考和检测范围有效，然后报告该批未取得验证结果，不在看过结果后换门槛或隐去失败。筛选、定量和全长复核的分母分别报告；不同阶段未测样本保持待定。

## 10 盲法与记录

BLIND_KEY.json 由研究负责人保管，记录样本盲码、原 ID 和生成器。上机人员领取仅含盲码、浓度、重复与孔位的 SCREEN_SAMPLE_PLATES.csv；明码 QC-native 只用于过程质控。待初筛质量判定和结果表锁定后再揭盲。

每个曲线应关联 run_id、日期、操作者、盲码、构建哈希、蛋白批次、抗原批次、修饰与状态、传感器/芯片、浓度、表面装载、参考扣除、温度、原始文件及 SHA-256。原始数据与处理数据分开保留；缺失、低于检测范围、样本失败和有效阴性分别编码，不以零代替缺失。

分母链为：18 条拟制备设计→实际合成→表达成功→可溶单体→可测→筛查阳性→定量成功→全长复核成功。报告 ProteinMPNN 8 条与 AntiFold 10 条的各阶段计数；该小样本没有预设检测两生成器差异的统计功效。

## 11 资源与建议排期

| 阶段 | 建议时间窗口 | 核心资源 |
|---|---|---|
| 序列与抗原规格确认、参考预制备 | 第 1–2 周 | 构建审核、肽合成规格、参考和无关 Fab |
| 候选表达与质控、天然参考方法开发 | 第 2–4 周 | 21 个抗体样本、凝胶/浓度、分析 SEC、BLI |
| 盲法全候选筛查 | 第 4–5 周 | 2 块样品板、144 个样品条件、约 288 次传感器使用 |
| 命中候选独立批次与 SPR、全长及竞争复核 | 第 5–8 周或更长 | 最多首批 3 条设计、参考和阴性；独立批次与状态合格抗原 |

该时间表是规划估计，取决于平台排期、产量和方法开发。资源分项应向平台询价：Fab 构建/表达、肽身份与定点修饰、分析 SEC、BLI 传感器与机时、SPR 芯片与机时、确认批次和全长抗原质控。本方案没有填入未经报价的人民币预算。

若首批 3 条设计加参考和无关 Fab 共 5 个样本均做 3 独立批次，每批 8 非零浓度、1 空白、1 中间浓度重复，则每种抗原约需 150 个 SPR 注射条件。短肽和全长两种抗原合计约 300 个；参考流道、额外空白、稳定性和方法开发另计。无关 Fab 无可定量结合时保存相应曲线，不强行给 Kd。

## 12 执行前待填信息

实验平台与联系人、可用 BLI/SPR 型号、Fab 或经验证 scFv 格式、审核后构建序列、无关抗体克隆、抗原供应商与完整修饰、独立批次能力、预算和锁定的预实验参数均待确认。准备文件不代表订单、预约或实验已经发生。

## 参考依据

[1] Miles LA, Crespi GAN, Doughty L, Parker MW. Bapineuzumab captures the N-terminus of the Alzheimer's disease amyloid-beta peptide in a helical conformation. Scientific Reports. 2013;3:1302. https://doi.org/10.1038/srep01302

[2] Feinberg H, et al. Crystal structure reveals conservation of amyloid-β conformation recognized by 3D6 following humanization to bapineuzumab. Alzheimer's Research & Therapy. 2014;6:31. https://doi.org/10.1186/alzrt261

[3] Sartorius. Biomolecular Binding Kinetics Assays on the Octet Platform. 官方方法学资料，访问日期 2026-11-18。https://www.sartorius.com/en/products/biolayer-interferometry/bli-resources/biomolecular-binding-kinetics-assays-on-the-octet-platform

[4] Sartorius. Optimizing Kinetics Assays to Avoid Avidity Effects. 官方应用说明，访问日期 2026-11-18。https://www.sartorius.com/en/products/biolayer-interferometry/bli-resources/optimizing-kinetics-assays-to-avoid-avidity-application-note

[5] Cytiva. Biacore application guides, ligand attachment and reference surfaces. 官方应用指南，访问日期 2026-11-18。https://cdn.cytivalifesciences.com/api/public/content/digi-33041-pdf

[6] Cytiva. Biacore X100 Handbook, fitting equations and steady-state affinity. 官方手册，访问日期 2026-11-18。https://d3.cytivalifesciences.com/prod/IFU/BR100810.pdf

来源支持实验设计原则；本方案中的样本数、浓度、时间、质控门槛和成功终点为项目提出的起始设计，须经预实验确认并在候选结果产生前锁定，不能写成已验证事实。
'''


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(encoding='utf-8-sig', newline='') as handle:
        source_rows = list(csv.DictReader(handle))
    rows = {}
    for row in source_rows:
        sample_id = row['sample_id']
        if sample_id in rows:
            assert rows[sample_id]['proposal_sha256'] == row['proposal_sha256']
        else:
            rows[sample_id] = row
    assert len(rows) == 20
    samples = list(rows.values()) + [{'sample_id':'UNRELATED_FAB_PENDING','arm':'control','role':'experimental_negative_pending','h3':'','proposal_sha256':None}]
    rng = random.Random(20261118)
    rng.shuffle(samples)
    key = [{'blind_id':f'B{i:03d}', 'sample_id':r['sample_id'], 'arm':r['arm'] if r['role']=='design' else 'shared_control',
            'role':r['role'], 'construct_proposal_sha256':r['proposal_sha256'], 'construct_approval':'pending'} for i,r in enumerate(samples,1)]
    controls = [r for r in key if r['role'] != 'design']
    assert len(key)==21 and len(controls)==3
    allocation = []
    for replicate in (1,2):
        conditions = [{'blind_id':r['blind_id'],'concentration_nM':c,'technical_replicate':replicate,'purpose':'blinded_sample'}
                      for r in key for c in (30,300,1000)]
        conditions += [{'blind_id':'QC-native','concentration_nM':300,'technical_replicate':i,'purpose':'process_control'} for i in (1,2,3)]
        conditions += [{'blind_id':'BUFFER','concentration_nM':0,'technical_replicate':i,'purpose':'blank'} for i in range(1,7)]
        wells = [f'{r}{c}' for r in 'ABCDEFGH' for c in range(1,13)]
        plate_rng = random.Random(20261118+replicate)
        plate_rng.shuffle(wells)
        for well, condition in zip(wells,conditions):
            allocation.append({'sample_plate':f'S{replicate:02d}','well':well,**condition})
        for well in wells[len(conditions):]:
            allocation.append({'sample_plate':f'S{replicate:02d}','well':well,'blind_id':'UNASSIGNED',
                               'concentration_nM':'','technical_replicate':'','purpose':'unassigned'})
        assert len(conditions)==72
    assert len(allocation)==192
    assert sum(r['purpose']!='unassigned' for r in allocation)==144
    for plate in ('S01','S02'):
        plate_rows=[r for r in allocation if r['sample_plate']==plate]
        assert len({r['well'] for r in plate_rows})==96
    design = {
        'schema_version':1,'date':'2026-11-18','status':'prospective_draft_pending_native_pilot_and_facility_review',
        'parameters_frozen':False,'wetlab_performed':False,'primary_goal':'at_least_one_reproducibly_quantified_design_with_unlabelled_full_length_and_epitope_follow_up',
        'primary_format':'monovalent_Fab_pending_construct_review','screen_total_antibodies':21,
        'designs':{'proteinmpnn':8,'antifold':10},'shared_controls':3,
        'screen_concentrations_nM':[30,300,1000],'technical_replicates':2,
        'screen_candidate_conditions':126,'process_control_conditions':6,'blank_conditions':12,
        'sample_plate_conditions':144,'sample_plates':2,'conditions_per_plate':72,
        'plates_scope':'analyte sample wells only; baseline/load/dissociation reagent layout is instrument-specific and not supplied',
        'conservative_bli_sensor_uses_excluding_pilot':288,
        'confirmation_independent_expression_batches':3,
        'initial_spr_series_nM':[0,6.25,12.5,25,50,100,200,400,800],
        'spr_duplicate_concentration_nM':100,
        'sources':{'experiments/wetlab_bli_v2_20261118/selected_constructs.csv':hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        'operator_instructions':'Keep BLIND_KEY.json with research lead; send only plate CSV and locked assay SOP to assay operator.',
        'claim_boundaries':['does not validate ECLS ranking','no therapeutic efficacy claim','no general generator superiority claim','scramble controls are not established non-binders'],
    }
    wt='DAEFRHDSGYEVHHQK'
    residues=list(wt[1:-1]);random.Random(20261118).shuffle(residues)
    scramble=wt[0]+''.join(residues)+wt[-1]
    assert sorted(scramble)==sorted(wt) and scramble != wt
    design['peptide_counterfactual']={'sequence':scramble,'native_sequence':wt,'fixed_positions':[1,16],'seed':20261118,'status':'counterfactual_not_established_nonbinder'}
    for name,payload in [('study_design.json',design),('BLIND_KEY.json',{'masking_key_do_not_send_to_operator':True,'samples':key})]:
        (OUT/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (OUT/'SCREEN_SAMPLE_PLATES.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(allocation[0]));writer.writeheader();writer.writerows(allocation)
    (OUT/'ASSAY_DESIGN.md').write_text(PLAN.strip()+'\n\nC03 固定种子的组成反事实序列为 '+scramble+'；仅为待合成建议，不是已知实验阴性。\n',encoding='utf-8')
    print(json.dumps({'antibodies':len(key),'sample_conditions':sum(r['purpose']!='unassigned' for r in allocation),'conditions_per_plate':72,
                      'scrambled_peptide_proposal':scramble,'wetlab_performed':False},ensure_ascii=False,indent=2))


if __name__=='__main__':
    build()
