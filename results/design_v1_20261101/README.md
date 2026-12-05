# Design v1 — 4HIX H3 重设计候选包（2026-11-01）

> **2026-11-18 构建核对更新：** 以下旧 266 aa scFv 保留了部分常数区尾段，不能直接视为审核通过的合成单。候选与原始文件不变；变量区边界建议、251 aa 待审 scFv 和外部实验交付入口见 [v2 交付包](../../experiments/wetlab_bli_v2_20261118/README.md)。实验单位及实际合成/测量安排待定。

## 这是什么

在 4HIX（抗 Aβ N 端 DAEFRH 的 Fab）晶体骨架上，用 ProteinMPNN **只重设计 CDR-H3**
（H:96-107，12 个残基，天然 `VRYDHYSGSSDY`），其余 H/L/A 全部固定。产出可直接送合成
的 Fab 两链与 scFv 序列，外加两个对照。

**这不是结合预测。** 本项目此前的 AAYL 回顾（508 条有 AlphaSeq 估计 Kd 的变体）显示
自研 ECLS 裁判与亲和力 Spearman 仅 +0.02（两个谱系符号相反、CI 跨 0），因此本包
**没有用任何模型分数排序候选**；排序依据只有 MPNN 自身似然与可开发性过滤。

## 文件

| 文件 | 内容 |
|---|---|
| `mpnn_designs.json` | ProteinMPNN 原始输出（120 条，3 种子，T=0.2） |
| `shortlist.csv` | 50 条入选 + native + scramble（H3、MPNN 分数、恢复率、净电荷） |
| `properties.csv` | 每条候选的 scFv 长度 / 预测 MW / pI |
| `synthesis_aa.fasta` | **可直接下单**：Fab VH(219) / VL(219) / scFv(266, VH130-GS-VL115-His6) |
| `af2_input.fasta` | 52 条 AF2 多聚体输入（VH:VL:A） |
| `af2_batch12.fasta` | AF2 先跑 12 条（native + 10 设计 + scramble） |
| `af2_out/` | ColabFold 输出（运行中；见下） |
| `package.json` | 完整溯源：生成参数、过滤规则、每条候选的全部序列 |

## 生成与过滤

- 生成器：ProteinMPNN `v_48_020`，3 个种子（4101/4111/4121）× 40 样本 = 120 条；
  去重后 **60 条唯一序列**（T=0.2 多样性低，平均天然恢复率 0.443）。
- 过滤规则：无 Cys、无 N-X-S/T 糖基化位点、同聚物 ≤3、H3 净电荷 ∈ [−4, +6]、Pro ≤3。
  60/60 通过（本批设计很保守）。
- 多样性：贪心保留与已选序列 Hamming ≥3 的条目，凑满 50。
- **没有任何亲和力/结合模型参与排序**（见上）。

## 对照

| ID | 用途 | 说明 |
|---|---|---|
| `4HIX-native` | 阳性对照 | 天然 H3；应结合 Aβ DAEFRH |
| `4HIX-H3scramble` | 反事实对照 | 组成匹配的 H3 打乱；**不是实验证实的非结合体**，不能替代无关 scFv 阴性 |
| 建议另购 | 实验阴性 | 无关 scFv（如抗溶菌酶 D1.3）或空白载体表达上清 |

## 合成与表达建议

- 格式：scFv（VH-GGGGS×3-VL-His6，266 aa，28.3–28.4 kDa，pI 9.1–9.2）或 Fab（VH 219 + VL 219）。
- 载体/宿主：pcDNA3.4/HEK293 悬浮（Fab 优先）或 pET-22b/大肠杆菌周质表达（scFv，需注意二硫键折叠）。
- 纯化：Fab 用 Protein A/G；scFv 用 Ni-NTA + SEC 单体峰。
- 建议先合成：native + scramble + 8 条设计（总 10 条），其余按结果追加。

## 测量方案（与仓库既有验收判据一致）

1. 表达 + SEC：至少 70% 构建体可溶单体。
2. BLI 初筛：固定生物素-Aβ42（或 DAEFRH 肽），单浓度 100 nM，3 复孔；
   信号 ≥ 外部阴性 3.0 倍、对 BSA 与打乱表位 ≤ 目标 20% 才算 hit。
3. SPR 定量 hit：6 浓度梯度，1:1 Langmuir，报告 kon/koff/KD。
4. 反筛：α-synuclein、tau、BSA、无关肽。
5. 记录分母：合成数 → 表达成功数 → 测到结合数。

## AF2 / 界面 PAE 状态（2026-11-01 已决定不阻塞）

- 环境已打通（WSL `Ubuntu-24.04-D` + venv_wsl、ColabFold 1.6.1、RTX 3080），
  但**单条 444 残基复合物在本机超过 2 小时仍未出分**（XLA pinned-memory 限制），
  吞吐不可用。
- 据此：**AF2/PAE 不作为本包的门禁或排序依据**（见 `docs/DECISION_20261101_MODEL_LINE_CLOSURE.md`）。
  若外部有可用算力，可用 `af2_batch12.fasta` 跑并 `python scripts/design_v1_af2_pae_rank.py` 解析；
  界面 PAE 只做相对排序参考，不是结合证据。
- 本包的选择依据仍是：MPNN 自身似然 + 可开发性过滤。**没有使用任何自研亲和力分数。**

## 首批订购清单（`order_list_v1.csv` / `order_list_v1.fasta`）

| 顺序 | ID | 角色 |
|---:|---|---|
| 1 | 4HIX-native | 阳性对照 |
| 2–9 | 4HIX-D001 … D008 | 设计 |
| 10 | 4HIX-H3scramble | 反事实对照（不是实验阴性；建议另购无关 scFv） |

- 每条含 Fab VH(219)、VL(219)、scFv(266 aa, His6) 三种序列。
- 建议先合成 scFv 格式（成本低），阳性对照 4HIX-native 必须同批表达。

## 边界与风险

1. 全部是计算设计，**零实验数据**；不得在结果出来前写"结合"。
2. 4HIX 在 AF2 训练集内（2012 年沉积），AF2 分数可能偏高。
3. 固定骨架只改 H3：不会产生新表位识别模式，只探索既有 paratope 的局部序列空间。
4. H3 长度固定 12，未探索长度变化。
5. 抗原为 6 残基肽（DAEFRH），界面小，AF2/PAE 判别力有限（见仓库 AF2 边界研究）。

## 复现

```bash
python scripts/benchmark_4hix_mpnn_matched.py --samples 40 --temperature 0.2 \
  --seeds 4101 4111 4121 \
  --work-dir results/design_v1_20261101/mpnn_workdir \
  --out results/design_v1_20261101/mpnn_designs.json
python scripts/design_v1_filter_and_shortlist.py --keep 50
# AF2（WSL）
wsl -d Ubuntu-24.04-D -- bash -lc "cd /mnt/d/biological/DisorderFlow && source venv_wsl/bin/activate && \
  colabfold_batch results/design_v1_20261101/af2_batch12.fasta results/design_v1_20261101/af2_out \
  --model-type alphafold2_multimer_v3 --num-models 1 --num-recycle 1 --num-seeds 1 \
  --random-seed 0 --rank multimer --max-msa 512:1024"
python scripts/design_v1_af2_pae_rank.py
```
