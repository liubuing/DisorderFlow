# 疾病靶点设计口径 v1（2026-11-21 定稿）

> 位置分工：**「靶点约束」模式承担接口级约束设计**（上传靶点+抗体结构、表位距离约束）；
> **「疾病靶点」模式是知识库驱动的快速序列级设计**。本文件只约束后者。

## 靶点/表位参与边界

| 环节 | 参与方式 | 不做什么 |
|---|---|---|
| 设计几何 | 支架有真实 PDB（知识库 `pdb_file`，如 5IMK 链 B）→ 用真实结构做条件；无结构支架（cAb1/4xm4）→ α-helix 模板并在日志标注"非真实折叠" | 不做对接，不假设抗体-抗原相对姿态 |
| 表位 | ① provenance：进 manifest 与运行日志；② 表面性质报告（正/负电、疏水、极性、平均相对 SASA），供 CDR 互补性人工判读 | 不参与打分，不改设计区域（界面已拆成「靶点表位」与「设计区域」两个字段） |
| 验证 | **可选开关（默认关）**：CDR 嫁接回支架全长序列 + 表位连续肽段 → ColabFold `alphafold2_multimer_v3`（×1 recycle，`--msa-mode single_sequence`）→ `apply_cascade_af2`（misfolding 阈值）→ `Quality` 按 `confidence.iptm_high/medium` 分档 | 开关关闭时，靶点完全不进入任何分数；日志明确标注 |

MSA 固定 `single_sequence` 的理由：被验证的是**新设计**的 CDR 序列，同源序列近乎为零，
MSA 不提供信息；同时使验证在 WSL 无外网的环境下可离线运行（`validate_sequences`
的其他调用方不传 `msa_mode`，行为不变，历史可比性不受影响）。

环境依赖（2026-11-21 修复）：Git Bash 启动的 Windows 进程会把 `XDG_CACHE_HOME`
改写成 `<Git根>/mnt/...`，经 WSLENV 传入 WSL 后 colabfold 缓存解析错位、误触发在线
下载。`runtime_environment.colabfold_environment` 现已修复该值；colabfold 参数缓存
统一在 `D:\DisorderFlowRuntime\cache\wsl\colabfold\params`（12 个文件齐全，含
multimer_v3 全部 5 个模型），Ubuntu-24.04-D 与 Debian-D 均可见。

## 关键语义

1. **区域编号**：设计区域/CDR 区间一律是**支架序列上的 1-based 闭区间**，
   与 `modules/bfn_loader.parse_region_spec` 一致（该解析器转成 0-based
   positional 索引供 MaskRegion 使用）。链号取支架元数据 `chain`
   （5IMK 是链 B；5IMK PDB 内部 resseq 从 0 起编号不影响遮蔽，因为遮蔽按
   链内位置序而非 resseq）。
2. **嫁接**：BFN 输出是 CDR 区域序列（区间总宽必须与设计序列等长，否则该候选
   跳过验证并在日志注明）；ProteinMPNN/ESM-IF 重设计整条链，输出即全长。
   嫁接实现在 `webapp/graft.py`（纯函数，可单测）。
3. **表位肽**：优先取覆盖全部表位残基的最小连续区段（封顶 45 aa）；超长退化为
   最长连续 run；仍 <6 aa 或残基缺失 → 回落到知识库文献表位
   `known_epitopes`，仍失败则整个验证跳过（不吞掉设计结果）。
4. **配置**：级联阈值/权重来自 `app_config.misfolding_disease.cascade`；
   Quality 分档来自 `app_config.confidence`。

## 产物

- 结果表：Rank / Sequence / PPL / pLDDT / ipTM（AF2 开启时附加
  AF2 pLDDT / AF2 ipTM / AF2 maxPAE / Quality）。
- `design.fasta`：工具原始输出（区域或整链）。
- `disease_complex.fasta`（仅 AF2 验证成功时）：全长嫁接序列，header 含
  scaffold/target/epitope/antigen_peptide/rank/iptm provenance。
- `af2_complex/`：ColabFold 输出（ranked pdb 摘录进 run manifest）。

## 明确不做（留给后续口径）

- 抗原条件注入的 BFN 设计（ASCA/antigen adapter 路线）——需要复合物姿态来源；
- 物理打分（Rosetta dG / FastRelax）——闭环模式已有，不在快速档重复；
- 交叉对接（docking）——若需要，走「靶点约束」模式或 HDOCK 管线。
