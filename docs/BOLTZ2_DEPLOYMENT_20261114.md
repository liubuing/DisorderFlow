# Boltz-2 部署记录（WSL2 + RTX 3080，2026-11-14）

> 性质：部署冒烟记录，非筛选/排序结果。冒烟对象是已知晶体复合物 4HIX
>（anti-Aβ 抗体 + Aβ(1-6) 肽 DAEFRH），用于验证链路完整性。

## 环境

- WSL 发行版 `Ubuntu-24.04-D`（Python 3.12.3），venv：`venv_wsl_boltz/`
- `boltz==2.2.1`，torch 2.15.0+cu132，CUDA 直通正常
- 权重（HuggingFace `boltz-community/boltz-2`，经 hf-mirror 下载，共 6.2GB）：
  - `data/boltz_cache/boltz2_conf.ckpt`（2.29GB）
  - `data/boltz_cache/boltz2_aff.ckpt`（2.06GB，affinity 头，PAE-v2 用）
  - `data/boltz_cache/mols.tar`（1.86GB，首跑自动解包到 `data/boltz_cache/mols/`）

## 关键坑（复跑必读）

1. **`cuequivariance_torch` 硬依赖**：boltz 2.2.1 的 triangle 内核在
   `triangular_mult.py:92` 无条件走 `kernel_triangular_mult`，缺失即推理崩溃；
   且 `cuequivariance_ops_torch` 的预编译内核与 torch 2.15+cu132 不兼容
   （装了也 ImportError）。**解法：CLI 加 `--no_kernels`** 走纯 PyTorch 路径。
2. **无 MSA 输入会被拒**：需为每条蛋白链提供 a3m。冒烟用"仅查询序列"的
   a3m（`inputs/boltz_smoke/msa/chain_{A,B,C}.a3m`），YAML 内以
   `msa: <path>` 挂接。真实运行可接 `--use_msa_server` 或本地 MSA。
3. 默认 checkpoint 即 Boltz-2（2.2.x），无需 `--checkpoint`。

## 冒烟结果（2026-11-14）

- 输入：`inputs/boltz_smoke/4hix_smoke.yaml`（重链 219 + 轻链 219 + 肽 6 残基）
- 命令：`boltz predict ... --accelerator gpu --output_format pdb --write_full_pae --no_kernels`
- 耗时：**1 分 42 秒**（3080，200 diffusion steps，1 sample）
- 产物（`results/boltz_smoke_4hix_v1/boltz_results_4hix_smoke/predictions/4hix_smoke/`）：
  `4hix_smoke_model_0.pdb`（3,378 ATOM）+ `confidence_*.json` +
  `pae_*.npz` + `pde_*.npz`，failed examples = 0
- 置信度字段齐全（PAE-v2 三模型校准研究所需全部在位）：
  `iptm=0.975, ptm=0.978, complex_plddt=0.973, complex_ipde, complex_pde=0.268,
  pair_chains_iptm, protein_iptm, chains_ptm, ligand_iptm, confidence_score, rank`
  （数值仅证明链路输出正常——native 复合物重建高置信是预期行为，不构成任何
  筛选/判别主张；native-vs-shuffle 的置信度区分力正是 PAE-v2 要测的对象）

## 下一步（PAE-v2 预注册范围）

1. 在 SAbDab Ab-Ag 冻结面板上批量跑 Boltz-2（native + composition-shuffle 臂），
   与 AF2 v3 ipTM/PAE、Chai-1 并列，产出三模型置信度-结合校准曲线
2. affinity head（boltz2_aff.ckpt）输出加入同一面板
3. 全部走 AbBiBench harness（`scripts/acquire_abbibench_*.py`）统一指标

---

2026-11-16 补记：本 venv 的软件与权重已固化为可复现 Docker 镜像，
见 `docs/BOLTZ2_DOCKER_REPRO_20261116.md` 与 `tools/boltz2_frontend/`。
后续 Boltz-2 调用一律走该镜像（`run_batch.sh` 为正典命令）。
