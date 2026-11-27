# Boltz-2 前端 Docker 可复现封装（2026-11-16）

> 性质：部署/复现记录，非筛选/排序结果。将 PAE-v2 三模型中的**新前端
> Boltz-2** 从 ad-hoc WSL venv 固化为带双层凭据的 Docker 镜像
> （`tools/boltz2_frontend/`），使已出数的 200 对象批次
> （`results/pae_v2_confcal_v1/boltz2`，2026-11-15）不再依赖单一 venv 的存续。

## 动机

`venv_wsl_boltz` 是手工搭建、无版本锁定的环境。任何第三方（或未来的我们）
要复现 Boltz-2 臂，都需要：同样的 99 个包版本 + 同样的 6.2 GB 权重。
本封装把两者都做成可校验的凭据，而不是"相信我的 venv"。

## 镜像内容（两层凭据）

**软件层**：基础镜像 `python:3.12-slim`；`requirements-lock.txt` 从
`venv_wsl_boltz` 的 dist-info 逐包精确冻结（99 包；boltz 2.2.1、
torch 2.15.0+cu132——实测 PyPI 默认 wheel 即 cu132 构建、
cuequivariance 0.13.0 无预编译 ops）。构建日志在镜像内自检打印
`torch 2.15.0+cu132 / cuda 13.2` 与 `boltz 2.2.1`。

- lock 与 boltz 自身 pin 的一处已知分歧：venv 里 click 为 8.5.1，而
  boltz 2.2.1 元数据钉 `click==8.1.7`（装后升级所致）。镜像以
  `--no-deps` 安装整份闭集，忠实复现**实际工作过**的组合（该组合跑完了
  200 对象批次），而非解析器偏好的组合。
- 权重不进镜像（6.2 GB）：运行时把 `data/boltz_cache` 挂载到 `/cache`；
  缺失时 boltz 首跑自动下载（`HF_ENDPOINT=https://hf-mirror.com` 可走镜像）。

**权重层**：`weights.receipt.json` 记录三件产物的 sha256 + 字节数 +
HF repo/revision（`boltz-community/boltz-2` @ `6fdef46d…`）。容器入口
默认先校验：缺失→警告放行（等自动下载）；大小/sha256 不符→**拒绝预测**
（坏缓存会无声污染所有下游预测）。

追加便利层（2026-11-16，位于 pip 锁定层之后，不触碰其构建缓存）：
`zh_CN.UTF-8` locale + `TZ=Asia/Shanghai`。`date`/shell 输出按北京时间
中文渲染；locale 只管文本与时区格式，数值与冻结栈不受影响。注意这不会
把 boltz/torch 自身的英文日志翻译成中文，Docker Desktop 界面也无语言
选项（官方仅英文）。

## 构建与运行

```bash
docker build -t boltz2-frontend tools/boltz2_frontend   # 上下文=工具目录，data/ 不进 context
tools/boltz2_frontend/run_smoke.sh                      # 4HIX 冒烟（--verify-only 只校验已有产物）
tools/boltz2_frontend/run_batch.sh                      # 200 对象重跑，SEED=… 可加种子
```

- GPU：`--gpus all`（Docker Desktop WSL2 后端即可，CUDA 用户态全在
  pip wheel 里，宿主只需内核驱动）；**必须 `--shm-size 8g`**——torch
  多进程经 `/dev/shm` 共享张量，Docker 默认 64 MB 实测必崩
  （"No space left on device"，本次封装过程踩坑并已固化进脚本）。
- `run_batch.sh` 只写 `results/pae_v2_confcal_v1/boltz2_docker_rerun/`，
  对已存在的目录直接拒跑，绝不覆盖 2026-11-15 已记录结果；跑完自动按
  `collect_pae_v2_boltz_v1.py` 同一指标清单收集 jsonl。

## 容器内 4HIX 冒烟（2026-11-16 实测）

| 指标 | 容器（Docker） | WSL 记录（2026-11-14） |
|---|---:|---:|
| iptm | 0.9751 | 0.975 |
| ptm | 0.9774 | 0.978 |
| complex_plddt | 0.9727 | 0.973 |
| complex_pde | 0.2678 | 0.268 |
| ATOM 记录数 | 3,378 | 3,378 |
| failed examples | 0 | 0 |
| 预测耗时 | 2 分 22 秒 | 1 分 42 秒 |

两次均为**无种子**扩散采样，逐位一致不被主张也不被断言（run_smoke 的
校验只断言字段齐全与产物完整，数值仅并排展示）；一致到第三位小数 +
ATOM 数完全相等，证明环境复现成立。耗时差来自容器开销与首次 mols 处理。

字段勘误：boltz 2.2.1 单样本运行**不输出 `rank` 键**——部署文档
（2026-11-14）的字段清单把 rank 列入系宽列；两次运行的 JSON 均无此键，
`collect_pae_v2_boltz_v1.py` 以 `.get()` 读取得 None。冒烟校验的必需
字段集以实际 JSON 为准（11 项）。

## 诚实边界

1. 记录的 2026-11-15 批次**未加 `--seed`**（boltz 默认无种子）。Docker
   重跑复现的是管线与分布级统计，不是逐对象逐位数值；确定性新跑请用
   `SEED=… tools/boltz2_frontend/run_batch.sh`。
2. `run_batch.sh` 的命令行是从记录的输入/输出布局 + 冒烟旗标重建的
   **正典命令**；当年 WSL 的逐字命令行未留档。自 2026-11-16 起，本脚本
   为仓内 Boltz-2 的规范调用方式。
3. affinity 头（boltz2_aff.ckpt，已在凭据内）照旧不可用于蛋白 binder：
   boltz 2.2.1 的 affinity 路径在 schema 层拒绝蛋白链（见
   `docs/PAE_V2_CONFIDENCE_CALIBRATION_RESULT_20261115.md`）。
4. 验证环境：Docker Desktop 29.6.2（WSL2 后端）+ RTX 3080（Ampere，
   sm_86），Windows 侧 Git Bash 调用（脚本已处理 MSYS 路径改写）。
   其它机器/驱动未验证，但镜像不含任何宿主特定内容。

## 文件清单（tools/boltz2_frontend/）

| 文件 | 作用 |
|---|---|
| `Dockerfile` | 镜像定义（python:3.12-slim + `--no-deps` 装整份 lock） |
| `requirements-lock.txt` | 99 包精确冻结（头部含再生命令） |
| `weights.receipt.json` | 权重 sha256/字节数/HF revision 凭据 |
| `verify_weights.py` | 容器内/外的权重校验器 |
| `entrypoint.sh` | 默认校验权重后 `exec boltz`（`VERIFY_WEIGHTS=0` 跳过） |
| `run_smoke.sh` | 4HIX 冒烟 + 产物与字段校验 |
| `run_batch.sh` | 200 对象面板重跑 + jsonl 收集 |
| `README.md` | 使用说明与边界 |
