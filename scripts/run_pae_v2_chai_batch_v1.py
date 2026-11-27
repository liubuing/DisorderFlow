#!/usr/bin/env python3
"""Chai-1 batch driver for the frozen PAE-v2 confcal panel.

用途：按 panel.json 逐对象写 FASTA（重链/轻链/抗原链，全部 protein 实体），
调用 chai_lab.chai1.run_inference（无 MSA、无模板、1 个 diffusion sample），
收集输出置信度，写 results/pae_v2_confcal_v1/chai1/chai1_results.jsonl
（可断点续跑）。在 WSL venv_wsl_chai（GPU）中运行。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/biological/DisorderFlow")
PANEL = ROOT / "results/pae_v2_confcal_v1/panel.json"
OUT_DIR = ROOT / "results/pae_v2_confcal_v1/chai1"
OUT = OUT_DIR / "chai1_results.jsonl"
# 分块运行参数：--limit N = 本次进程最多新评分 N 条（防 chai-lab CPU RAM 逐条累积：
# WSL VM 20GB 上限内 python RES 会爬到 16GB+ 导致分配抖动；每块新进程彻底释放）
LIMIT = None
if "--limit" in sys.argv:
    LIMIT = int(sys.argv[sys.argv.index("--limit") + 1])

# chai-lab 输出 scores.model_*.npz 的已知字段（收集存在的）
METRICS = ["chain_iptm", "chain_ptm", "chain_pae", "iptm", "ptm", "pde", "plddt"]


def load_done() -> set[str]:
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["stem"])
                except Exception:
                    pass
    return done


def collect_scores(work_dir: Path) -> dict:
    """从 run_inference 的输出目录收集置信度字段。"""
    out = {}
    for npz in sorted(work_dir.glob("scores.model_*.npz")):
        data = np.load(npz)
        for metric in METRICS:
            if metric in data.files:
                value = data[metric]
                # chain 级字段取均值，全局字段取标量
                if value.ndim == 0:
                    out[metric] = float(value)
                else:
                    out.setdefault(f"{metric}_mean", float(value.mean()))
    return out


def main() -> None:
    import torch
    from chai_lab.chai1 import run_inference

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    panel = json.load(open(PANEL, encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = load_done()
    print(f"resume: {len(done)} stems already scored", flush=True)
    fasta_dir = OUT_DIR / "fastas"
    fasta_dir.mkdir(exist_ok=True)

    scored_this_run = 0
    for target, td in panel["targets"].items():
        if LIMIT is not None and scored_this_run >= LIMIT:
            break
        for record in td["records"]:
            if LIMIT is not None and scored_this_run >= LIMIT:
                break
            stem = record["stem"]
            if stem in done:
                continue
            scored_this_run += 1
            bundle = json.load(open(ROOT / record["json"].replace("\\", "/"), encoding="utf-8"))
            chains = [("heavy", bundle["heavy_seq"]), ("light", bundle["light_seq"])]
            chains += [(f"antigen_{i}", a["sequence"]) for i, a in enumerate(bundle["antigen_chains"])]
            fasta_path = fasta_dir / f"{stem}.fasta"
            with fasta_path.open("w", encoding="ascii", newline="\n") as handle:
                for name, seq in chains:
                    handle.write(f">protein|{name}\n{seq}\n")
            work_dir = OUT_DIR / f"pred_{stem}"
            work_dir.mkdir(exist_ok=True)
            for stale in work_dir.iterdir():
                if stale.is_dir():
                    for child in stale.iterdir():
                        child.unlink()
                else:
                    stale.unlink()
            t0 = time.time()
            try:
                run_inference(
                    fasta_path,
                    output_dir=work_dir,
                    use_msa_server=False,
                    use_templates_server=False,
                    num_diffn_samples=1,
                    num_trunk_recycles=3,
                    device=device,
                )
                row = {"stem": stem, "target": target, "arm": record["arm"],
                       "binding_score": record["binding_score"],
                       **collect_scores(work_dir), "success": True}
            except Exception as exc:
                row = {"stem": stem, "target": target, "arm": record["arm"],
                       "binding_score": record["binding_score"],
                       "success": False, "error": str(exc)[:200]}
            row["elapsed_sec"] = round(time.time() - t0, 1)
            with OUT.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(row) + "\n")
            # 跨预测显存卫生：chai-lab 的 ESM/模型缓存会累积，不清空会在
            # ~70 条后进入分配器抖动（实测 103s/条 -> 310s/条，显存 19.8/20GB）
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            print(f"{stem}: success={row['success']} elapsed={row['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
