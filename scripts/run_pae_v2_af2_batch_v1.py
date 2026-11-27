#!/usr/bin/env python3
"""AF2-multimer-v3 batch driver for the frozen PAE-v2 confcal panel.

用途：按 panel.json 逐对象调用 modules/af2_jax_runner.run_multimer_prediction
（single-sequence 模式，无模板无 MSA），收集 iptm/ptm/plddt/interface_pae/max_pae，
写 results/pae_v2_confcal_v1/af2/af2_results.jsonl（可断点续跑）。
预注册修正案：多抗原链靶点（4fqi_h1）只取 manifest 首条抗原链。
在 WSL venv_wsl（JAX GPU）中运行。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/d/biological/DisorderFlow")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "modules"))

from modules.af2_jax_runner import run_multimer_prediction  # noqa: E402

PANEL = ROOT / "results/pae_v2_confcal_v1/panel.json"
OUT_DIR = ROOT / "results/pae_v2_confcal_v1/af2"
OUT = OUT_DIR / "af2_results.jsonl"
AA = set("ACDEFGHIKLMNPQRSTVWY")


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


def main() -> None:
    panel = json.load(open(PANEL, encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = load_done()
    print(f"resume: {len(done)} stems already scored", flush=True)
    for target, td in panel["targets"].items():
        for record in td["records"]:
            stem = record["stem"]
            if stem in done:
                continue
            bundle = json.load(open(ROOT / record["json"].replace("\\", "/"), encoding="utf-8"))
            ab_seq = f"{bundle['heavy_seq']}:{bundle['light_seq']}"
            # 修正案：多抗原链靶点取首条
            antigen = bundle["antigen_chains"][0]["sequence"]
            antigen = "".join(aa for aa in antigen.upper() if aa in AA)
            t0 = time.time()
            try:
                result = run_multimer_prediction(
                    ab_seq, antigen, num_recycle=3, jax_random_seed=42,
                    return_structure=False, model_number=1)
                row = {
                    "stem": stem, "target": target, "arm": record["arm"],
                    "binding_score": record["binding_score"],
                    "iptm": result.get("iptm"), "ptm": result.get("ptm"),
                    "plddt": result.get("plddt"),
                    "interface_pae": result.get("interface_pae"),
                    "max_pae": result.get("max_pae"),
                    "success": bool(result.get("success", True)),
                    "elapsed_sec": round(time.time() - t0, 1),
                }
            except Exception as exc:  # 记录失败并继续
                row = {"stem": stem, "target": target, "arm": record["arm"],
                       "binding_score": record["binding_score"],
                       "success": False, "error": str(exc)[:200],
                       "elapsed_sec": round(time.time() - t0, 1)}
            with OUT.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(row) + "\n")
            print(f"{stem}: iptm={row.get('iptm')} elapsed={row['elapsed_sec']}s "
                  f"success={row['success']}", flush=True)


if __name__ == "__main__":
    main()
