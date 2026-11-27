#!/usr/bin/env python3
"""Generate Boltz-2 input YAMLs for the frozen PAE-v2 confcal panel.

用途：读 results/pae_v2_confcal_v1/panel.json，为每个预测对象写一个 Boltz YAML
（重链 A / 轻链 B / 抗原链 C..，全部挂仅查询 a3m；预注册：无模板无 MSA）。
产物目录 results/pae_v2_confcal_v1/inputs_boltz/，一次 boltz predict 批量消费。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "results/pae_v2_confcal_v1/panel.json"
OUT = ROOT / "results/pae_v2_confcal_v1/inputs_boltz"

CHAIN_IDS = "ABCDEFGH"  # H, L, 抗原链依次排


def main() -> None:
    panel = json.load(open(PANEL, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for target, td in panel["targets"].items():
        for record in td["records"]:
            bundle = json.load(open(ROOT / record["json"], encoding="utf-8"))
            chains = [("heavy", bundle["heavy_seq"]), ("light", bundle["light_seq"])]
            chains += [(f"antigen_{i}", a["sequence"]) for i, a in enumerate(bundle["antigen_chains"])]
            lines = ["version: 1", "sequences:"]
            # panel builder 的 a3m 命名：重链 H / 轻链 L / 抗原链 A1, A2, ...
            msa_names = ["H", "L"] + [f"A{i + 1}" for i in range(len(chains) - 2)]
            for i, (name, seq) in enumerate(chains):
                chain_id = CHAIN_IDS[i]
                msa_rel = f"results/pae_v2_confcal_v1/inputs/{target}/{record['stem']}_msa_{msa_names[i]}.a3m"
                lines += [
                    f"  - protein:",
                    f"      name: {name}",
                    f"      id: {chain_id}",
                    f"      msa: {msa_rel}",
                    f"      sequence: {seq}",
                ]
            yaml_path = OUT / f"{record['stem']}.yaml"
            yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            n += 1
    print(f"wrote {n} Boltz YAMLs -> {OUT}")


if __name__ == "__main__":
    main()
