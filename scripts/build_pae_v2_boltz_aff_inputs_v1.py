#!/usr/bin/env python3
"""Generate Boltz-2 affinity-head input YAMLs for the frozen PAE-v2 panel.

用途：复制 inputs_boltz/*.yaml 并追加 properties: [{affinity: {binder: C}}]
（binder=首个抗原链，与 AF2 臂修正案同一规则），写
results/pae_v2_confcal_v1/inputs_boltz_aff/。面板与标签零改动（预注册：
affinity_arm 段，frozen_before_scoring 2026-11-16）。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "results/pae_v2_confcal_v1/panel.json"
SRC = ROOT / "results/pae_v2_confcal_v1/inputs_boltz"
OUT = ROOT / "results/pae_v2_confcal_v1/inputs_boltz_aff"

# Boltz YAML 链 ID 布局（生成器 build_pae_v2_boltz_inputs_v1.py）：
# A=重链 B=轻链 C..=抗原链 → binder 恒为首条抗原链 = C
BINDER_CHAIN = "C"


def main() -> None:
    panel = json.load(open(PANEL, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for target, td in panel["targets"].items():
        for record in td["records"]:
            src = SRC / f"{record['stem']}.yaml"
            lines = src.read_text(encoding="utf-8").splitlines()
            out_lines = list(lines)
            if not any(line.strip().startswith("properties:") for line in out_lines):
                out_lines += [
                    "    properties:",
                    f"      - affinity:",
                    f"          binder: {BINDER_CHAIN}",
                ]
            (OUT / f"{record['stem']}.yaml").write_text(
                "\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
            n += 1
    print(f"wrote {n} affinity YAMLs -> {OUT}")


if __name__ == "__main__":
    main()
