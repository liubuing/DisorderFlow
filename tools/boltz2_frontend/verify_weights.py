#!/usr/bin/env python3
"""Verify mounted Boltz-2 weight artifacts against the pinned sha256 receipt.

Semantics:
- missing file  -> warning, exit stays 0 (boltz auto-downloads on first predict
  from the pinned HF repo/revision recorded in the receipt);
- size or sha256 mismatch on an existing file -> hard failure (a corrupted
  cache would silently poison every downstream prediction).

Paths are env-overridable so the same script works outside the container.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

RECEIPT = Path(os.environ.get(
    "BOLTZ_WEIGHTS_RECEIPT", "/opt/boltz2_frontend/weights.receipt.json"))
CACHE = Path(os.environ.get("BOLTZ_CACHE", "/cache"))
CHUNK = 1 << 20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    problems: list[str] = []
    for name, meta in receipt["files"].items():
        path = CACHE / name
        if not path.is_file():
            print(f"[weights] MISSING {name} (will auto-download on first "
                  f"predict from {receipt['hf_repo']}@{receipt['hf_revision'][:12]})")
            continue
        size = path.stat().st_size
        if size != meta["bytes"]:
            problems.append(f"{name}: size {size} != receipt {meta['bytes']}")
            continue
        digest = sha256(path)
        if digest != meta["sha256"]:
            problems.append(f"{name}: sha256 {digest} != receipt {meta['sha256']}")
        else:
            print(f"[weights] OK {name} ({size} bytes, sha256 {digest[:12]}…)")
    if problems:
        for problem in problems:
            print(f"[weights] MISMATCH {problem}", file=sys.stderr)
        print("[weights] receipt verification FAILED — refusing to predict on a "
              "cache that does not match the pinned weights", file=sys.stderr)
        return 1
    print(f"[weights] receipt verified (recorded {receipt['recorded_at']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
