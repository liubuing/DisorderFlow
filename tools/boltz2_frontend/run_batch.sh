#!/usr/bin/env bash
# Re-run the frozen PAE-v2 confcal panel (200 objects) through the container.
#
# Inputs:  results/pae_v2_confcal_v1/inputs_boltz (query-only a3m; prereg v1:
#          no templates, no MSA)
# Output:  results/pae_v2_confcal_v1/boltz2_docker_rerun/ — the recorded
#          2026-11-15 WSL run (boltz2/boltz_results_inputs_boltz) is never
#          overwritten; the script refuses to run if the rerun dir exists.
#
# Usage: tools/boltz2_frontend/run_batch.sh [--build]
# Env:
#   IMAGE     image tag (default boltz2-frontend)
#   SEED      optional boltz --seed. Recommended for new runs; the recorded
#             2026-11-15 run was unseeded (boltz default, no --seed flag).
#
# After the prediction pass, confidence rows are collected in-place into
# boltz2_docker_rerun/boltz2_results.jsonl using the same metric list as
# scripts/collect_pae_v2_boltz_v1.py.
set -euo pipefail

IMAGE="${IMAGE:-boltz2-frontend}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IN_REL="results/pae_v2_confcal_v1/inputs_boltz"
OUT_REL="results/pae_v2_confcal_v1/boltz2_docker_rerun"
SEED_ARGS=()
if [ -n "${SEED:-}" ]; then
  SEED_ARGS=(--seed "$SEED")
fi

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) HOST_ROOT="$(cygpath -w "$REPO_ROOT")" ;;
  *) HOST_ROOT="$REPO_ROOT" ;;
esac

if [ ! -d "$REPO_ROOT/$IN_REL" ]; then
  echo "[batch] missing $IN_REL — generate it first:" >&2
  echo "        python scripts/build_pae_v2_boltz_inputs_v1.py" >&2
  exit 1
fi
if [ -e "$REPO_ROOT/$OUT_REL" ]; then
  echo "[batch] $OUT_REL already exists; move it away first (this script never" >&2
  echo "        overwrites recorded or previous rerun outputs)" >&2
  exit 1
fi

if [ "${1:-}" = "--build" ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" "$REPO_ROOT/tools/boltz2_frontend"
fi

# --shm-size: torch multiprocessing shares tensors through /dev/shm; the
# Docker default of 64 MB crashes prediction with "No space left on device".
MSYS_NO_PATHCONV=1 docker run --gpus all --rm \
  --shm-size 8g \
  -v "$HOST_ROOT:/workspace" \
  -v "$HOST_ROOT/data/boltz_cache:/cache" \
  -w /workspace \
  "$IMAGE" \
  predict "$IN_REL" \
    --out_dir "$OUT_REL" \
    --cache /cache \
    --accelerator gpu \
    --output_format pdb \
    --write_full_pae \
    --no_kernels \
    "${SEED_ARGS[@]}"

echo "[batch] collecting confidence rows ..."
MSYS_NO_PATHCONV=1 docker run --rm -i \
  --entrypoint python \
  -v "$HOST_ROOT:/workspace" \
  -w /workspace \
  "$IMAGE" - "$OUT_REL" <<'PY'
import glob
import json
import sys
from pathlib import Path

out_rel = Path(sys.argv[1])
panel = json.loads(Path("results/pae_v2_confcal_v1/panel.json").read_text())
labels = {}
for td in panel["targets"].values():
    for r in td["records"]:
        labels[r["stem"]] = (r["target"], r["arm"], r["binding_score"])

metrics = ["iptm", "ptm", "complex_plddt", "complex_iplddt", "complex_ipde",
           "complex_pde", "protein_iptm", "ligand_iptm", "confidence_score",
           "rank"]

rows = []
pattern = str(out_rel / "boltz_results_*" / "predictions" / "*"
              / "confidence_*_model_0.json")
for f in sorted(glob.glob(pattern)):
    stem = Path(f).parent.name
    if stem not in labels:
        continue
    data = json.loads(Path(f).read_text())
    row = {"stem": stem, "target": labels[stem][0], "arm": labels[stem][1],
           "binding_score": labels[stem][2]}
    row.update({m: data.get(m) for m in metrics})
    rows.append(row)

out = out_rel / "boltz2_results.jsonl"
out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8",
               newline="\n")
print(f"[batch] collected {len(rows)}/{len(labels)} rows -> {out}")
PY
echo "[batch] done -> $OUT_REL"
