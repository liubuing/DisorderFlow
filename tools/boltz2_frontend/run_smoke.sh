#!/usr/bin/env bash
# End-to-end smoke check of the boltz2-frontend image.
#
# Runs the recorded 4HIX deployment smoke (docs/BOLTZ2_DEPLOYMENT_20261114.md)
# inside the container on the GPU, then verifies output completeness and the
# PAE-v2 required confidence fields. Output goes to a *_docker_v1 directory
# and never touches the recorded WSL smoke result.
#
# Usage: tools/boltz2_frontend/run_smoke.sh [--build|--verify-only]
#   --build         force a rebuild of the image
#   --verify-only   skip prediction, only verify an existing smoke output
# Env:
#   IMAGE     image tag (default boltz2-frontend)
set -euo pipefail

IMAGE="${IMAGE:-boltz2-frontend}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

BUILD=0
VERIFY_ONLY=0
case "${1:-}" in
  --build) BUILD=1 ;;
  --verify-only) VERIFY_ONLY=1 ;;
esac

# Git Bash on Windows mangles POSIX-looking -v arguments; hand Docker a
# Windows-style host path there. No-op on Linux/WSL.
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) HOST_ROOT="$(cygpath -w "$REPO_ROOT")" ;;
  *) HOST_ROOT="$REPO_ROOT" ;;
esac

if [ "$BUILD" = 1 ] || { [ "$VERIFY_ONLY" = 0 ] && ! docker image inspect "$IMAGE" >/dev/null 2>&1; }; then
  docker build -t "$IMAGE" "$REPO_ROOT/tools/boltz2_frontend"
fi

OUT_REL="results/boltz_smoke_4hix_docker_v1"

if [ "$VERIFY_ONLY" = 0 ]; then
  # --shm-size: torch multiprocessing shares tensors through /dev/shm; the
  # Docker default of 64 MB crashes prediction with "No space left on device".
  MSYS_NO_PATHCONV=1 docker run --gpus all --rm \
    --shm-size 8g \
    -v "$HOST_ROOT:/workspace" \
    -v "$HOST_ROOT/data/boltz_cache:/cache" \
    -w /workspace \
    "$IMAGE" \
    predict inputs/boltz_smoke/4hix_smoke.yaml \
      --out_dir "$OUT_REL" \
      --cache /cache \
      --accelerator gpu \
      --output_format pdb \
      --write_full_pae \
      --no_kernels
fi

echo "[smoke] verifying outputs ..."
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
# Eleven fields verified present in both the recorded WSL smoke output and
# this container's output; scripts/collect_pae_v2_boltz_v1.py consumes them.
# (boltz 2.2.1 single-sample runs emit no "rank" key — its collector reads it
# with .get() and stores None; it is therefore NOT a required field here.)
required_fields = [
    "iptm", "ptm", "complex_plddt", "complex_iplddt", "complex_ipde",
    "complex_pde", "pair_chains_iptm", "protein_iptm", "chains_ptm",
    "ligand_iptm", "confidence_score",
]
# Recorded WSL smoke values (2026-11-14). Reference only: both runs are
# unseeded diffusion samples, so exact-value equality is NOT asserted.
reference = {"iptm": 0.975, "ptm": 0.978, "complex_plddt": 0.973,
             "complex_pde": 0.268}

preds = sorted(glob.glob(str(out_rel / "boltz_results_*" / "predictions" / "*")))
assert len(preds) == 1, f"expected exactly one prediction dir, got {preds}"
pred = Path(preds[0])

pdb_files = list(pred.glob("*_model_0.pdb"))
conf_files = list(pred.glob("confidence_*_model_0.json"))
pae_files = list(pred.glob("pae_*_model_0.npz"))
assert pdb_files and conf_files and pae_files, f"incomplete outputs in {pred}"

n_atoms = sum(1 for line in pdb_files[0].read_text().splitlines()
              if line.startswith("ATOM"))
conf = json.loads(conf_files[0].read_text())
missing = [f for f in required_fields if conf.get(f) is None]
assert not missing, f"missing confidence fields: {missing}"

print(f"[smoke] OK: {n_atoms} ATOM records, "
      f"all {len(required_fields)} confidence fields present")
for key, ref in reference.items():
    print(f"[smoke] {key} = {conf[key]:.4f} (recorded WSL smoke: {ref}, unseeded)")
print(f"[smoke] outputs: {pred}")
PY
echo "[smoke] PASS"
