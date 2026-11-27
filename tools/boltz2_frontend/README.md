# boltz2-frontend

Reproducible Docker image for the **Boltz-2** structure-prediction frontend —
the newest of the three sequence co-folding frontends in the PAE-v2
confidence-calibration study (Boltz-2 / AF2-multimer v3 / Chai-1).

## Why

The recorded PAE-v2 Boltz-2 batch (200 objects,
`results/pae_v2_confcal_v1/boltz2`, numbers reported 2026-11-15) ran in an
ad-hoc WSL venv (`venv_wsl_boltz`). This image pins that exact software
environment so the frontend can be re-run on any machine with Docker + an
NVIDIA GPU, without depending on that venv.

| Layer | Pin |
|---|---|
| Base | `python:3.12-slim` |
| Python packages | `requirements-lock.txt` — package-exact freeze of `venv_wsl_boltz` (99 pkgs: boltz 2.2.1, torch 2.15.0 / CUDA 13.2, cuequivariance 0.13.0 without ops, …) |
| Weights | `weights.receipt.json` — sha256 of `boltz2_conf.ckpt`, `boltz2_aff.ckpt`, `mols.tar` (HF `boltz-community/boltz-2` @ `6fdef46d…`) |

Weights (6.2 GB) are **not** baked into the image. Mount the existing
`data/boltz_cache` at `/cache` (the run scripts do this), or let boltz
auto-download them on first predict — set `HF_ENDPOINT=https://hf-mirror.com`
behind constrained networks. The entrypoint verifies mounted weights against
the receipt before every run (`VERIFY_WEIGHTS=0` skips the ~6.2 GB hash);
missing files are a warning (they auto-download), size/sha256 mismatches
abort.

## Build

```bash
docker build -t boltz2-frontend tools/boltz2_frontend
```

The build context is the tool directory only — the multi-GB `data/` tree
never enters the context. `--build-arg PIP_INDEX_URL=<mirror>` selects a PyPI
mirror at build time.

## GPU prerequisites

Docker Desktop (WSL2 backend) or any Docker with `nvidia-container-toolkit`,
plus an NVIDIA driver new enough for CUDA 13.2 userland. The CUDA userland
itself ships inside the pip wheels; only the kernel driver comes from the
host. Smoke-tested on RTX 3080 (Ampere, sm_86). The run scripts pass
`--shm-size 8g` — required, because torch multiprocessing shares tensors
through `/dev/shm` and the Docker default of 64 MB crashes prediction.
CPU fallback works with `--accelerator cpu` but is not recommended.

## Smoke test (recorded 4HIX deployment smoke)

```bash
tools/boltz2_frontend/run_smoke.sh --build
```

Runs `boltz predict inputs/boltz_smoke/4hix_smoke.yaml --accelerator gpu
--output_format pdb --write_full_pae --no_kernels` in the container against
the mounted cache, then verifies PDB/PAE/confidence completeness and the
eleven PAE-v2 required confidence fields. Output lands in
`results/boltz_smoke_4hix_docker_v1/` and never touches the recorded WSL
smoke result.

## Re-running the frozen PAE-v2 panel (200 objects)

```bash
tools/boltz2_frontend/run_batch.sh                # unseeded, matches the recorded run
SEED=20261116 tools/boltz2_frontend/run_batch.sh  # seeded, recommended for new runs
```

Reads `results/pae_v2_confcal_v1/inputs_boltz/` (generate with
`scripts/build_pae_v2_boltz_inputs_v1.py` if absent) and writes
`results/pae_v2_confcal_v1/boltz2_docker_rerun/` — the recorded 2026-11-15
run is never overwritten. After the prediction pass the script collects
`boltz2_docker_rerun/boltz2_results.jsonl` with the same metric list as
`scripts/collect_pae_v2_boltz_v1.py`, so rerun-vs-recorded comparison is a
plain `jsonl` join on `stem`.

## Caveats and honest boundaries

- **Locale/timezone**: the image sets `LANG=zh_CN.UTF-8`,
  `LC_ALL=zh_CN.UTF-8`, `TZ=Asia/Shanghai` — `date` and shell output render
  in Chinese on Beijing time. This convenience layer sits AFTER the pinned
  pip layer (its build cache is untouched); locale governs only text and
  timezone formatting and does not affect numerics or the frozen stack.
  Note this localizes the container environment, not boltz/torch's own
  English log messages, and Docker Desktop's UI has no language option.
- **`--no_kernels` is mandatory.** `cuequivariance_ops_torch` prebuilt kernels
  are incompatible with torch 2.15 / CUDA 13.2 (see
  `docs/BOLTZ2_DEPLOYMENT_20261114.md`); the image pins the pure-PyTorch path.
- **The recorded 2026-11-15 run was unseeded** (boltz default, no `--seed`).
  A Docker rerun therefore reproduces the pipeline and distribution-level
  statistics, not bit-identical per-object confidence values. Use `SEED=…`
  for deterministic new runs.
- **The lock deliberately overrides one of boltz's own pins.** The recorded
  venv runs click 8.5.1 although boltz 2.2.1 metadata pins `click==8.1.7`
  (post-install upgrade in the WSL venv). The image reproduces the working
  8.5.1 combination and therefore installs the whole lock with `--no-deps`.
- **Affinity head**: `boltz2_aff.ckpt` is part of the pinned cache, but boltz
  2.2.1's affinity path only accepts ligand binders — protein-antigen binder
  scoring is rejected at schema level (PAE-v2 result doc, 2026-11-15).
- The batch invocation in `run_batch.sh` is the canonical reconstruction from
  the recorded input/output layout and smoke flags; the verbatim WSL command
  line was not logged at run time. From 2026-11-16 this script is the
  canonical way to invoke Boltz-2 in this repo.

## Receipt regeneration

The `requirements-lock.txt` header documents the one-liner that regenerates
it from `venv_wsl_boltz`. Weight hashes must match `weights.receipt.json`:

```bash
sha256sum data/boltz_cache/boltz2_conf.ckpt data/boltz_cache/boltz2_aff.ckpt data/boltz_cache/mols.tar
```
