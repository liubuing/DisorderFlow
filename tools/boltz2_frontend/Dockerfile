# Reproducible Boltz-2 prediction frontend (PAE-v2 / ECLS pipelines).
#
# Pins the exact software environment of the recorded WSL deployment
# (docs/BOLTZ2_DEPLOYMENT_20261114.md): Python 3.12, boltz 2.2.1,
# torch 2.15.0 (PyPI build, CUDA 13.2 userland via pip nvidia-* wheels),
# cuequivariance 0.13.0 WITHOUT the prebuilt ops (they are incompatible with
# torch 2.15 — hence the mandatory --no_kernels prediction flag).
# requirements-lock.txt is a package-exact freeze of venv_wsl_boltz, the
# environment that produced results/pae_v2_confcal_v1/boltz2 (2026-11-15).
#
# Build (context = this directory, NOT the repo root, so the multi-GB data/
# tree never enters the build context):
#   docker build -t boltz2-frontend tools/boltz2_frontend
# Behind constrained networks a PyPI mirror can be selected:
#   docker build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
#     -t boltz2-frontend tools/boltz2_frontend
#
# Weights (6.2 GB) are NOT baked in. Mount the cache directory at /cache at
# runtime (or let boltz auto-download on first predict; HF_ENDPOINT can point
# at a mirror). See README.md for smoke/batch entry points.

FROM python:3.12-slim

ARG PIP_INDEX_URL=https://pypi.org/simple

COPY requirements-lock.txt /opt/boltz2_frontend/requirements-lock.txt
# --no-deps is deliberate: the lock is the closed package set of the recorded
# venv, which diverges from boltz's own pins where the venv had newer versions
# (e.g. click 8.5.1 vs boltz 2.2.1's ==8.1.7 pin). The set is co-installable
# and workload-proven as a whole; the resolver would reject it instead of
# reproducing it.
RUN pip install --no-cache-dir --no-deps --index-url "$PIP_INDEX_URL" \
      -r /opt/boltz2_frontend/requirements-lock.txt

COPY weights.receipt.json verify_weights.py entrypoint.sh /opt/boltz2_frontend/
# Chinese locale + Beijing time (convenience layer, appended AFTER the pinned
# pip layer so its cache is untouched; locale only governs text/timezone
# formatting — numerics and the pinned stack are unaffected).
RUN apt-get update \
    && apt-get install -y --no-install-recommends locales tzdata \
    && sed -i 's/^# *\(zh_CN.UTF-8 UTF-8\)/\1/' /etc/locale.gen \
    && locale-gen \
    && rm -rf /var/lib/apt/lists/* \
    && chmod +x /opt/boltz2_frontend/entrypoint.sh \
    && python -c "import torch, boltz; print('torch', torch.__version__, '/ cuda', torch.version.cuda); print('boltz', boltz.__version__)" \
    && boltz --help >/dev/null

# CUDA userland ships inside the torch/nvidia-* wheels; the container only
# needs the host NVIDIA kernel driver, exposed via --gpus all
# (nvidia-container-toolkit / Docker Desktop WSL2 backend).
ENV BOLTZ_CACHE=/cache \
    HF_HOME=/cache/.cache/huggingface \
    PYTHONDONTWRITEBYTECODE=1 \
    LANG=zh_CN.UTF-8 \
    LC_ALL=zh_CN.UTF-8 \
    TZ=Asia/Shanghai

WORKDIR /workspace
ENTRYPOINT ["/opt/boltz2_frontend/entrypoint.sh"]
CMD ["--help"]
