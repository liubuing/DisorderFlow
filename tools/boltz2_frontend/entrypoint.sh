#!/bin/sh
# Boltz-2 frontend entrypoint: optional weight-receipt verification, then boltz.
# VERIFY_WEIGHTS=0 skips the ~6.2 GB sha256 check (quick commands, --help).
set -e
if [ "${VERIFY_WEIGHTS:-1}" = "1" ]; then
    python /opt/boltz2_frontend/verify_weights.py
fi
exec boltz "$@"
