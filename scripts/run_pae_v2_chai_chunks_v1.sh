#!/usr/bin/env bash
# PAE-v2 Chai-1 分块批量运行器。
# 用途：chai-lab 的 CPU RAM 逐条累积会触 WSL VM 内存上限导致分配抖动，
# 因此每 25 条换一个新进程彻底释放；循环推进直到 200 条全部完成。
# 在 WSL Ubuntu-24.04-D 内运行：bash scripts/run_pae_v2_chai_chunks_v1.sh
set -u
cd /mnt/d/biological/DisorderFlow || exit 1
source venv_wsl_chai/bin/activate
RES=results/pae_v2_confcal_v1/chai1/chai1_results.jsonl
for i in $(seq 1 16); do
  n=$(wc -l < "$RES")
  if [ "$n" -ge 200 ]; then
    echo "ALL DONE at chunk $i (rows=$n)"
    break
  fi
  echo "chunk $i start (rows=$n) at $(date +%H:%M:%S)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_pae_v2_chai_batch_v1.py --limit 25
  sleep 5
done
echo "LOOP-END rows=$(wc -l < "$RES")"
