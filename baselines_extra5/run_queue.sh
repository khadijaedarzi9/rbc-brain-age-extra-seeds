#!/usr/bin/env bash
# MLP (GPU) first, then RF (CPU), one after the other. Resumable: finished seeds are skipped.
HERE=/mnt/c/Users/khadi/Downloads/rbc-cross-study/baselines_extra5
PY=/home/khadiubuntu/rbc_env/bin/python
cd "$HERE/.." || exit 1
for m in MLP RF; do
  echo "$(date '+%F %T') === start $m"
  "$PY" -W ignore -u "$HERE/run_extra_seeds_baselines.py" $m || { echo "$(date '+%F %T') FAILED $m"; exit 1; }
done
echo "$(date '+%F %T') QUEUE DONE"
