#!/usr/bin/env bash
# Run the 3 sparse GCN configs one after another with the extra seeds (one process at a time: ~7 GB RAM each).
# Resumable: a config with a COMPLETE marker is skipped; an interrupted one continues at the first missing seed.
HERE=/mnt/c/Users/khadi/Downloads/rbc-cross-study/sparsegcnlocally/seeds_extra5
ROOT=/mnt/c/Users/khadi/Downloads/rbc-cross-study
PY=/home/khadiubuntu/rbc_env/bin/python
ORDER="${QUEUE_CONFIGS:-GCN-smri_nodes-fmri_adj-sparse GCN-identity_nodes-fmri_adj-sparse GCN-smri_nodes-smri_cosine_adj-sparse}"
cd "$ROOT" || exit 1
for c in $ORDER; do
  if [ -f "$HERE/results/$c/COMPLETE" ]; then echo "$(date '+%F %T') $c already COMPLETE"; continue; fi
  echo "$(date '+%F %T') === start $c"
  "$PY" -W ignore -u "$HERE/run_extra_seeds.py" "$c" || { echo "$(date '+%F %T') FAILED $c"; exit 1; }
done
echo "QUEUE DONE"
