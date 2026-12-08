#!/bin/bash
# Items 1 & 3 (results/v2). Run from experiments/src. One background process per (domain, job).
PY=${PY:-python}
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 PYTHONIOENCODING=utf-8
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
mkdir -p ../results/v2/logs
for d in Coding-GD Coding-AF Math-GD Math-AF Reason-GD Reason-AF; do
  ( $PY s07_run.py --split wfcv --domains $d --seeds $SEEDS \
      --models memo task_mlp mlp gcn gat dg_both dg_fwd dg_rev dg_undir dg_flip dg_noedge ) > ../results/v2/logs/item1_$d.log 2>&1 &
  ( for l in bce pair lambda list bce_list; do
      $PY s07_run.py --split wfcv --domains $d --seeds $SEEDS --models mlp dg_both --loss $l; done ) \
      > ../results/v2/logs/item3wf_$d.log 2>&1 &
  ( $PY s07_run.py --split taskcv --domains $d --seeds $SEEDS --models memo mlp dg_both
    for l in bce pair lambda list bce_list; do
      $PY s07_run.py --split taskcv --domains $d --seeds $SEEDS --models mlp dg_both --loss $l; done ) \
      > ../results/v2/logs/item3task_$d.log 2>&1 &
done
wait
echo ALL DONE
