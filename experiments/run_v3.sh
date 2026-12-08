#!/bin/bash
# v3 (items 2 & 4 -> results/v3). Run from experiments/src. Keep <= ~12 GPU processes in total (32 GB RTX 5090).
PY=${PY:-python}
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 PYTHONIOENCODING=utf-8
mkdir -p ../results/v3/logs
if [ "$1" = cal ]; then   # item 4: 5-member deep ensembles + MC dropout (member 0), directed GNN, minilm
  for d in Coding-GD Coding-AF Math-GD Math-AF Reason-GD Reason-AF; do
    ( for s in wfcv taskcv; do $PY s10_v3_run.py --item cal --split $s --domains $d --models dg_both --members 5 --mc 30; done ) \
      > ../results/v3/logs/cal_$d.log 2>&1 &
  done
  $PY s10_v3_run.py --item cal --split cross --models dg_both --members 5 --mc 30 > ../results/v3/logs/cal_cross.log 2>&1 &
  wait
fi
if [ "$1" = enc ]; then   # item 2: frozen encoders x {task_mlp, mlp, dg_both} x {taskcv, wfcv}; $2 parallel jobs
  for e in minilm bge e5 gte qwen3; do for d in Reason-GD Coding-GD Reason-AF Math-GD Coding-AF Math-AF; do echo "$e $d"; done; done |
    xargs -P ${2:-5} -L 1 bash -c 'for s in taskcv wfcv; do '"$PY"' s10_v3_run.py --item enc --split $s --domains $1 --encoder $0 --models task_mlp mlp dg_both; done > ../results/v3/logs/enc_$0_$1.log 2>&1'
fi
echo DONE $1
