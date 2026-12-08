#!/bin/bash
# ablations (steps 4-5). Run from experiments/src after run_main.sh.
PY=../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
for sp in wf task; do
  $PY s03_run.py --split $sp --models graph_only dirgnn_nope dirgnn_t --seeds 0 1 2
  $PY s03_run.py --split $sp --models mlp gat dirgnn --rank_w 1.0 --tag rank --seeds 0 1 2
done
