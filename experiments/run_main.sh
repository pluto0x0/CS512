#!/bin/bash
# main grid (steps 3-4). Run from experiments/src.

PY=../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
$PY s03_run.py --split random --seeds 0 1 2
$PY s03_run.py --split wf --seeds 0 1 2 3 4
$PY s03_run.py --split task --seeds 0 1 2
$PY s03_run.py --split cross --seeds 0 1 2
