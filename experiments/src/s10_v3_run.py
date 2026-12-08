"""v3 runner (writes to results/v3 only; v1/v2 results are untouched). Same folds as v2 (make_split wfcv/taskcv).

  item 2, stronger frozen text encoders:
    python s10_v3_run.py --item enc --split taskcv --encoder bge --models task_mlp mlp dg_both
    -> preds/<dom>__<split>__<model>#<enc>__s<fold>.npz, metrics__enc__<dom>__<split>__<enc>.csv
  item 4, uncertainty under OOD (deep ensemble members + MC dropout on member 0):
    python s10_v3_run.py --item cal --split taskcv --models dg_both --members 5 --mc 30
    python s10_v3_run.py --item cal --split cross  --models dg_both --members 5 --mc 30   (6 src:tgt pairs, official split)
    -> preds/<dom>__<split>__<model>__s<fold>__m<member>.npz   (member m uses init_seed = fold + 1000*m; m=0 == v2 run)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from common import DEV, DOMAINS, ROOT, Domain, basic_metrics, load_emb, make_split, sigmoid, train_eval
from rank import ranking

ap = argparse.ArgumentParser()
ap.add_argument("--item", required=True, choices=["enc", "cal"])
ap.add_argument("--split", required=True, choices=["wfcv", "taskcv", "cross"])
ap.add_argument("--domains", nargs="*", default=None)
ap.add_argument("--models", nargs="*", default=["dg_both"])
ap.add_argument("--seeds", nargs="*", type=int, default=None)
ap.add_argument("--encoder", default="minilm")
ap.add_argument("--members", type=int, default=5)
ap.add_argument("--mc", type=int, default=30)
args = ap.parse_args()
CROSS = [f"{c}-GD:{c}-AF" for c in ("Coding", "Math", "Reason")] + [f"{c}-AF:{c}-GD" for c in ("Coding", "Math", "Reason")]
if args.domains is None:
    args.domains = CROSS if args.split == "cross" else DOMAINS
if args.seeds is None:
    args.seeds = [0] if args.split == "cross" else list(range(10))

OUT = ROOT / "results" / "v3"; PRED = OUT / "preds"; PRED.mkdir(parents=True, exist_ok=True)
emb = load_emb(args.encoder)

for dom in args.domains:
    if args.split == "cross":
        src, tgt = dom.split(":")
        data = Domain([src, tgt], emb).to(DEV)
        df = data.samples
        split = np.where(df.domain == tgt, "test", df.split.values)
        split = np.where((df.domain == src) & (split == "test"), "drop", split)
    else:
        data = Domain([dom], emb).to(DEV)
        df = data.samples
    dname = dom.replace(":", "2")
    for seed in args.seeds:
        if args.split != "cross":
            split = make_split(df, args.split, seed)
        idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
        for m in args.models:
            members = [0] if args.item == "enc" else range(args.members)
            for mem in members:
                if args.item == "enc":
                    mname = f"{m}#{args.encoder}"
                    f = PRED / f"{dname}__{args.split}__{mname}__s{seed}.npz"
                else:
                    mname = m
                    f = PRED / f"{dname}__{args.split}__{m}__s{seed}__m{mem}.npz"
                if f.exists():
                    continue
                t0 = time.time()
                mc = args.mc if (args.item == "cal" and mem == 0) else 0
                out, idx, ep = train_eval(data, split, m, seed, init_seed=seed + 1000 * mem, mc_passes=mc)
                dt = time.time() - t0
                np.savez_compressed(f, val_logit=out["val"], test_logit=out["test"], val_idx=idx["val"],
                                    test_idx=idx["test"], **{k: v for k, v in out.items() if k.endswith("_mc")})
                te = idx["test"]
                y, p = df.label.values[te], sigmoid(out["test"])
                row = {"item": args.item, "domain": dname, "split": args.split, "model": mname, "seed": seed,
                       "member": mem, "epochs": ep, "train_s": round(dt, 1), "n_train": len(idx["train"]),
                       "n_test": len(te), **basic_metrics(y, p, df.wf.values[te]),
                       **ranking(df.task.values[te], df.wf.values[te], y, p)}
                print(json.dumps(row), flush=True)
                mf = OUT / f"metrics__{args.item}__{dname}__{args.split}__{args.encoder}__{'-'.join(args.models)}.csv"
                pd.DataFrame([row]).to_csv(mf, mode="a", header=not mf.exists(), index=False)
