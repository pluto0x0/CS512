"""Steps 3-5: train/evaluate predictors on a given split; save predictions + metrics.

examples:
  python s03_run.py --split random --models memo task_mlp mlp gcn gat dirgnn --seeds 0 1 2
  python s03_run.py --split wf     --domains Coding-AF
  python s03_run.py --split cross  --domains Coding-GD:Coding-AF   (train src, test tgt)
  python s03_run.py --split task --models dirgnn --rank_w 1.0 --tag rank
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.linear_model import LogisticRegression

from common import DOMAINS, DEV, ROOT, Domain, basic_metrics, load_emb, make_split, sigmoid, train_eval

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["random", "wf", "task", "cross"])
ap.add_argument("--domains", nargs="*", default=None)
ap.add_argument("--models", nargs="*", default=["memo", "task_mlp", "mlp", "gcn", "gat", "dirgnn"])
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
ap.add_argument("--rank_w", type=float, default=0.0)
ap.add_argument("--encoder", default="minilm")
ap.add_argument("--tag", default="")
args = ap.parse_args()

if args.domains is None:
    args.domains = DOMAINS if args.split != "cross" else \
        [f"{c}-GD:{c}-AF" for c in ("Coding", "Math", "Reason")] + [f"{c}-AF:{c}-GD" for c in ("Coding", "Math", "Reason")]
emb = load_emb(args.encoder)
PRED = ROOT / "results" / "preds"; PRED.mkdir(parents=True, exist_ok=True)
MET = ROOT / "results" / "metrics.csv"


def memo_predict(df, split, idx):
    """Memorisation baseline: logistic regression on one-hot(task) + one-hot(workflow) ids."""
    def X(ii):
        n = len(ii)
        a = csr_matrix((np.ones(n), (np.arange(n), df.task.values[ii])), shape=(n, df.task.max() + 1))
        b = csr_matrix((np.ones(n), (np.arange(n), df.wf.values[ii])), shape=(n, df.wf.max() + 1))
        return hstack([a, b]).tocsr()
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X(idx["train"]), df.label.values[idx["train"]])
    return {s: clf.decision_function(X(idx[s])) for s in ("val", "test")}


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
    for seed in args.seeds:
        if args.split != "cross":
            split = make_split(df, args.split, seed)
        idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
        for m in args.models:
            name = f"{dom.replace(':', '2')}__{args.split}__{m}{('_' + args.tag) if args.tag else ''}__s{seed}"
            if (PRED / f"{name}.npz").exists():
                continue  # already done (resumable)
            t0 = time.time()
            if m == "memo":
                out, ep = memo_predict(df, split, idx), 0
            else:
                out, idx, ep = train_eval(data, split, m, seed, rank_w=args.rank_w)
            dt = time.time() - t0
            name = f"{dom.replace(':', '2')}__{args.split}__{m}{('_' + args.tag) if args.tag else ''}__s{seed}"
            np.savez_compressed(PRED / f"{name}.npz", val_logit=out["val"], test_logit=out["test"],
                                val_idx=idx["val"], test_idx=idx["test"])
            te = idx["test"]
            row = {"domain": dom, "split": args.split, "model": m + (("_" + args.tag) if args.tag else ""),
                   "seed": seed, "epochs": ep, "train_s": round(dt, 1), "n_train": len(idx["train"]),
                   "n_test": len(te),
                   **basic_metrics(df.label.values[te], sigmoid(out["test"]), df.wf.values[te])}
            print(json.dumps(row), flush=True)
            pd.DataFrame([row]).to_csv(MET, mode="a", header=not MET.exists(), index=False)
