"""Items 1 & 3 runner (writes to results/v2, never touches the original results).

  item 1 (pointwise, 10-fold grouped CV over workflows):
    python s07_run.py --split wfcv --models memo task_mlp mlp gcn gat dg_both dg_fwd dg_rev dg_undir dg_flip dg_noedge
  item 3 (train for ranking):
    python s07_run.py --split wfcv --models mlp dg_both --loss list
Model name in the outputs = <model> for pointwise BCE (s03 protocol: random batches, early stop on val acc),
or <model>@<loss> for the list-sampled / NDCG-selected training in rank.py.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression

from common import DEV, DOMAINS, ROOT, Domain, basic_metrics, load_emb, make_split, sigmoid, train_eval
from rank import ranking, train_eval_rank

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["wfcv", "taskcv"])
ap.add_argument("--domains", nargs="*", default=DOMAINS)
ap.add_argument("--models", nargs="*", required=True)
ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
ap.add_argument("--loss", default="", help="'' = pointwise s03 protocol; bce|pair|lambda|list|bce_list = rank.py")
args = ap.parse_args()

OUT = ROOT / "results" / "v2"; PRED = OUT / "preds"; PRED.mkdir(parents=True, exist_ok=True)
emb = load_emb("minilm")


def memo_predict(df, idx):
    def X(ii):
        n = len(ii)
        a = csr_matrix((np.ones(n), (np.arange(n), df.task.values[ii])), shape=(n, df.task.max() + 1))
        b = csr_matrix((np.ones(n), (np.arange(n), df.wf.values[ii])), shape=(n, df.wf.max() + 1))
        return hstack([a, b]).tocsr()
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X(idx["train"]), df.label.values[idx["train"]])
    return {s: clf.decision_function(X(idx[s])) for s in ("val", "test")}


for dom in args.domains:
    data = Domain([dom], emb).to(DEV)
    df = data.samples
    for seed in args.seeds:
        split = make_split(df, args.split, seed)
        idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
        for m in args.models:
            mname = m + (f"@{args.loss}" if args.loss else "")
            name = f"{dom}__{args.split}__{mname}__s{seed}"
            f = PRED / f"{name}.npz"
            if f.exists():
                continue
            t0 = time.time()
            if m == "memo":
                out, ep = memo_predict(df, idx), 0
            elif args.loss:
                out, idx, ep = train_eval_rank(data, split, m, seed, loss=args.loss)
            else:
                out, idx, ep = train_eval(data, split, m, seed)
            dt = time.time() - t0
            np.savez_compressed(f, val_logit=out["val"], test_logit=out["test"], val_idx=idx["val"],
                                test_idx=idx["test"])
            te = idx["test"]
            y, p = df.label.values[te], sigmoid(out["test"])
            row = {"domain": dom, "split": args.split, "model": mname, "seed": seed, "epochs": ep,
                   "train_s": round(dt, 1), "n_train": len(idx["train"]), "n_test": len(te),
                   "n_test_wf": len(np.unique(df.wf.values[te])),
                   "n_test_task": len(np.unique(df.task.values[te])),
                   **basic_metrics(y, p, df.wf.values[te]), **ranking(df.task.values[te], df.wf.values[te], y, p)}
            print(json.dumps(row), flush=True)
            mf = OUT / f"metrics__{dom}__{args.split}__{args.loss or 'pt'}.csv"  # one file per process
            pd.DataFrame([row]).to_csv(mf, mode="a", header=not mf.exists(), index=False)
