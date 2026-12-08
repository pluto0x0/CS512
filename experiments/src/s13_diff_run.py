"""v4 item B: feed the kNN task-difficulty estimate into the model as an INPUT (early fusion) instead of combining it
with the model afterwards (late fusion, v3 s11). Unseen tasks (taskcv), same 10 folds as v2/v3.

For every task, diff = similarity-weighted pass rate of its k nearest TRAINING tasks (frozen MiniLM task embedding;
training tasks exclude themselves, so the training rows see a leave-one-out estimate, like a new task would).
k is chosen per fold by the validation log-loss of diff alone (as in s11). The model input is
z = standardised logit(diff), appended to the head input of mlp / dg_both  (model names mlp+x, dg_both+x).

    python s13_diff_run.py --domains Coding-GD --models dg_both+x mlp+x
    -> results/v4/preds/<dom>__taskcv__<model>__s<fold>.npz (+ diff feature, chosen k), results/v4/metrics__diff.csv
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.special import logit
from sklearn.metrics import log_loss

from common import DEV, DOMAINS, ROOT, Domain, basic_metrics, load_emb, make_split, sigmoid, train_eval
from rank import ranking
from s11_v3_post import knn_feats, load_dom

ap = argparse.ArgumentParser()
ap.add_argument("--domains", nargs="*", default=DOMAINS)
ap.add_argument("--models", nargs="*", default=["dg_both+x", "mlp+x"])
ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
args = ap.parse_args()
OUT = ROOT / "results" / "v4"; PRED = OUT / "preds"; PRED.mkdir(parents=True, exist_ok=True)
emb = load_emb("minilm")
E = emb.numpy(); E = E / np.linalg.norm(E, axis=1, keepdims=True)


def diff_feature(df, tasks_txt, split):
    rows, _ = knn_feats(df, tasks_txt, split, E)
    iv = np.where(split == "val")[0]; yv, tv = df.label.values[iv], df.task.values[iv]
    k = min(rows, key=lambda k: log_loss(yv, np.clip(rows[k][0][tv], 1e-4, 1 - 1e-4), labels=[0, 1]))
    z = logit(np.clip(rows[k][0], 1e-3, 1 - 1e-3))
    tr = split == "train"
    mu, sd = z[df.task.values[tr]].mean(), z[df.task.values[tr]].std() + 1e-9
    return (z - mu) / sd, k, rows[k][0]


for dom in args.domains:
    data = Domain([dom], emb).to(DEV)
    df = data.samples
    _, tasks_txt = load_dom(dom)
    for seed in args.seeds:
        split = make_split(df, "taskcv", seed)
        z, k, dprob = diff_feature(df, tasks_txt, split)
        data.task_extra = torch.tensor(z, dtype=torch.float, device=DEV).view(-1, 1)
        for m in args.models:
            f = PRED / f"{dom}__taskcv__{m}__s{seed}.npz"
            if f.exists():
                continue
            t0 = time.time()
            out, idx, ep = train_eval(data, split, m, seed)
            np.savez_compressed(f, val_logit=out["val"], test_logit=out["test"], val_idx=idx["val"],
                                test_idx=idx["test"], diff=dprob, k=k)
            te = idx["test"]; y, p = df.label.values[te], sigmoid(out["test"])
            row = {"domain": dom, "split": "taskcv", "model": m, "seed": seed, "k": k, "epochs": ep,
                   "train_s": round(time.time() - t0, 1), **basic_metrics(y, p, df.wf.values[te]),
                   **ranking(df.task.values[te], df.wf.values[te], y, p)}
            print(json.dumps(row), flush=True)
            mf = OUT / "metrics__diff.csv"
            pd.DataFrame([row]).to_csv(mf, mode="a", header=not mf.exists(), index=False)
