"""Steps 5-6: ranking metrics + calibration / conformal from saved predictions (results/preds/*.npz).

Ranking (per test task, among its candidate test workflows; duplicate pairs averaged):
  hit1      = success label of the top-scored workflow          (random baseline = mean label, oracle = any success)
  ndcg5     = NDCG@5 with binary gains (tasks with >=1 success)
  task_auc  = AUC of scores vs labels within task (tasks with both labels)
  task_rho  = Spearman within task (tasks with both labels)
  wf_rho    = Spearman between per-workflow mean predicted and true success over the test set
Calibration: ECE before / after temperature scaling fitted on the val split; split-conformal (alpha=0.1)
  coverage + mean set size, calibrated on val.
"""
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import ROOT, basic_metrics, ece, sigmoid

PROC = ROOT / "data" / "processed"
_cache = {}


def samples(dom):
    if dom not in _cache:
        if "2" in dom:  # cross: src2tgt -> concatenated like common.Domain([src, tgt])
            src, tgt = dom.split("2")
            a, b = pickle.load(open(PROC / f"{src}.pkl", "rb")), pickle.load(open(PROC / f"{tgt}.pkl", "rb"))
            da, db = a["samples"].copy(), b["samples"].copy()
            db["wf"] += len(a["workflows"]); db["task"] += len(a["tasks"])
            _cache[dom] = pd.concat([da, db], ignore_index=True)
        else:
            _cache[dom] = pickle.load(open(PROC / f"{dom}.pkl", "rb"))["samples"]
    return _cache[dom]


def dcg(g):
    return float(np.sum(g / np.log2(np.arange(2, len(g) + 2))))


def ranking(df):
    pair = df.groupby(["task", "wf"]).agg(y=("y", "mean"), p=("p", "mean")).reset_index()
    hit, rnd, orc, nd, auc, rho = [], [], [], [], [], []
    for _, g in pair.groupby("task"):
        if len(g) < 2:
            continue
        g = g.sample(frac=1.0, random_state=0)  # random tie-breaking
        top = g.sort_values("p", ascending=False, kind="stable")
        hit.append(top.y.iloc[0]); rnd.append(g.y.mean()); orc.append(g.y.max())
        if g.y.max() > 0:
            ideal = np.sort(g.y.values)[::-1][:5]
            nd.append(dcg(top.y.values[:5]) / dcg(ideal))
        yb = (g.y >= 0.5).astype(int)
        if 0 < yb.sum() < len(yb):
            auc.append(roc_auc_score(yb, g.p)); rho.append(spearmanr(g.y, g.p).correlation)
    w = df.groupby("wf").agg(y=("y", "mean"), p=("p", "mean"))
    wf_rho = spearmanr(w.y, w.p).correlation if len(w) > 2 else np.nan
    return {"n_rank_tasks": len(hit), "hit1": np.mean(hit) if hit else np.nan, "hit1_random": np.mean(rnd) if rnd else np.nan,
            "hit1_oracle": np.mean(orc) if orc else np.nan, "ndcg5": np.mean(nd) if nd else np.nan,
            "task_auc": np.mean(auc) if auc else np.nan, "task_rho": np.nanmean(rho) if rho else np.nan,
            "wf_rho": wf_rho}


def fit_temperature(z, y):
    def nll(logT):
        p = np.clip(sigmoid(z / np.exp(logT)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def conformal(zv, yv, zt, yt, alpha=0.1):
    pv = sigmoid(zv); s = np.where(yv == 1, 1 - pv, pv)
    n = len(s); q = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    pt = sigmoid(zt)
    in1 = (1 - pt) <= q; in0 = pt <= q
    cov = np.where(yt == 1, in1, in0).mean()
    return float(cov), float((in1.astype(int) + in0).mean())


rows = []
for f in sorted((ROOT / "results" / "preds").glob("*.npz")):
    dom, split, model, seed = re.match(r"(.+)__(\w+)__(.+)__s(\d+)", f.stem).groups()
    o = np.load(f); df = samples(dom)
    yt = df.label.values[o["test_idx"]]; yv = df.label.values[o["val_idx"]]
    zt, zv = o["test_logit"], o["val_logit"]
    d = pd.DataFrame({"task": df.task.values[o["test_idx"]], "wf": df.wf.values[o["test_idx"]], "y": yt, "p": sigmoid(zt)})
    T = fit_temperature(zv, yv)
    cov, size = conformal(zv, yv, zt, yt)
    cov_t, size_t = conformal(zv / T, yv, zt / T, yt)
    rows.append({"domain": dom, "split": split, "model": model, "seed": int(seed),
                 **basic_metrics(yt, sigmoid(zt), d.wf.values), **ranking(d),
                 "ece": ece(yt, sigmoid(zt)), "T": T, "ece_ts": ece(yt, sigmoid(zt / T)),
                 "acc_val": float(((zv > 0) == yv).mean()), "acc_test": float(((zt > 0) == yt).mean()),
                 "conf_cov": cov, "conf_size": size})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "post_metrics.csv", index=False)
print(out.groupby(["split", "model"])[["hit1", "hit1_random", "ndcg5", "task_auc", "wf_rho", "ece", "ece_ts", "conf_cov", "conf_size"]].mean().round(3).to_string())
