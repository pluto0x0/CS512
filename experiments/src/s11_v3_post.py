"""v3 post-processing: item 2 (unseen tasks: encoders, kNN task features, prior+GNN stacking) and
item 4 (calibration under OOD: temperature scaling vs deep ensembles vs MC dropout). CPU only.

Inputs : results/v2/preds (memo, mlp, dg_both on the same folds), results/v3/preds (s10_v3_run.py), cache/emb_*.npy
Outputs: results/v3/item2_rows.csv, results/v3/item4_rows.csv, results/v3/stats.md

Item 2 task-side features (all built from TRAINING tasks only; hyper-parameters chosen on the validation fold):
  diff  : kNN task difficulty. For a new task q, the similarity-weighted pass rate of its k nearest training tasks
          (cosine on the frozen task embedding, weights softmax(sim / 0.05) over the top k). Constant within a task,
          so it can change global AUC / calibration but not per-task ranking.
  cf    : kNN workflow affinity ("collaborative filtering"). For candidate workflow w, the similarity-weighted mean of
          (pass rate of w on neighbour task n) - (pass rate of n), over neighbours n that were run with w, shrunk
          towards w's average residual over all training tasks (pseudo-count lam). Varies within a task.
  k (diff) chosen by validation log-loss, (k, lam) for cf by validation within-task AUC.
Combiners (logistic regression on standardised features, fitted on the VALIDATION fold, which holds unseen tasks
that are disjoint from the test tasks):
  prior+diff = [memo, diff];  knn = [memo, diff, cf];  stack:<gnn> = [memo, diff, cf, gnn logit];
  prior+gnn:<gnn> = [memo, gnn logit]
where memo = the v2 workflow-prior logit (logistic regression on task-id + workflow-id one-hots; on an unseen task
only the workflow part fires).
"""
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common import DOMAINS, PROC, ROOT, basic_metrics, ece, make_split
from rank import ranking

V2, V3 = ROOT / "results" / "v2" / "preds", ROOT / "results" / "v3" / "preds"
OUT = ROOT / "results" / "v3"
ENCS = ["minilm", "bge", "e5", "gte", "qwen3"]
CROSS = [f"{c}-GD2{c}-AF" for c in ("Coding", "Math", "Reason")] + [f"{c}-AF2{c}-GD" for c in ("Coding", "Math", "Reason")]
EMB = {e: np.load(ROOT / "cache" / f"emb_{e}.npy") for e in ENCS if (ROOT / "cache" / f"emb_{e}.npy").exists()}
RHO = 1 / 8


def load_dom(dom):
    if "2" in dom:
        src, tgt = dom.split("2")
        a, b = pickle.load(open(PROC / f"{src}.pkl", "rb")), pickle.load(open(PROC / f"{tgt}.pkl", "rb"))
        da, db = a["samples"].copy(), b["samples"].copy()
        db["wf"] += len(a["workflows"]); db["task"] += len(a["tasks"])
        return pd.concat([da, db], ignore_index=True), a["tasks"] + b["tasks"]
    o = pickle.load(open(PROC / f"{dom}.pkl", "rb"))
    return o["samples"], o["tasks"]


def metrics(df, ii, lg):
    y, p = df.label.values[ii], expit(lg)
    r = basic_metrics(y, p, df.wf.values[ii])
    r["brier"] = float(np.mean((p - y) ** 2))
    r.update(ranking(df.task.values[ii], df.wf.values[ii], y, p))
    return r


def zfit(Xv, yv):
    mu, sd = Xv.mean(0), Xv.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((Xv - mu) / sd, yv)
    return lambda X: clf.decision_function((X - mu) / sd)


# ------------------------------------------------------------------------------------------- item 2
def knn_feats(df, tasks_txt, split, E, ks=(5, 10, 25, 50, 100), lams=(1, 5, 20), tau=0.05):
    tr = split == "train"
    T, W = df.task.max() + 1, df.wf.max() + 1
    g = df[tr].groupby(["task", "wf"]).label.mean()
    Y = np.full((T, W), np.nan); Y[g.index.get_level_values(0), g.index.get_level_values(1)] = g.values
    rt = df[tr].groupby("task").label.mean()
    r = np.full(T, np.nan); r[rt.index] = rt.values
    R = Y - r[:, None]                                   # residual of wf on each training task
    has = ~np.isnan(R); Rz = np.nan_to_num(R)
    prior_res = Rz.sum(0) / np.maximum(has.sum(0), 1)    # average residual of each wf over training tasks
    trt = np.array(sorted(rt.index))
    Et = E[np.asarray(tasks_txt)]                       # task embeddings (normalised)
    S = Et @ Et[trt].T                                   # [T, n_train_tasks]
    S[trt, np.arange(len(trt))] = -np.inf                # (training tasks: exclude self; not used below)
    order = np.argsort(-S, 1)
    rows = {}
    for k in ks:
        nb = order[:, :k]; s = np.take_along_axis(S, nb, 1)
        a = np.exp((s - s.max(1, keepdims=True)) / tau); a /= a.sum(1, keepdims=True)
        tn = trt[nb]                                      # [T, k] neighbour task ids
        diff = (a * r[tn]).sum(1)
        num = np.einsum("tk,tkw->tw", a, Rz[tn]); den = np.einsum("tk,tkw->tw", a, has[tn].astype(float))
        rows[k] = (diff, num, den)
    return rows, prior_res


def item2_fold(dom, seed, df, tasks_txt):
    split = make_split(df, "taskcv", seed)
    iv, it = np.where(split == "val")[0], np.where(split == "test")[0]
    yv = df.label.values[iv]
    tv, wv, tt, wt = df.task.values[iv], df.wf.values[iv], df.task.values[it], df.wf.values[it]
    memo = np.load(V2 / f"{dom}__taskcv__memo__s{seed}.npz")
    assert (memo["test_idx"] == it).all() and (memo["val_idx"] == iv).all()
    L = {"memo": (memo["val_logit"], memo["test_logit"])}
    for e in ENCS:
        for m in ["task_mlp", "mlp", "dg_both"]:
            f = V3 / f"{dom}__taskcv__{m}#{e}__s{seed}.npz"
            if f.exists():
                z = np.load(f); L[f"{m}#{e}"] = (z["val_logit"], z["test_logit"])
    out = []
    feats = {}
    for e in EMB:
        rows, prior_res = knn_feats(df, tasks_txt, split, EMB[e])
        # difficulty: choose k by val log-loss
        best = min(rows, key=lambda k: log_loss(yv, np.clip(rows[k][0][tv], 1e-4, 1 - 1e-4), labels=[0, 1]))
        d = rows[best][0]; dv, dt_ = logit(np.clip(d[tv], 1e-3, 1 - 1e-3)), logit(np.clip(d[tt], 1e-3, 1 - 1e-3))
        # cf: choose (k, lam) by val within-task AUC
        bestc, bs = None, -1
        for k, (_, num, den) in rows.items():
            for lam in (1, 5, 20):
                cf = (num + lam * prior_res[None]) / (den + lam)
                sc = ranking(tv, wv, yv, cf[tv, wv])["task_auc"]
                if sc > bs:
                    bs, bestc = sc, (k, lam)
        k, lam = bestc; num, den = rows[k][1], rows[k][2]
        cf = (num + lam * prior_res[None]) / (den + lam)
        feats[e] = {"diff": (dv, dt_), "cf": (cf[tv, wv], cf[tt, wt]), "k_diff": best, "k_cf": k, "lam": lam}
    combos = {}
    for e in feats:
        F_ = feats[e]
        combos[f"prior+diff#{e}"] = [L["memo"], F_["diff"]]
        combos[f"knn#{e}"] = [L["memo"], F_["diff"], F_["cf"]]
        for g in [f"dg_both#{e}", f"mlp#{e}"]:
            if g in L:
                combos[f"stack:{g}"] = [L["memo"], F_["diff"], F_["cf"], L[g]]
                combos[f"prior+gnn:{g}"] = [L["memo"], L[g]]
        if "dg_both#minilm" in L and e != "minilm":
            combos[f"stack:dg_both#minilm+knn#{e}"] = [L["memo"], F_["diff"], F_["cf"], L["dg_both#minilm"]]
        out.append({"domain": dom, "seed": seed, "model": f"cf_only#{e}",
                    **metrics(df, it, F_["cf"][1] + 0.0), "k_diff": F_["k_diff"], "k_cf": F_["k_cf"], "lam": F_["lam"]})
    for name, parts in combos.items():
        Xv = np.column_stack([p[0] for p in parts]); Xt = np.column_stack([p[1] for p in parts])
        f = zfit(Xv, yv)
        L[name] = (f(Xv), f(Xt))
    for name, (lv, lt) in L.items():
        out.append({"domain": dom, "seed": seed, "model": name, **metrics(df, it, lt)})
    return out, L, iv, it


# ------------------------------------------------------------------------------------------- item 4
def fit_T(lv, yv):
    r = minimize_scalar(lambda lt: log_loss(yv, np.clip(expit(lv / np.exp(lt)), 1e-7, 1 - 1e-7), labels=[0, 1]),
                        bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(r.x))


def lmean(ls):
    p = np.clip(np.mean([expit(l) for l in ls], 0), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def item4_fold(dom, split_name, seed, df, extra=None, model="dg_both"):
    fs = [V3 / f"{dom}__{split_name}__{model}__s{seed}__m{m}.npz" for m in range(5)]
    if not all(f.exists() for f in fs):
        return []
    Z = [np.load(f) for f in fs]
    iv, it = Z[0]["val_idx"], Z[0]["test_idx"]
    yv, yt = df.label.values[iv], df.label.values[it]
    meth = {"single": (Z[0]["val_logit"], Z[0]["test_logit"]),
            "mc_dropout": (Z[0]["val_mc"], Z[0]["test_mc"]),
            "ens3": (lmean([z["val_logit"] for z in Z[:3]]), lmean([z["test_logit"] for z in Z[:3]])),
            "ens5": (lmean([z["val_logit"] for z in Z]), lmean([z["test_logit"] for z in Z]))}
    if extra:
        meth.update(extra)
    rows = []
    for k, (lv, lt) in list(meth.items()):
        T = fit_T(lv, yv)
        for tag, l in [(k, lt), (k + "+TS", lt / T)]:
            p = expit(l)
            ent = -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))
            err = ((p >= 0.5) != yt).astype(int)
            rows.append({"domain": dom, "split": split_name, "seed": seed, "method": tag, "T": T if tag.endswith("TS") else 1.0,
                         "ece": ece(yt, p), "brier": float(np.mean((p - yt) ** 2)),
                         "nll": float(log_loss(yt, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
                         "auc": float(roc_auc_score(yt, p)), "acc": float(((p >= 0.5) == yt).mean()),
                         "err_auroc": float(roc_auc_score(err, ent)) if 0 < err.sum() < len(err) else np.nan})
    return rows


# ------------------------------------------------------------------------------------------- stats
def ct(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; J = len(x)
    if J < 2:
        return x.mean() if J else np.nan, np.nan, np.nan
    se = np.sqrt(np.var(x, ddof=1) * (1 / J + RHO))
    t = x.mean() / se if se > 0 else np.inf * np.sign(x.mean())
    return x.mean(), stats.t.ppf(0.975, J - 1) * se, 2 * stats.t.sf(abs(t), J - 1)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (n - r) * p[i])); adj[i] = run
    return adj


fp = lambda p: "<0.001" if p < 1e-3 else f"{p:.3f}"


def summary(m, key, models, cols):
    rows = []
    for mod in models:
        d = m[m[key] == mod]
        if d.empty:
            continue
        r = {key: mod}
        for c in cols:
            a = d.groupby("seed")[c].mean()  # 6-domain avg per fold
            mu, hw, _ = ct(a.values)
            r[c] = f"{mu:.3f} ± {hw:.3f}" if not np.isnan(hw) else f"{mu:.3f}"
        rows.append(r)
    return pd.DataFrame(rows).to_markdown(index=False) + "\n"


def paired(m, key, pairs, col, lower_better=False):
    d = m.pivot_table(index=["domain", "seed"], columns=key, values=col)
    rows = []
    for a, b in pairs:
        if a not in d or b not in d:
            continue
        diff = (d[a] - d[b]).dropna()
        mu, hw, p = ct(diff.groupby(level="seed").mean().values)
        try:
            pw = stats.wilcoxon(diff.values).pvalue
        except ValueError:
            pw = np.nan
        better = (diff < 0) if lower_better else (diff > 0)
        per = {dom: diff.xs(dom, level="domain").mean() for dom in diff.index.get_level_values(0).unique()}
        rows.append({"comparison": f"{a} − {b}", "Δ": f"{mu:+.3f}", "95% CI": f"[{mu - hw:+.3f}, {mu + hw:+.3f}]",
                     "p (corr. t)": p, "p Wilcoxon": pw, "better": f"{int(better.sum())}/{len(diff)}",
                     **{k: f"{v:+.3f}" for k, v in per.items()}})
    t = pd.DataFrame(rows)
    if t.empty:
        return ""
    t.insert(4, "p Holm", holm(t["p (corr. t)"].values))
    for c in ["p (corr. t)", "p Holm", "p Wilcoxon"]:
        t[c] = t[c].map(fp)
    return t.to_markdown(index=False) + "\n"


def _job(arg):
    dom, seed, what = arg
    df, tasks_txt = load_dom(dom)
    r2, r4, L = [], [], None
    if "item2" in what:
        r2, L, _, _ = item2_fold(dom, seed, df, tasks_txt)
    if "item4" in what:
        for sp in ["wfcv", "taskcv"]:
            extra = None
            if sp == "taskcv" and L is not None:
                extra = {k: L[k] for k in ["memo", "knn#bge", "stack:dg_both#minilm"] if k in L}
            r4 += item4_fold(dom, sp, seed, df, extra)
    return r2, r4


if __name__ == "__main__":
    from multiprocessing import Pool
    what = sys.argv[1:] or ["item2", "item4", "stats"]
    if "item2" in what or "item4" in what:
        r2, r4 = [], []
        jobs = [(d, s, what) for d in DOMAINS for s in range(10)]
        with Pool(30) as pool:
            for a_, b_ in pool.imap_unordered(_job, jobs):
                r2 += a_; r4 += b_
        if "item4" in what:
            for dom in CROSS:
                df, _ = load_dom(dom)
                r4 += item4_fold(dom, "cross", 0, df)
            pd.DataFrame(r4).to_csv(OUT / "item4_rows.csv", index=False)
        if "item2" in what:
            pd.DataFrame(r2).to_csv(OUT / "item2_rows.csv", index=False)
    if "stats" in what:
        md = ["# v3 statistics (items 2 & 4)\n\nMean ± 95% CI half-width over the 10 folds of the 6-domain average "
              "(corrected resampled t). Paired tests: Δ = 6-domain average difference, corrected-t p, Holm within each "
              "table, Wilcoxon over the 60 (domain, fold) pairs, `better` = #pairs where the first model is better. "
              "Per-domain columns: mean Δ over folds.\n"]
        m2 = pd.read_csv(OUT / "item2_rows.csv")
        # also the s10 runs on wfcv (encoders on unseen workflows)
        enc = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("metrics__enc__*.csv"))], ignore_index=True)
        C2 = ["auc", "acc", "ece", "hit1", "ndcg5", "task_auc"]
        md.append("\n## Item 2 — unseen tasks (`taskcv`)\n\n### Frozen text encoders (same folds as v2)\n\n")
        mods = [f"{m}#{e}" for m in ["task_mlp", "mlp", "dg_both"] for e in ENCS]
        md.append(summary(m2, "model", ["memo"] + mods, C2 + ["hit1_random", "hit1_oracle"]))
        md.append("\n### kNN task features and prior + GNN combinations (fitted on the validation fold)\n\n")
        mods = ["memo"] + [f"{p}#{e}" for p in ["cf_only", "prior+diff", "knn"] for e in ENCS] + \
               [f"{p}:{g}#{e}" for p in ["prior+gnn", "stack"] for g in ["mlp", "dg_both"] for e in ENCS] + \
               [f"stack:dg_both#minilm+knn#{e}" for e in ENCS[1:]]
        md.append(summary(m2, "model", mods, C2))
        best = {}
        for col in ["auc", "hit1", "task_auc", "ndcg5"]:
            pairs = [(f"dg_both#{e}", "dg_both#minilm") for e in ENCS[1:]] + [(f"mlp#{e}", "mlp#minilm") for e in ENCS[1:]] + \
                    [(f"task_mlp#{e}", "task_mlp#minilm") for e in ENCS[1:]] + \
                    [(f"{p}#{e}", "memo") for p in ["prior+diff", "knn"] for e in ENCS] + \
                    [(f"{p}:dg_both#{e}", "memo") for p in ["prior+gnn", "stack"] for e in ENCS] + \
                    [(f"stack:dg_both#{e}", f"dg_both#{e}") for e in ENCS] + \
                    [(f"stack:dg_both#{e}", f"knn#{e}") for e in ENCS]
            md.append(f"\n### Paired tests — {col} (unseen tasks)\n\n" + paired(m2, "model", pairs, col))
        md.append("\n### Selected kNN hyper-parameters (mode over folds)\n\n" +
                  m2[m2.model.str.startswith("cf_only")].groupby(["model", "domain"])[["k_diff", "k_cf", "lam"]]
                  .agg(lambda x: x.mode().iloc[0]).unstack().to_markdown() + "\n")
        w = enc[enc.split == "wfcv"].rename(columns={})
        md.append("\n## Item 2 side result — encoders on unseen workflows (`wfcv`)\n\n")
        md.append(summary(w, "model", [f"{m}#{e}" for m in ["task_mlp", "mlp", "dg_both"] for e in ENCS], C2))
        for col in ["auc", "hit1"]:
            pairs = [(f"dg_both#{e}", "dg_both#minilm") for e in ENCS[1:]] + [(f"mlp#{e}", "mlp#minilm") for e in ENCS[1:]] + \
                    [(f"dg_both#{e}", f"mlp#{e}") for e in ENCS]
            md.append(f"\n### Paired tests — {col} (unseen workflows)\n\n" + paired(w, "model", pairs, col))

        m4 = pd.read_csv(OUT / "item4_rows.csv")
        C4 = ["ece", "brier", "nll", "auc", "acc", "err_auroc", "T"]
        M4 = ["single", "single+TS", "mc_dropout", "mc_dropout+TS", "ens3", "ens3+TS", "ens5", "ens5+TS"]
        md.append("\n## Item 4 — calibration under distribution shift (directed GNN `dg_both`, MiniLM)\n\n"
                  "`single` = one model (member 0, identical to the v2 run). `+TS` = temperature fitted on the validation "
                  "fold (NLL). `mc_dropout` = member 0 with dropout on at test time, mean probability over 30 passes. "
                  "`ensK` = mean probability of K independently initialised members (same split). `err_auroc` = AUROC of "
                  "the predictive entropy for detecting misclassified test rows. `T` = fitted temperature (1 = none).\n")
        for sp, name in [("wfcv", "unseen workflows"), ("taskcv", "unseen tasks"), ("cross", "cross-system (GD↔AF)")]:
            d = m4[m4.split == sp]
            extra = ["memo", "memo+TS", "knn#bge", "knn#bge+TS", "stack:dg_both#minilm", "stack:dg_both#minilm+TS"] \
                if sp == "taskcv" else []
            md.append(f"\n### {name} (`{sp}`)\n\n")
            if sp == "cross":
                t = d.groupby("method")[C4].mean().reindex(M4).round(3)
                md.append("Mean over the 6 source→target pairs (single split each).\n\n" + t.to_markdown() + "\n")
                t = d.pivot_table(index="method", columns="domain", values="ece").reindex(M4).round(3)
                md.append("\nECE per pair\n\n" + t.to_markdown() + "\n")
                continue
            md.append(summary(d, "method", M4 + extra, C4))
            for col in ["ece", "brier", "nll"]:
                pairs = [(x, "single") for x in M4[1:]] + [("ens5+TS", "single+TS"), ("mc_dropout+TS", "single+TS"),
                                                           ("ens5", "single+TS")]
                md.append(f"\n#### Paired tests — {col} (lower is better)\n\n" + paired(d, "method", pairs, col, True))
            t = d[d.method.isin(["single", "single+TS", "mc_dropout", "ens5", "ens5+TS"])].pivot_table(
                index="method", columns="domain", values="ece").round(3)
            md.append("\nECE per domain (mean over folds)\n\n" + t.to_markdown() + "\n")
        (OUT / "stats.md").write_text("".join(md), encoding="utf-8")
        print("".join(md))
