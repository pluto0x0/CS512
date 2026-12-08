"""v4 item B post-processing: early fusion (difficulty as model input, s13) vs late fusion (v3-style combiners fitted
on the validation fold) on unseen tasks, plus a per-domain analysis of why difficulty helps where it helps. CPU only.

Inputs : results/v2/preds (memo, mlp, dg_both taskcv), results/v4/preds (mlp+x, dg_both+x, with the diff feature)
Outputs: results/v4/diff_rows.csv, results/v4/diff_domain.csv, results/v4/diff.md
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

from common import DOMAINS, ROOT, make_split
from s11_v3_post import fit_T, load_dom, metrics, paired, summary, zfit

V2, V4 = ROOT / "results" / "v2" / "preds", ROOT / "results" / "v4" / "preds"
OUT = ROOT / "results" / "v4"


def fold_rows(dom, seed, df):
    split = make_split(df, "taskcv", seed)
    iv, it = np.where(split == "val")[0], np.where(split == "test")[0]
    yv = df.label.values[iv]
    L = {}
    for m in ["memo", "mlp", "dg_both"]:
        z = np.load(V2 / f"{dom}__taskcv__{m}__s{seed}.npz"); assert (z["test_idx"] == it).all()
        L[m] = (z["val_logit"], z["test_logit"])
    for m in ["mlp+x", "dg_both+x"]:
        z = np.load(V4 / f"{dom}__taskcv__{m}__s{seed}.npz"); assert (z["test_idx"] == it).all()
        L[m] = (z["val_logit"], z["test_logit"]); dprob = z["diff"]; k = int(z["k"])
    dl = logit(np.clip(dprob, 1e-3, 1 - 1e-3))
    tv, tt = df.task.values[iv], df.task.values[it]
    L["diff"] = (dl[tv], dl[tt])
    combos = {"prior+diff": ["memo", "diff"],
              "late:mlp+diff": ["mlp", "diff"], "late:dg_both+diff": ["dg_both", "diff"],
              "late:prior+dg_both+diff": ["memo", "dg_both", "diff"],
              "prior+early:dg_both+x": ["memo", "dg_both+x"], "prior+early:mlp+x": ["memo", "mlp+x"]}
    for name, parts in combos.items():
        Xv = np.column_stack([L[p][0] for p in parts]); Xt = np.column_stack([L[p][1] for p in parts])
        f = zfit(Xv, yv); L[name] = (f(Xv), f(Xt))
    rows = []
    for name, (lv, lt) in L.items():
        r = {"domain": dom, "seed": seed, "model": name, **metrics(df, it, lt)}
        T = fit_T(lv, yv); r["ece_ts"] = metrics(df, it, lt / T)["ece"]; r["T"] = T
        rows.append(r)
    # ---- diagnostics: how well does each source predict the pass rate of a NEW task?
    d = pd.DataFrame({"task": tt, "y": df.label.values[it], "diff": dprob[tt],
                      **{m: expit(L[m][1]) for m in ["dg_both", "mlp", "dg_both+x", "memo"]}}).groupby("task").mean()
    diag = {"domain": dom, "seed": seed, "k": k, "n_test_tasks": len(d), "sd_task_rate": d.y.std()}
    for m in ["diff", "dg_both", "mlp", "dg_both+x", "memo"]:
        diag[f"rho_task:{m}"] = stats.spearmanr(d[m], d.y)[0] if d[m].std() > 0 else np.nan
    return rows, diag


def domain_profile(dom, df, tasks_txt):
    y = df.label.values; v = y.var()
    tm = df.groupby("task").label.transform("mean"); wm = df.groupby("wf").label.transform("mean")
    E = np.load(ROOT / "cache" / "emb_minilm.npy"); Et = E[np.asarray(tasks_txt)]
    Et = Et / np.linalg.norm(Et, axis=1, keepdims=True); S = Et @ Et.T; np.fill_diagonal(S, -1)
    tr = df.groupby("task").label.mean()
    # similarity-difficulty coupling: do nearest-neighbour tasks have similar pass rates? (all tasks, top-5)
    nb = np.argsort(-S, 1)[:, :5]
    rate = np.full(len(tasks_txt), np.nan); rate[tr.index] = tr.values
    nb_rate = np.nanmean(rate[nb], 1)
    ok = ~np.isnan(rate)
    return {"domain": dom, "tasks": df.task.nunique(), "workflows": df.wf.nunique(),
            "rows per task": round(len(df) / df.task.nunique()),
            "R² task id": 1 - ((y - tm) ** 2).mean() / v, "R² workflow id": 1 - ((y - wm) ** 2).mean() / v,
            "sd of task pass rate": tr.std(),
            "ρ(task rate, top-5 neighbour rate)": stats.spearmanr(rate[ok], nb_rate[ok])[0],
            "mean top-5 cosine": np.sort(S, 1)[:, -5:].mean()}


if __name__ == "__main__":
    rows, diags, prof = [], [], []
    for dom in DOMAINS:
        df, tasks_txt = load_dom(dom)
        prof.append(domain_profile(dom, df, tasks_txt))
        for s in range(10):
            r, dg = fold_rows(dom, s, df); rows += r; diags.append(dg)
    M = pd.DataFrame(rows); M.to_csv(OUT / "diff_rows.csv", index=False)
    D = pd.DataFrame(diags); P = pd.DataFrame(prof)
    Dm = D.groupby("domain").mean(numeric_only=True).drop(columns="seed")
    P = P.set_index("domain").join(Dm); P.to_csv(OUT / "diff_domain.csv")
    C = ["auc", "acc", "ece", "ece_ts", "nll", "hit1", "ndcg5", "task_auc"]
    MODS = ["memo", "mlp", "dg_both", "diff", "mlp+x", "dg_both+x", "late:mlp+diff", "late:dg_both+diff",
            "prior+diff", "late:prior+dg_both+diff", "prior+early:mlp+x", "prior+early:dg_both+x"]
    md = ["# v4 item B -- difficulty as a model input (early fusion) vs late fusion, unseen tasks (`taskcv`)\n\n",
          "`+x` = the kNN difficulty (MiniLM, k chosen on val) appended to the head input and trained end-to-end. "
          "`late:` / `prior+` = logistic regression on the listed logits, fitted on the validation fold. "
          "`ece_ts` = ECE after temperature scaling on the validation fold.\n\n",
          "## 6-domain average (mean ± 95% CI, corrected resampled t)\n\n", summary(M, "model", MODS, C)]
    md.append("\n## Per-domain AUC\n\n" + M.pivot_table(index="model", columns="domain", values="auc").reindex(MODS)
              .round(3).to_markdown() + "\n")
    md.append("\n## Per-domain hit@1\n\n" + M.pivot_table(index="model", columns="domain", values="hit1").reindex(MODS)
              .round(3).to_markdown() + "\n")
    md.append("\n## Per-domain ECE (raw)\n\n" + M.pivot_table(index="model", columns="domain", values="ece").reindex(MODS)
              .round(3).to_markdown() + "\n")
    pairs = [("dg_both+x", "dg_both"), ("mlp+x", "mlp"), ("dg_both+x", "mlp+x"), ("dg_both+x", "late:dg_both+diff"),
             ("mlp+x", "late:mlp+diff"), ("prior+early:dg_both+x", "late:prior+dg_both+diff"),
             ("prior+early:dg_both+x", "prior+diff"), ("prior+early:dg_both+x", "memo"), ("dg_both+x", "memo")]
    for col, lb in [("auc", False), ("hit1", False), ("task_auc", False), ("ece", True), ("ece_ts", True), ("nll", True)]:
        md.append(f"\n## Paired tests — {col}{' (lower is better)' if lb else ''}\n\n" + paired(M, "model", pairs, col, lb))
    md.append("\n## Why does difficulty help in some domains? Domain profile\n\n"
              "`R² task id` / `R² workflow id` = share of label variance explained by the task / workflow mean (all data). "
              "`ρ(task rate, top-5 neighbour rate)` = Spearman between a task's pass rate and the mean pass rate of its 5 "
              "most similar tasks (MiniLM). `rho_task:<m>` = per-fold Spearman, over the test tasks, between the mean "
              "prediction of <m> for a task and the task's true pass rate (mean over folds).\n\n"
              + P.round(3).T.to_markdown() + "\n")
    (OUT / "diff.md").write_text("".join(md), encoding="utf-8")
    print("".join(md))
