"""Items 1 & 3: tables with confidence intervals and paired significance tests (results/v2 -> results/v2/stats.md).

Design: 10-fold grouped CV (folds over workflows for `wfcv`, over tasks for `taskcv`); fold f is test, fold f+1 is
validation. All models see identical folds, so comparisons are paired by (domain, fold).

Statistics
  * 6-domain average: per fold, average the 6 domains, then mean over the 10 folds.
  * 95% CI and p-value: corrected resampled t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004), which inflates
    the variance by (1/J + n_test/n_train) to account for overlapping training sets across folds (J = 10 folds,
    n_test/n_train = 1/8). This is conservative compared with a naive t-test.
  * Wilcoxon signed-rank over the 60 (domain, fold) paired differences, and wins = #pairs with diff > 0.
  * Holm correction is applied within each family of comparisons (one table = one family).
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import DOMAINS, ROOT

R = ROOT / "results" / "v2"
m = pd.concat([pd.read_csv(f) for f in sorted(R.glob("metrics__*.csv"))], ignore_index=True)
m = m.drop_duplicates(["domain", "split", "model", "seed"], keep="last")
m.to_csv(R / "metrics_all.csv", index=False)
RHO = 1 / 8  # n_test / n_train
out = []


def ct(x):
    """corrected resampled t: mean, half-width of 95% CI, two-sided p (H0: mean = 0)."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]; J = len(x)
    if J < 2:
        return np.nan, np.nan, np.nan
    v = np.var(x, ddof=1) * (1 / J + RHO)
    se = np.sqrt(v)
    t = x.mean() / se if se > 0 else np.inf * np.sign(x.mean())
    return x.mean(), stats.t.ppf(0.975, J - 1) * se, 2 * stats.t.sf(abs(t), J - 1)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (n - r) * p[i])); adj[i] = run
    return adj


def fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def dom_avg(split, col):
    d = m[m.split == split].pivot_table(index="seed", columns=["model", "domain"], values=col)
    return d.T.groupby(level="model").mean().T  # seed x model (6-domain avg)


def summary_table(split, models, cols, title, note=""):
    rows = []
    for mod in models:
        r = {"model": mod}
        for c in cols:
            a = dom_avg(split, c)
            if mod not in a:
                r[c] = "–"; continue
            mu, hw, _ = ct(a[mod])
            r[c] = f"{mu:.3f} ± {hw:.3f}"
        rows.append(r)
    t = pd.DataFrame(rows).set_index("model")
    out.append(f"\n### {title}\n\n{note}" + t.to_markdown() + "\n")


def paired_table(split, pairs, col, title, note=""):
    d = m[m.split == split].pivot_table(index=["domain", "seed"], columns="model", values=col)
    rows = []
    for a, b in pairs:
        if a not in d or b not in d:
            continue
        diff = (d[a] - d[b]).dropna()
        avg = diff.groupby(level="seed").mean()
        mu, hw, p = ct(avg)
        try:
            pw = stats.wilcoxon(diff.values).pvalue
        except ValueError:
            pw = np.nan
        per = {dom: ct(diff.xs(dom, level="domain").values) for dom in DOMAINS if dom in diff.index.get_level_values(0)}
        rows.append({"comparison": f"{a} − {b}", "Δ (6-dom avg)": f"{mu:+.3f}", "95% CI": f"[{mu - hw:+.3f}, {mu + hw:+.3f}]",
                     "p (corr. t)": p, "p Wilcoxon (60 pairs)": pw, "wins": f"{int((diff > 0).sum())}/{len(diff)}",
                     **{dom: f"{v[0]:+.3f}{'*' if v[2] < 0.05 else ''}" for dom, v in per.items()}})
    t = pd.DataFrame(rows)
    t["p Holm"] = holm(t["p (corr. t)"].values)
    for c in ["p (corr. t)", "p Wilcoxon (60 pairs)", "p Holm"]:
        t[c] = t[c].map(fmt_p)
    cols = ["comparison", "Δ (6-dom avg)", "95% CI", "p (corr. t)", "p Holm", "p Wilcoxon (60 pairs)", "wins"] + \
           [c for c in DOMAINS if c in t]
    out.append(f"\n### {title}\n\n{note}" + t[cols].to_markdown(index=False) + "\n")


def per_domain(split, models, col, title):
    d = m[(m.split == split) & m.model.isin(models)]
    t = d.groupby(["model", "domain"])[col].apply(lambda x: f"{ct(x)[0]:.3f}±{ct(x)[1]:.3f}").unstack()
    t = t.reindex([x for x in models if x in t.index])[[c for c in DOMAINS if c in t.columns]]
    out.append(f"\n### {title}\n\n" + t.to_markdown() + "\n")


# ------------------------------------------------------------------------------------------- item 1
POINT = ["memo", "task_mlp", "mlp", "gcn", "gat", "dg_both"]
DIRS = ["dg_both", "dg_fwd", "dg_rev", "dg_undir", "dg_flip", "dg_noedge"]
out.append("## Item 1 — unseen workflows, 10-fold grouped CV\n")
summary_table("wfcv", POINT + DIRS[1:], ["auc", "acc", "utility", "wf_rho", "hit1", "ndcg5", "task_auc"],
              "Prediction and ranking, 6-domain average (mean ± 95% CI half-width, corrected resampled t)")
per_domain("wfcv", POINT + DIRS[1:], "auc", "AUC per domain (mean ± 95% CI over 10 folds)")
for col in ["auc", "utility", "wf_rho", "acc"]:
    paired_table("wfcv", [("dg_both", "mlp"), ("gcn", "mlp"), ("gat", "mlp"), ("dg_both", "gcn"), ("dg_both", "gat")], col,
                 f"Paired tests vs. text-only MLP — {col}", "Per-domain columns: mean Δ over folds; * = corrected-t p<0.05.\n\n")
for col in ["auc", "wf_rho"]:
    paired_table("wfcv", [("dg_both", d) for d in DIRS[1:]] + [(d, "mlp") for d in DIRS[1:]], col,
                 f"Edge-direction ablation — {col}",
                 "dg_both: separate predecessor/successor weights (= dirgnn_nope). fwd: predecessor messages only. "
                 "rev: successor messages only. undir: both directions with one tied weight (direction-blind). "
                 "flip: both, separate weights, on edges whose orientation was randomised (p=0.5, fixed). "
                 "noedge: same layers and readout, no messages.\n\n")

# ------------------------------------------------------------------------------------------- item 3
LOSSES = ["bce", "pair", "lambda", "list", "bce_list"]
for split, name in [("wfcv", "unseen workflows (rank new workflows for known tasks)"),
                    ("taskcv", "unseen tasks (rank known workflows for new tasks)")]:
    out.append(f"\n## Item 3 — training for ranking, {name}\n")
    models = ["memo"] + [x for b in ["mlp", "dg_both"] for x in [b] + [f"{b}@{l}" for l in LOSSES]]
    summary_table(split, models, ["hit1", "hit1_random", "hit1_oracle", "ndcg5", "task_auc", "wf_rho", "auc"],
                  "Per-task ranking, 6-domain average (mean ± 95% CI)",
                  "`<model>` = pointwise BCE (s03 protocol: random batches, early stop on val accuracy). "
                  "`<model>@<loss>` = task-list sampler (32 tasks × ≤32 candidates), early stop on val NDCG@5.\n\n")
    for col in ["hit1", "ndcg5", "task_auc"]:
        pairs = [(f"{b}@{l}", b) for b in ["dg_both", "mlp"] for l in LOSSES] + \
                [(f"dg_both@{l}", "dg_both@bce") for l in LOSSES[1:]] + [("dg_both@list", "mlp@list"), ("dg_both", "memo")]
        paired_table(split, pairs, col, f"Paired tests — {col}")
    per_domain(split, ["mlp", "dg_both", "dg_both@bce", "dg_both@pair", "dg_both@lambda", "dg_both@list",
                       "dg_both@bce_list", "memo"], "hit1", "hit@1 per domain")

t = m.groupby(["split", "model", "domain"]).train_s.mean().unstack().round(1)
out.append("\n### Mean training time per run (s, RTX 5090, 18 processes sharing the GPU)\n\n" + t.to_markdown() + "\n")
(R / "stats.md").write_text("".join(out), encoding="utf-8")
print("".join(out))
