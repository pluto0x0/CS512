"""Step 7 helper: compact summary tables for RESULTS.md (domain-averaged, mean±std over seeds).

For comparability every model in a split is evaluated on the same seeds (wf: seeds 0-2, as the ablations
were run with 3 seeds; the main models also have seeds 3-4 in tables.md).
"""
import numpy as np
import pandas as pd

from common import ROOT

R = ROOT / "results"
p = pd.read_csv(R / "post_metrics.csv")
p = p[p.seed <= 2]
ORDER = ["memo", "task_mlp", "graph_only", "mlp", "gcn", "gat", "dirgnn", "dirgnn_nope", "dirgnn_t",
         "mlp_rank", "gat_rank", "dirgnn_rank"]
out = []


def ms(x):
    return f"{np.mean(x):.3f}±{np.std(x):.3f}"


def avg_table(split, cols, title):
    d = p[p.split == split]
    g = d.groupby(["model", "seed"])[cols].mean()
    t = pd.DataFrame({c: g[c].groupby("model").apply(ms) for c in cols})
    t = t.reindex([m for m in ORDER if m in t.index])
    out.append(f"\n### {title}\n\n" + t.to_markdown() + "\n")


def dom_table(split, col, title, models=None):
    d = p[p.split == split]
    if models:
        d = d[d.model.isin(models)]
    t = d.groupby(["model", "domain"])[col].apply(ms).unstack()
    t = t.reindex([m for m in ORDER if m in t.index])
    out.append(f"\n### {title}\n\n" + t.to_markdown() + "\n")


def paired(split, a, b, col):
    d = p[p.split == split].pivot_table(index=["domain", "seed"], columns="model", values=col)
    diff = (d[a] - d[b]).dropna()
    per_dom = diff.groupby("domain").mean()
    return f"{a} − {b} on {col} ({split}): mean {diff.mean():+.3f}, wins {int((diff > 0).sum())}/{len(diff)} " \
           f"(domain,seed) pairs; per domain " + ", ".join(f"{k} {v:+.3f}" for k, v in per_dom.items())


main = ["memo", "task_mlp", "mlp", "gcn", "gat", "dirgnn"]
avg_table("random", ["acc", "auc", "utility"], "Random split (official 80/10/10) — 6-domain average")
dom_table("random", "acc", "Random split — accuracy per domain", main)
for sp, name in [("wf", "Unseen workflows"), ("task", "Unseen tasks"), ("cross", "Cross-system GD↔AF")]:
    avg_table(sp, ["acc", "auc", "utility", "wf_rho"], f"{name} — prediction (6-domain/6-direction average)")
    dom_table(sp, "auc", f"{name} — AUC per domain", None if sp != "cross" else main)
for sp, name in [("random", "Random split"), ("wf", "Unseen workflows"), ("task", "Unseen tasks"), ("cross", "Cross-system")]:
    avg_table(sp, ["hit1", "hit1_random", "hit1_oracle", "ndcg5", "task_auc", "task_rho"], f"{name} — per-task workflow ranking")
for sp, name in [("random", "Random split"), ("wf", "Unseen workflows"), ("task", "Unseen tasks"), ("cross", "Cross-system")]:
    avg_table(sp, ["ece", "T", "ece_ts", "conf_cov", "conf_size"], f"{name} — calibration & split conformal (α=0.1)")

lines = [paired("wf", "dirgnn_nope", "mlp", "auc"), paired("wf", "dirgnn_nope", "mlp", "acc"),
         paired("wf", "dirgnn", "mlp", "auc"), paired("wf", "gcn", "mlp", "auc"), paired("wf", "gat", "mlp", "auc"),
         paired("task", "dirgnn", "mlp", "auc"), paired("task", "gcn", "mlp", "auc"),
         paired("random", "gcn", "mlp", "acc"), paired("random", "gat", "mlp", "acc"),
         paired("wf", "dirgnn_nope", "dirgnn", "auc"), paired("wf", "dirgnn_rank", "dirgnn", "task_auc"),
         paired("task", "dirgnn_rank", "dirgnn", "task_auc"), paired("task", "mlp_rank", "mlp", "task_auc"),
         paired("task", "memo", "dirgnn", "task_auc")]
out.append("\n### Paired differences (same split & seed)\n\n" + "\n".join("- " + l for l in lines) + "\n")

t = pd.read_csv(R / "metrics.csv").drop_duplicates(["domain", "split", "model", "seed"], keep="last")
t = t[t.split == "random"].groupby(["model", "domain"]).train_s.mean().unstack().round(1)
out.append("\n### Training time per run, random split (s, RTX 3060 Ti, incl. validation passes)\n\n" + t.to_markdown() + "\n")
(R / "summary.md").write_text("".join(out), encoding="utf-8")
print("".join(out))
