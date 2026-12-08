"""Step 7 helper: aggregate metrics.csv / post_metrics.csv into markdown tables (mean ± std over seeds)."""
import sys

import pandas as pd

from common import ROOT

R = ROOT / "results"
timing = pd.read_csv(R / "metrics.csv").drop_duplicates(["domain", "split", "model", "seed"], keep="last")
post = pd.read_csv(R / "post_metrics.csv")
met = post  # accuracy/utility/ranking/calibration are all recomputed from saved predictions (s04)
ORDER = ["memo", "task_mlp", "graph_only", "mlp", "gcn", "gat", "dirgnn", "dirgnn_nope", "dirgnn_t",
         "mlp_rank", "dirgnn_rank", "gat_rank"]


def ms(s):
    return f"{s.mean():.3f}±{s.std(ddof=0):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def table(df, split, metric, models=None):
    d = df[df.split == split]
    if models is not None:
        d = d[d.model.isin(models)]
    piv = d.groupby(["model", "domain"])[metric].apply(ms).unstack("domain")
    avg = d.groupby(["model", "seed"])[metric].mean().groupby("model").apply(ms)
    piv["Avg"] = avg
    piv = piv.reindex([m for m in ORDER if m in piv.index] + [m for m in piv.index if m not in ORDER])
    return f"\n**{split} — {metric}**\n\n" + piv.to_markdown() + "\n"


out = []
for split in ["random", "wf", "task", "cross"]:
    if (met.split == split).any():
        for m in ["acc", "auc", "utility"]:
            out.append(table(met, split, m))
for split in ["random", "wf", "task", "cross"]:
    if (post.split == split).any():
        for m in ["hit1", "ndcg5", "task_auc", "wf_rho"]:
            out.append(table(post, split, m))
        out.append(table(post, split, "hit1_random", ["memo"]))
        out.append(table(post, split, "hit1_oracle", ["memo"]))
for split in ["wf", "task", "cross"]:
    if (post.split == split).any():
        for m in ["ece", "ece_ts", "conf_cov", "conf_size"]:
            out.append(table(post, split, m))
out.append(table(timing, "random", "train_s"))
out.append(table(timing, "random", "epochs"))
txt = "\n".join(out)
(R / "tables.md").write_text(txt, encoding="utf-8")
print(txt if "-q" not in sys.argv else "ok")
