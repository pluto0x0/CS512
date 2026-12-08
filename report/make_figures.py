"""Build the report figures from the saved experiment metrics (no retraining).

Run from the CS512 folder:  experiments/.venv/Scripts/python report/make_figures.py
Outputs PDFs into report/figures/ and prints the numbers used, for checking against RESULTS.md.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Reference categorical palette (light mode), fixed order.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#8a8a8a"
INK = "#191919"
INK2 = "#666666"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
DOMS = ["Coding-GD", "Coding-AF", "Math-GD", "Math-AF", "Reason-GD", "Reason-AF"]


def fold_avg(df, metric, key="model"):
    """6-domain average per fold (seed) -> DataFrame[fold x key]."""
    return df.groupby([key, "seed"])[metric].mean().unstack(0)


def corr_ci(d, ratio):
    """Corrected resampled t (Nadeau & Bengio) 95% CI half-width over k folds."""
    d = np.asarray(d, float)
    k = len(d)
    se = np.sqrt((1 / k + ratio) * d.var(ddof=1))
    return stats.t.ppf(0.975, k - 1) * se


v2 = pd.read_csv(RES / "v2" / "metrics_all.csv")
v3i2 = pd.read_csv(RES / "v3" / "item2_rows.csv")
v3i4 = pd.read_csv(RES / "v3" / "item4_rows.csv")
post = pd.read_csv(RES / "post_metrics.csv")
v3enc = pd.concat([pd.read_csv(p) for p in (RES / "v3").glob("metrics__enc__*.csv")])

# n_test / n_train for the corrected t (mean over rows of the wfcv split)
wf = v2[v2.split == "wfcv"]
RATIO_WF = float((wf.n_test / wf.n_train).mean())
print(f"n_test/n_train (wfcv) = {RATIO_WF:.3f}")

# ---------------------------------------------------------------- Fig 1: AUC by split
series = [("memo", "ID lookup (memo)"), ("task_mlp", "Task-only MLP"),
          ("mlp", "Text-only MLP"), ("dg", "Directed GNN")]
vals = {}
r = post[(post.split == "random") & post.seed.isin([0, 1, 2])]
for m, name in [("memo", "memo"), ("task_mlp", "task_mlp"), ("mlp", "mlp"), ("dg", "dirgnn")]:
    vals[("Random\n(official)", m)] = fold_avg(r[r.model == name], "auc").mean().iloc[0]
for m, name in [("memo", "memo"), ("task_mlp", "task_mlp"), ("mlp", "mlp"), ("dg", "dg_both")]:
    vals[("Unseen\nworkflows", m)] = fold_avg(wf[wf.model == name], "auc").mean().iloc[0]
tk = v2[v2.split == "taskcv"]
for m, name in [("memo", "memo"), ("mlp", "mlp"), ("dg", "dg_both")]:
    vals[("Unseen\ntasks", m)] = fold_avg(tk[tk.model == name], "auc").mean().iloc[0]
vals[("Unseen\ntasks", "task_mlp")] = fold_avg(v3i2[v3i2.model == "task_mlp#minilm"], "auc").mean().iloc[0]
splits = ["Random\n(official)", "Unseen\nworkflows", "Unseen\ntasks"]
print("Fig1", {k: round(v, 3) for k, v in vals.items()})

fig, ax = plt.subplots(figsize=(3.4, 2.2))
w = 0.19
for i, (m, name) in enumerate(series):
    xs = np.arange(3) + (i - 1.5) * (w + 0.015)
    ys = [vals[(s, m)] for s in splits]
    ax.bar(xs, [y - 0.5 for y in ys], w, bottom=0.5, color=C[i], label=name, edgecolor="white", linewidth=0.6)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.005, f"{y:.2f}", ha="center", va="bottom", fontsize=5.6, color=INK2)
ax.set_xticks(range(3), splits)
ax.set_ylim(0.5, 0.9)
ax.set_ylabel("ROC-AUC (6-domain avg.)")
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=0.8)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_splits.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig 2: wfcv gains + ablation
a = wf[wf.model.isin(["dg_both", "mlp"])].pivot_table(index=["domain", "seed"], columns="model", values="auc")
a["d"] = a.dg_both - a.mlp
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.05, 1]})
rng = np.random.default_rng(0)
for i, dom in enumerate(DOMS):
    d = a.loc[dom, "d"].values
    ax1.bar(i, d.mean(), 0.6, color=C[0] if dom.endswith("GD") else C[2], edgecolor="white")
    ax1.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=7, color=INK, alpha=0.55, linewidths=0, zorder=3)
ax1.axhline(0, color=GRAY, lw=0.7)
ax1.set_xticks(range(6), [d.replace("-", "\n") for d in DOMS], fontsize=6.5)
ax1.set_ylabel(r"$\Delta$AUC (directed GNN $-$ MLP)")
ax1.set_title("(a) Gain per domain (dots = folds)", loc="left")
from matplotlib.patches import Patch  # noqa: E402
ax1.legend(handles=[Patch(color=C[0], label="G-Designer (GD)"), Patch(color=C[2], label="AFlow (AF)")],
           loc="upper left", handlelength=1.0)
print("Fig2a per-domain mean", a.groupby("domain").d.mean().round(3).to_dict())

variants = [("dg_both", "both directions\n(separate weights)"), ("dg_rev", "successors only"),
            ("dg_undir", "undirected\n(tied weight)"), ("dg_fwd", "predecessors only"),
            ("dg_noedge", "no edges"), ("dg_flip", "random orientation"),
            ("gat", "GAT"), ("gcn", "GCN")]
fa = fold_avg(wf, "auc")
rows = []
for m, lab in variants:
    d = fa[m] - fa["mlp"]
    pv = wf.pivot_table(index=["domain", "seed"], columns="model", values="auc")
    rows.append((lab, d.mean(), corr_ci(d, RATIO_WF), int((pv[m] > pv["mlp"]).sum())))
print("Fig2b", [(l.replace("\n", " "), round(m, 3), round(c, 3), w_) for l, m, c, w_ in rows])
ys = np.arange(len(rows))[::-1]
for y, (lab, m, c, _), (key, _) in zip(ys, rows, variants):
    col = C[0] if key in ("dg_both", "dg_rev", "dg_undir", "dg_fwd") else (C[7] if key in ("dg_flip", "dg_noedge") else GRAY)
    ax2.errorbar(m, y, xerr=c, fmt="o", ms=4, color=col, ecolor=col, elinewidth=1.0, capsize=2)
ax2.axvline(0, color=GRAY, lw=0.7)
ax2.set_yticks(ys, [r[0].replace("\n", " ") for r in rows], fontsize=6.3)
ax2.grid(axis="x", color="#e6e6e6", lw=0.5)
ax2.grid(axis="y", visible=False)
ax2.set_xlabel(r"$\Delta$AUC vs. text-only MLP (95% CI)")
ax2.set_title("(b) Message-passing ablation", loc="left")
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(OUT / "fig_wf.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig 3: unseen tasks dot plot
pts = [("memo", "Workflow prior (memo)", C[1]),
       ("cf_only#gte", "kNN workflow affinity", C[2]),
       ("prior+diff#bge", "Prior + kNN difficulty", C[2]),
       ("knn#bge", "Prior + difficulty + affinity", C[2]),
       ("prior+gnn:dg_both#qwen3", "Prior + GNN", C[6]),
       ("stack:dg_both#gte", "Prior + kNN + GNN (stack)", C[6]),
       ("mlp#minilm", "Text MLP, MiniLM", GRAY),
       ("mlp#gte", "Text MLP, GTE", GRAY),
       ("dg_both#minilm", "Directed GNN, MiniLM", C[0]),
       ("dg_both#gte", "Directed GNN, GTE", C[0]),
       ("dg_both#qwen3", "Directed GNN, Qwen3-Emb", C[0])]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(3.4, 2.5), sharey=True)
ys = np.arange(len(pts))[::-1]
for y, (key, lab, col) in zip(ys, pts):
    sub = v3i2[v3i2.model == key]
    x1 = fold_avg(sub, "auc").mean().iloc[0]
    x2 = fold_avg(sub, "hit1").mean().iloc[0]
    print(f"Fig3 {key}: auc={x1:.3f} hit1={x2:.3f} task_auc={fold_avg(sub, 'task_auc').mean().iloc[0]:.3f}")
    axa.scatter(x1, y, s=18, color=col, zorder=3)
    axb.scatter(x2, y, s=18, color=col, zorder=3)
axb.axvline(0.727, color=C[1], lw=0.6, ls=":")
axa.axvline(0.632, color=C[1], lw=0.6, ls=":")
axa.set_yticks(ys, [p[1] for p in pts], fontsize=6.0)
for ax_, t in [(axa, "Global AUC"), (axb, "Per-task hit@1")]:
    ax_.set_title(t, fontsize=7.5)
    ax_.grid(axis="x", color="#e6e6e6", lw=0.5)
    ax_.grid(axis="y", visible=False)
axa.set_xlim(0.625, 0.675)
axb.set_xlim(0.665, 0.74)
axa.tick_params(axis="x", labelsize=6)
axb.tick_params(axis="x", labelsize=6)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(OUT / "fig_tasks.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig 4: calibration
meths = [("single", "single model"), ("single+TS", "single + TS"), ("mc_dropout", "MC dropout"),
         ("ens5", "5-member ensemble"), ("ens5+TS", "ensemble + TS")]
spl = [("wfcv", "Unseen workflows"), ("taskcv", "Unseen tasks"), ("cross", "Cross-system")]
fig, ax = plt.subplots(figsize=(3.4, 1.95))
w = 0.15
for i, (m, lab) in enumerate(meths):
    ys = []
    for s, _ in spl:
        q = v3i4[(v3i4.split == s) & (v3i4.method == m)]
        ys.append(q.groupby("seed").ece.mean().mean() if s != "cross" else q.ece.mean())
    print("Fig4", m, [round(y, 3) for y in ys])
    ax.bar(np.arange(3) + (i - 2) * (w + 0.012), ys, w, color=C[i], label=lab, edgecolor="white", linewidth=0.5)
ax.set_xticks(range(3), [s[1] for s in spl])
ax.set_ylabel("ECE")
ax.legend(ncol=2, loc="upper left", handlelength=1.0, columnspacing=0.8)
ax.set_ylim(0, 0.19)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_calib.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig 5: twin graphs (v4 case study)
tw = pd.read_csv(RES / "v4" / "case_twins.csv")
tw = tw[tw.domain.isin(["Coding-GD", "Math-GD", "Reason-GD"])]
mods = [("mlp", "Text MLP", GRAY), ("gcn", "GCN", "#b5b5b5"), ("gat", "GAT", "#d0d0d0"),
        ("dg_flip", "flip", C[7]), ("dg_undir", "undir", C[3]), ("dg_both", "Directed GNN", C[0])]
fig, ax = plt.subplots(figsize=(3.4, 1.8))
doms = ["Coding-GD", "Reason-GD", "Math-GD"]
w = 0.13
for i, (m, lab, col) in enumerate(mods):
    ys = [tw[(tw.domain == d) & (tw.model == m)]["twin-pair AUC"].iloc[0] for d in doms]
    print("Fig5", m, [round(y, 3) for y in ys])
    ax.bar(np.arange(3) + (i - 2.5) * (w + 0.01), np.array(ys) - 0.5, w, bottom=0.5, color=col, label=lab,
           edgecolor="white", linewidth=0.5)
ax.axhline(0.5, color=INK2, lw=0.6)
ax.set_xticks(range(3), doms)
ax.set_ylabel("Within-task AUC\non twin pairs")
ax.set_ylim(0.48, 0.67)
ax.legend(ncol=2, loc="upper right", handlelength=1.0, columnspacing=0.8)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_twins.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig 6: one Coding-GD twin pair (illustration)
import json  # noqa: E402
import pickle  # noqa: E402
import re  # noqa: E402

import networkx as nx  # noqa: E402

PROC = ROOT / "experiments" / "data" / "processed"
TXT = json.load(open(PROC / "texts.json", encoding="utf-8"))
W = pickle.load(open(PROC / "Coding-GD.pkl", "rb"))["workflows"]
ABBR = {"programming expert": "PE", "project manager": "PM", "test analyst": "TA", "bug fixer": "BF",
        "algorithm designer": "AD"}
RCOL = {"PE": C[0], "PM": C[3], "TA": C[2], "BF": C[7], "AD": C[6]}


def _role(i):
    m = re.match(r"You are (?:a|an) ([A-Za-z ]+?)[.,]", TXT[i].strip())
    return ABBR.get(m.group(1).strip() if m else "", "?")


fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.75))
for ax_, (wid, title) in zip(axs, [(797, "wf 797: 45% solved"), (8, "wf 8: 90% solved")]):
    w = W[wid]
    G = nx.DiGraph(); G.add_nodes_from(range(len(w["nodes"]))); G.add_edges_from(map(tuple, w["edges"]))
    for layer, nodes in enumerate(nx.topological_generations(G)):
        for n in nodes:
            G.nodes[n]["layer"] = layer
    pos = nx.multipartite_layout(G, subset_key="layer", align="horizontal", scale=1)
    pos = {k: (v[0], -v[1]) for k, v in pos.items()}
    labs = {n: _role(w["nodes"][n]) for n in G}
    nx.draw_networkx_edges(G, pos, ax=ax_, arrowsize=6, width=0.6, edge_color=INK2, node_size=260,
                           connectionstyle="arc3,rad=0.0")
    nx.draw_networkx_nodes(G, pos, ax=ax_, node_size=260, node_color=[RCOL[labs[n]] for n in G], linewidths=0)
    nx.draw_networkx_labels(G, pos, labs, ax=ax_, font_size=5.5, font_color="white", font_weight="bold")
    ax_.set_title(title, fontsize=7)
    ax_.axis("off")
fig.tight_layout(pad=0.2, w_pad=0.4)
fig.savefig(OUT / "fig_twin_example.pdf")
plt.close(fig)

# ---------------------------------------------------------------- numbers for the encoder table
for split in ["wfcv", "taskcv"]:
    e = v3enc[(v3enc.split == split)]
    t = e.groupby(["model", "seed"])[["auc", "task_auc", "hit1"]].mean().groupby("model").mean().round(3)
    print(split, "\n", t)
print("done")
