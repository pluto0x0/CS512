"""v4 item A: case study -- where does the directed GNN beat the text-only MLP on unseen workflows, and which graph
structure is responsible? CPU only. Uses the v2 wfcv predictions (every workflow is tested exactly once).

Outputs: results/v4/case_*.csv, results/v4/case.md
"""
import json
import pickle
import re
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from common import DOMAINS, PROC, ROOT

V2 = ROOT / "results" / "v2" / "preds"
OUT = ROOT / "results" / "v4"; OUT.mkdir(parents=True, exist_ok=True)
TEXTS = json.load(open(PROC / "texts.json", encoding="utf-8"))
MODELS = ["mlp", "dg_both", "dg_undir", "dg_flip", "dg_noedge", "gcn", "gat"]


def role(i):
    t = TEXTS[i].strip()
    m = re.match(r"You are (?:a|an) ([A-Za-z ]{3,40}?)[.,]", t)
    return m.group(1).strip() if m else t[:40].replace("\n", " ")


def load_preds(dom, df):
    P = {}
    for m in MODELS:
        lg = np.full(len(df), np.nan)
        for s in range(10):
            z = np.load(V2 / f"{dom}__wfcv__{m}__s{s}.npz"); lg[z["test_idx"]] = z["test_logit"]
        P[m] = lg
    fold = np.full(len(df), -1)
    for s in range(10):
        fold[np.load(V2 / f"{dom}__wfcv__mlp__s{s}.npz")["test_idx"]] = s
    return P, fold


def struct(w):
    n = len(w["nodes"]); G = nx.DiGraph(); G.add_nodes_from(range(n)); G.add_edges_from(map(tuple, w["edges"]))
    dag = nx.is_directed_acyclic_graph(G)
    indeg = np.array([G.in_degree(i) for i in range(n)]); outdeg = np.array([G.out_degree(i) for i in range(n)])
    sinks = [i for i in range(n) if outdeg[i] == 0]; srcs = [i for i in range(n) if indeg[i] == 0]
    return {"n_nodes": n, "n_edges": G.number_of_edges(), "density": G.number_of_edges() / max(1, n * (n - 1) / 2),
            "depth": nx.dag_longest_path_length(G) if dag else np.nan, "n_sources": len(srcs), "n_sinks": len(sinks),
            "max_in": int(indeg.max()), "max_out": int(outdeg.max()),
            "sink_roles": tuple(sorted(role(w["nodes"][i]) for i in sinks)),
            "source_roles": tuple(sorted(role(w["nodes"][i]) for i in srcs))}


def describe(w):
    r = [role(i) for i in w["nodes"]]
    used = {a for e in w["edges"] for a in e}
    iso = [f"{i}:{r[i]}" for i in range(len(r)) if i not in used]
    return "; ".join(f"{a}:{r[a]}→{b}:{r[b]}" for a, b in w["edges"]) + (f" | isolated: {', '.join(iso)}" if iso else "")


def main():
    md = ["# v4 item A -- case study: directed GNN vs text-only MLP on unseen workflows (`wfcv`)\n"]
    allrows, twin_rows, feat_rows, ex_rows = [], [], [], []
    for dom in DOMAINS:
        o = pickle.load(open(PROC / f"{dom}.pkl", "rb")); W = o["workflows"]; df = o["samples"].reset_index(drop=True)
        P, fold = load_preds(dom, df)
        y = df.label.values
        cg, cm = (P["dg_both"] > 0) == y, (P["mlp"] > 0) == y
        S = pd.DataFrame([struct(w) for w in W]); S["multiset"] = [tuple(sorted(w["nodes"])) for w in W]
        msize = S.multiset.map(S.multiset.value_counts())
        # task-adjusted quantities: label / logit minus the task mean (within the same test fold for logits)
        d = df[["wf", "task"]].copy(); d["y"] = y; d["fold"] = fold
        d["y_res"] = y - d.groupby("task").y.transform("mean")
        for m in MODELS:
            d[m] = P[m]; d[m + "_res"] = P[m] - d.groupby(["fold", "task"])[m].transform("mean")
        d["g_only"] = cg & ~cm; d["m_only"] = cm & ~cg
        wfa = d.groupby("wf").agg(n=("y", "size"), y=("y", "mean"), y_res=("y_res", "mean"),
                                  g_only=("g_only", "mean"), m_only=("m_only", "mean"),
                                  **{m + "_res": (m + "_res", "mean") for m in MODELS})
        wfa = wfa.join(S); wfa["net"] = wfa.g_only - wfa.m_only; wfa["twin"] = msize.loc[wfa.index] > 1
        wfa["domain"] = dom; feat_rows.append(wfa.reset_index())
        allrows.append({"domain": dom, "graphs": len(W), "node multisets": S.multiset.nunique(),
                        "graphs sharing a multiset %": round(100 * (msize > 1).mean(), 1),
                        "rows G✓M✗ %": round(100 * d.g_only.mean(), 2), "rows M✓G✗ %": round(100 * d.m_only.mean(), 2),
                        "wf with net>0": f"{(wfa.net > 0).sum()}/{len(wfa)}"})
        # ---- twins: same node multiset, different edges, same test fold, same task, different label
        key = S.multiset.to_dict()
        d["ms"] = d.wf.map(key)
        cnt = defaultdict(lambda: [0, 0]); n_pairs = 0
        allp = defaultdict(lambda: [0, 0])
        perfold = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for (f, t), g in d.groupby(["fold", "task"]):
            if g.y.nunique() < 2:
                continue
            pos, neg = g[g.y == 1], g[g.y == 0]
            for m in MODELS:
                a = pos[m].values[:, None] - neg[m].values[None, :]
                diffwf = pos.wf.values[:, None] != neg.wf.values[None, :]   # duplicated (wf, task) rows excluded
                same = (pos.ms.values[:, None] == neg.ms.values[None, :]) & diffwf
                other = (~same) & diffwf
                conc = (a > 1e-6) + 0.5 * (np.abs(a) <= 1e-6)
                cnt[m][0] += conc[same].sum(); cnt[m][1] += same.sum()
                allp[m][0] += conc[other].sum(); allp[m][1] += other.sum()
                perfold[m][f][0] += conc[same].sum(); perfold[m][f][1] += same.sum()
        if cnt["mlp"][1] > 0:
            fa = {m: np.array([perfold[m][f][0] / perfold[m][f][1] for f in range(10) if perfold[m][f][1] > 0])
                  for m in MODELS}
            for m in MODELS:
                dlt = fa["dg_both"] - fa[m]
                twin_rows.append({"domain": dom, "model": m, "twin pairs": cnt[m][1], "folds": len(fa[m]),
                                  "dg_both − model (fold mean)": dlt.mean() if m != "dg_both" else np.nan,
                                  "folds dg_both better": int((dlt > 0).sum()),
                                  "p Wilcoxon": stats.wilcoxon(dlt).pvalue if m != "dg_both" and np.any(dlt != 0) else np.nan,
                                  "twin-pair AUC": cnt[m][0] / cnt[m][1],
                                  "non-twin AUC": allp[m][0] / max(1, allp[m][1]),
                                  "twin share of discordant pairs": cnt[m][1] / (cnt[m][1] + allp[m][1])})
        # ---- which structural features explain the task-adjusted pass rate within a multiset group?
        if (msize > 1).mean() > 0.5:
            w = wfa[wfa.twin].copy()
            w["y_w"] = w.y_res - w.groupby("multiset").y_res.transform("mean")
            for m in ["dg_both", "dg_undir", "mlp"]:
                w[m + "_w"] = w[m + "_res"] - w.groupby("multiset")[m + "_res"].transform("mean")
            for f_ in ["n_edges", "density", "depth", "n_sources", "n_sinks", "max_in", "max_out"]:
                fw = w[f_] - w.groupby("multiset")[f_].transform("mean")
                if fw.std() < 1e-9:
                    continue
                ex_rows.append({"domain": dom, "feature": f_,
                                "ρ(feature, true)": stats.spearmanr(fw, w.y_w)[0],
                                "p": stats.spearmanr(fw, w.y_w)[1],
                                "ρ(feature, dg_both)": stats.spearmanr(fw, w.dg_both_w)[0],
                                "ρ(feature, dg_undir)": stats.spearmanr(fw, w.dg_undir_w)[0]})
            # within-group fit of the GNN to the true workflow effect
            ex_rows.append({"domain": dom, "feature": "(model score)",
                            "ρ(feature, true)": np.nan, "p": stats.spearmanr(w.dg_both_w, w.y_w)[1],
                            "ρ(feature, dg_both)": stats.spearmanr(w.dg_both_w, w.y_w)[0],
                            "ρ(feature, dg_undir)": stats.spearmanr(w.dg_undir_w, w.y_w)[0]})
            # sink role effect (who produces the final answer)
            sr = w.groupby("sink_roles").agg(n=("y_w", "size"), true=("y_w", "mean"), dg_both=("dg_both_w", "mean"),
                                             mlp=("mlp_w", "mean")).sort_values("true")
            sr = sr[sr.n >= 5]
            md.append(f"\n### {dom}: within-multiset effect of the sink-node role(s) (task- and multiset-adjusted)\n\n"
                      "`true` = mean adjusted pass rate; `dg_both`/`mlp` = mean adjusted logit. Groups with ≥5 graphs.\n\n"
                      + sr.round(3).to_markdown() + "\n")
            kw = stats.kruskal(*[g.y_w.values for _, g in w.groupby("sink_roles") if len(g) >= 5])
            md.append(f"\nKruskal-Wallis test of the true adjusted pass rate across sink-role groups: p = {kw.pvalue:.3g}\n")
            if len(sr) > 2:
                r_ = stats.spearmanr(sr.true, sr.dg_both)[0]
                md.append(f"\nSpearman over sink-role groups, true vs dg_both: {r_:.2f}\n")
            # examples: the twin pairs (same fold) with the largest true gap that the GNN orders correctly
            exs = []
            for ms_, g in w.groupby("multiset"):
                g = g.sort_values("y_w")
                if len(g) < 2:
                    continue
                lo, hi = g.iloc[0], g.iloc[-1]
                exs.append((hi.y_w - lo.y_w, lo.name, hi.name))
            exs.sort(reverse=True)
            md.append(f"\n### {dom}: example twin graphs (same agents, different wiring)\n\n")
            for gap, a, b in exs[:2]:
                for tag, i in [("worse", a), ("better", b)]:
                    r = wfa.loc[i]
                    md.append(f"- **{tag}** wf {i}: adj. pass {r.y_res:+.3f} (raw {r.y:.3f}, n={r.n}); dg_both adj. logit "
                              f"{r.dg_both_res:+.3f}; mlp {r.mlp_res:+.3f}; sinks={list(r.sink_roles)}, depth={r.depth}, "
                              f"edges={r.n_edges}\n  - {describe(W[i])}\n")
        else:
            top = wfa.sort_values("net", ascending=False).head(3)
            md.append(f"\n### {dom}: workflows with the largest GNN-over-MLP row gain\n\n")
            for i, r in top.iterrows():
                md.append(f"- wf {i}: net {r.net:+.3f} (G✓M✗ {r.g_only:.3f}, M✓G✗ {r.m_only:.3f}), pass {r.y:.3f}, "
                          f"n_nodes {r.n_nodes}, edges {r.n_edges}, depth {r.depth}, sinks={list(r.sink_roles)}\n"
                          f"  - {describe(W[i])[:600]}\n")
    A = pd.DataFrame(allrows); T = pd.DataFrame(twin_rows); E = pd.DataFrame(ex_rows); F = pd.concat(feat_rows)
    T.to_csv(OUT / "case_twins.csv", index=False); E.to_csv(OUT / "case_features.csv", index=False)
    F.drop(columns=["multiset"]).to_csv(OUT / "case_workflows.csv", index=False)
    # does net gain correlate with structure across all workflows (per domain)?
    cor = []
    for dom, g in F.groupby("domain"):
        for f_ in ["n_nodes", "n_edges", "density", "depth", "n_sinks", "max_in"]:
            if g[f_].std() > 0:
                cor.append({"domain": dom, "feature": f_, "ρ(feature, net gain)": stats.spearmanr(g[f_], g.net,
                                                                                                    nan_policy="omit")[0]})
    C = pd.DataFrame(cor).pivot(index="feature", columns="domain", values="ρ(feature, net gain)").round(2)
    head = ["\n## Overview\n\n", A.to_markdown(index=False), "\n\n## Twin graphs: same node multiset, different edges\n\n"
            "Within-task pairwise AUC over (positive, negative) pairs of workflows in the same test fold and task. "
            "For twin pairs the text-only MLP gets identical inputs, so its AUC is exactly 0.5.\n\n",
            T.pivot(index="model", columns="domain", values="twin-pair AUC").round(3).to_markdown(),
            "\n\nPer-fold paired comparison of the twin-pair AUC, dg_both − model (10 folds, Wilcoxon):\n\n",
            T[T.model != "dg_both"][["domain", "model", "folds", "dg_both − model (fold mean)", "folds dg_both better",
                                     "p Wilcoxon"]].round(3).to_markdown(index=False),
            "\n\nNon-twin pairs (different multisets) for reference:\n\n",
            T.pivot(index="model", columns="domain", values="non-twin AUC").round(3).to_markdown(),
            "\n\nShare of discordant within-task pairs that are twins:\n\n",
            T[T.model == "mlp"][["domain", "twin pairs", "twin share of discordant pairs"]].round(3).to_markdown(index=False),
            "\n\n## Structure features vs the within-multiset workflow effect (GD domains, Spearman)\n\n",
            E.round(3).to_markdown(index=False),
            "\n\n## Structure vs per-workflow net gain (G✓M✗ − M✓G✗), Spearman\n\n", C.to_markdown(), "\n"]
    (OUT / "case.md").write_text("".join(md[:1] + head + md[1:]), encoding="utf-8")
    print("".join(md[:1] + head + md[1:]))


if __name__ == "__main__":
    main()
