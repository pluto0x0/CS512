"""Shared data loading, splits, models, training and metrics."""
import json
import pickle
import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv
from torch_geometric.utils import scatter

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
DOMAINS = ["Coding-GD", "Coding-AF", "Math-GD", "Math-AF", "Reason-GD", "Reason-AF"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# --------------------------------------------------------------------------- data
class Domain:
    """Holds workflows (as one flat node/edge table) + task ids + samples for one or more domains."""

    def __init__(self, names, emb):
        self.emb = emb
        wfs, tasks, frames = [], [], []
        for d in names:
            o = pickle.load(open(PROC / f"{d}.pkl", "rb"))
            df = o["samples"].copy()
            df["wf"] += len(wfs); df["task"] += len(tasks); df["domain"] = d
            wfs += o["workflows"]; tasks += o["tasks"]; frames.append(df)
        self.samples = pd.concat(frames, ignore_index=True)
        self.task_text = torch.tensor(tasks, dtype=torch.long)
        n_nodes = [len(w["nodes"]) for w in wfs]
        n_edges = [len(w["edges"]) for w in wfs]
        self.nptr = torch.tensor(np.concatenate([[0], np.cumsum(n_nodes)]), dtype=torch.long)
        self.eptr = torch.tensor(np.concatenate([[0], np.cumsum(n_edges)]), dtype=torch.long)
        self.n_nodes = torch.tensor(n_nodes); self.n_edges = torch.tensor(n_edges)
        self.node_text = torch.tensor([n for w in wfs for n in w["nodes"]], dtype=torch.long)
        self.edge_local = torch.tensor([e for w in wfs for e in w["edges"]], dtype=torch.long).view(-1, 2)
        self.node_pe = torch.tensor(np.concatenate([struct_feats(w) for w in wfs]), dtype=torch.long)
        # control for the edge-direction ablation: every edge reversed with prob. 0.5 (fixed, seed 12345)
        flip = np.random.RandomState(12345).rand(len(self.edge_local)) < 0.5
        el = self.edge_local.clone(); el[torch.from_numpy(flip)] = el[torch.from_numpy(flip)].flip(1)
        self.edge_local_flip = el
        self.n_wf, self.n_task = len(wfs), len(tasks)

    def to(self, dev):
        for k in ["task_text", "nptr", "eptr", "n_nodes", "n_edges", "node_text", "edge_local", "node_pe",
                  "edge_local_flip"]:
            setattr(self, k, getattr(self, k).to(dev))
        self.emb = self.emb.to(dev)
        return self

    def batch_graphs(self, wf, flip=False):
        """Gather the graphs of workflows `wf` (LongTensor [B]) into one disjoint batch."""
        nn_ = self.n_nodes[wf]; ne = self.n_edges[wf]
        B = wf.numel()
        batch = torch.repeat_interleave(torch.arange(B, device=wf.device), nn_)
        start = torch.cumsum(nn_, 0) - nn_
        node_off = torch.arange(batch.numel(), device=wf.device) - start[batch]
        gnode = self.nptr[wf][batch] + node_off
        eb = torch.repeat_interleave(torch.arange(B, device=wf.device), ne)
        estart = torch.cumsum(ne, 0) - ne
        e_off = torch.arange(eb.numel(), device=wf.device) - estart[eb]
        ge = self.eptr[wf][eb] + e_off
        el = self.edge_local_flip if flip else self.edge_local
        edge_index = (el[ge] + start[eb].unsqueeze(1)).t().contiguous()
        x = self.emb[self.node_text[gnode]]
        return x, edge_index, batch, self.node_pe[gnode]


def struct_feats(w):
    """Per-node structural ids: [in_deg, out_deg, depth-from-root] (clipped)."""
    n = len(w["nodes"]); indeg = [0] * n; outdeg = [0] * n; adj = [[] for _ in range(n)]
    for s, t in w["edges"]:
        outdeg[s] += 1; indeg[t] += 1; adj[s].append(t)
    roots = [i for i in range(n) if indeg[i] == 0] or [0]
    depth = [-1] * n; q = deque(roots)
    for r in roots:
        depth[r] = 0
    while q:
        u = q.popleft()
        for v in adj[u]:
            if depth[v] < 0:
                depth[v] = depth[u] + 1; q.append(v)
    depth = [d if d >= 0 else 7 for d in depth]
    return np.array([[min(a, 4), min(b, 4), min(d, 7)] for a, b, d in zip(indeg, outdeg, depth)])


# --------------------------------------------------------------------------- splits
def make_split(df, kind, seed, frac=(0.8, 0.1, 0.1)):
    """Return a Series of 'train'/'val'/'test' for samples df."""
    if kind == "random":
        return df["split"].values
    if kind in ("wfcv", "taskcv"):
        # grouped K=10-fold CV: seed = 10*rep + fold; test = fold, val = next fold, train = other 8 folds
        rep, fold = divmod(seed, 10)
        key = kind[:-2]
        ids = np.array(sorted(df[key].unique())); np.random.RandomState(1000 + rep).shuffle(ids)
        folds = np.array_split(ids, 10)
        lab = {i: "train" for i in ids} | {i: "val" for i in folds[(fold + 1) % 10]} | {i: "test" for i in folds[fold]}
        return df[key].map(lab).values
    rng = np.random.RandomState(seed)
    key = {"wf": "wf", "task": "task"}[kind]
    ids = np.array(sorted(df[key].unique())); rng.shuffle(ids)
    n = len(ids); a = int(round(frac[0] * n)); b = a + int(round(frac[1] * n))
    lab = {i: "train" for i in ids[:a]} | {i: "val" for i in ids[a:b]} | {i: "test" for i in ids[b:]}
    return df[key].map(lab).values


# --------------------------------------------------------------------------- models
class Head(nn.Module):
    def __init__(self, dg, dt, h, p):
        super().__init__()
        self.tproj = nn.Sequential(nn.Linear(dt, h), nn.ReLU(), nn.Linear(h, h))
        self.mlp = nn.Sequential(nn.Linear(dg + h, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))

    def forward(self, g, t):
        return self.mlp(torch.cat([g, self.tproj(t)], -1)).squeeze(-1)


class Predictor(nn.Module):
    """kind in {task_mlp, mlp, gcn, gat, dirgnn, dirgnn_t, dirgnn_nope, graph_only}"""

    def __init__(self, kind, d, h=512, layers=2, p=0.2, n_extra=0):
        super().__init__()
        self.kind = kind
        self.n_extra = n_extra  # v4: extra per-task input features (data.task_extra) concatenated to the head input
        self.inp = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p))
        if kind in ("gcn", "gat"):
            self.convs = nn.ModuleList(
                [GCNConv(h, h) if kind == "gcn" else GATConv(h, h // 4, heads=4) for _ in range(layers)])
        if kind.startswith("dg_"):  # direction ablation family (no structural ids, mean||max readout)
            self.ws = nn.ModuleList([nn.Linear(h, h) for _ in range(layers)])
            self.wi = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(layers)])
            self.wo = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(layers)])
            self.ln = nn.ModuleList([nn.LayerNorm(h) for _ in range(layers)])
        if kind.startswith("dirgnn") or kind == "graph_only":
            self.pe = nn.ModuleList([nn.Embedding(5, h), nn.Embedding(5, h), nn.Embedding(8, h)])
            self.ws = nn.ModuleList([nn.Linear(h, h) for _ in range(layers)])
            self.wi = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(layers)])
            self.wo = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(layers)])
            self.ln = nn.ModuleList([nn.LayerNorm(h) for _ in range(layers)])
        if kind == "dirgnn_t":
            self.film = nn.Linear(d, 2 * h)
        dg = 2 * h if (kind.startswith("dirgnn") or kind == "graph_only" or kind.startswith("dg_")) else h
        self.head = Head(dg + n_extra, d, h, p)
        self.drop = nn.Dropout(p)

    def forward(self, data, wf, task):
        t = data.emb[data.task_text[task]]
        if self.kind == "graph_only":
            t = torch.zeros_like(t)
        if self.kind == "task_mlp":
            return self.head(torch.zeros(t.size(0), self.head.mlp[0].in_features - self.head.tproj[-1].out_features,
                                         device=t.device), t)
        x, ei, batch, pe = data.batch_graphs(wf, flip=self.kind == "dg_flip")
        h = self.inp(x)
        B = wf.numel()
        if self.kind.startswith("dg_"):
            return self.head(self._ext(self.dg_encode(h, ei, batch, B), data, task), t)
        if self.kind == "mlp":
            return self.head(self._ext(scatter(h, batch, 0, dim_size=B, reduce="mean"), data, task), t)
        if self.kind in ("gcn", "gat"):
            und = torch.cat([ei, ei.flip(0)], 1)
            for conv in self.convs:
                h = self.drop(F.relu(conv(h, und))) + h
            return self.head(scatter(h, batch, 0, dim_size=B, reduce="mean"), t)
        # directed, edge-direction-aware GNN (separate in/out messages) + structural encodings
        if self.kind != "dirgnn_nope":
            h = h + sum(emb(pe[:, i]) for i, emb in enumerate(self.pe))
        if self.kind == "dirgnn_t":
            g_, b_ = self.film(t).chunk(2, -1)
            h = h * (1 + g_[batch]) + b_[batch]
        src, dst = ei
        N = h.size(0)
        for ws, wi, wo, ln in zip(self.ws, self.wi, self.wo, self.ln):
            m_in = scatter(h[src], dst, 0, dim_size=N, reduce="mean")   # from predecessors
            m_out = scatter(h[dst], src, 0, dim_size=N, reduce="mean")  # from successors
            h = h + self.drop(F.relu(ln(ws(h) + wi(m_in) + wo(m_out))))
        g = torch.cat([scatter(h, batch, 0, dim_size=B, reduce="mean"),
                       scatter(h, batch, 0, dim_size=B, reduce="max")], -1)
        return self.head(g, t)


    def _ext(self, g, data, task):
        return torch.cat([g, data.task_extra[task]], -1) if self.n_extra else g

    def dg_encode(self, h, ei, batch, B):
        """Edge-direction ablation. mode: both (separate pred/succ weights = dirgnn_nope), fwd (pred only),
        rev (succ only), undir (pred+succ with one tied weight), flip (both, on randomly re-oriented edges),
        noedge (same layers, no messages)."""
        mode = self.kind[3:]
        src, dst = ei
        N = h.size(0)
        for ws, wi, wo, ln in zip(self.ws, self.wi, self.wo, self.ln):
            z = ws(h)
            if mode != "noedge":
                m_in = scatter(h[src], dst, 0, dim_size=N, reduce="mean")
                m_out = scatter(h[dst], src, 0, dim_size=N, reduce="mean")
                if mode in ("both", "flip"):
                    z = z + wi(m_in) + wo(m_out)
                elif mode == "fwd":
                    z = z + wi(m_in)
                elif mode == "rev":
                    z = z + wo(m_out)
                elif mode == "undir":
                    z = z + wi(m_in) + wi(m_out)
                else:
                    raise ValueError(mode)
            h = h + self.drop(F.relu(ln(z)))
        return torch.cat([scatter(h, batch, 0, dim_size=B, reduce="mean"),
                          scatter(h, batch, 0, dim_size=B, reduce="max")], -1)


# --------------------------------------------------------------------------- metrics
def utility(wf, y, p):
    """FLORA/GLOW-style utility: mean over k=1..N of |topk_pred ∩ topk_true|/k on per-workflow mean scores."""
    d = pd.DataFrame({"wf": wf, "y": y, "p": p}).groupby("wf").mean()
    if len(d) < 2:
        return float("nan")
    # ties (in truth or prediction) are broken uniformly at random; average over 20 draws
    rng = np.random.RandomState(0); vals = []
    p = d.p.round(6).values; y = d.y.values; ids = np.arange(len(d))
    for _ in range(20):
        r = rng.rand(len(d))
        tr = ids[np.lexsort((r, -y))]; pr = ids[np.lexsort((rng.rand(len(d)), -p))]
        vals.append(np.mean([len(set(tr[:k]) & set(pr[:k])) / k for k in range(1, len(d) + 1)]))
    return float(np.mean(vals))


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    conf = np.where(p >= 0.5, p, 1 - p); pred = (p >= 0.5).astype(int)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def basic_metrics(y, p, wf):
    from sklearn.metrics import roc_auc_score, log_loss
    out = {"acc": float(((p >= 0.5) == y).mean()), "utility": utility(wf, y, p), "ece": ece(y, p),
           "nll": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))}
    out["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    return out


# --------------------------------------------------------------------------- training
def task_grouped_order(task, rng):
    """Shuffle samples but keep each task's samples contiguous (for in-batch pairwise ranking loss)."""
    order = rng.permutation(len(task))
    tasks = task[order]
    tperm = rng.permutation(tasks.max() + 1)
    return order[np.argsort(tperm[tasks], kind="stable")]


def pairwise_rank_loss(logit, y, task):
    same = (task[:, None] == task[None, :]) & (y[:, None] > y[None, :])
    if not same.any():
        return logit.new_zeros(())
    i, j = same.nonzero(as_tuple=True)
    return F.softplus(-(logit[i] - logit[j])).mean()


def train_eval(data, split, model_kind, seed, rank_w=0.0, lr=5e-4, wd=5e-4, max_epochs=None, patience=8, max_steps=120,
               verbose=False, init_seed=None, mc_passes=0):
    """init_seed: seed for weights + batch order (default = seed, i.e. the original behaviour; v3 deep ensembles vary it).
    mc_passes > 0: additionally return MC-dropout predictions (logit of the mean probability over passes) as
    out['val_mc'], out['test_mc']."""
    seed = seed if init_seed is None else init_seed
    set_seed(seed)
    df = data.samples
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    wf_all = torch.tensor(df.wf.values, device=DEV); task_all = torch.tensor(df.task.values, device=DEV)
    y_all = torch.tensor(df.label.values, dtype=torch.float, device=DEV)
    # v4: "<kind>+x" = same model with data.task_extra appended to the head input (default: unchanged behaviour)
    kind, n_extra = (model_kind[:-2], data.task_extra.size(1)) if model_kind.endswith("+x") else (model_kind, 0)
    model = Predictor(kind, data.emb.size(1), n_extra=n_extra).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ntr = len(idx["train"])
    bs = 256 if ntr < 50000 else 1024
    if max_epochs is None:
        max_epochs = int(np.clip(30000 // max(1, min(max_steps, ntr // bs)), 8, 150))
    rng = np.random.RandomState(seed)

    @torch.no_grad()
    def predict(ii):
        model.eval(); out = []
        for k in range(0, len(ii), 8192):
            b = torch.tensor(ii[k:k + 8192], device=DEV)
            out.append(model(data, wf_all[b], task_all[b]))
        return torch.cat(out).float().cpu().numpy() if out else np.zeros(0)

    best, best_state, bad = -1, None, 0
    yv = df.label.values[idx["val"]]
    for ep in range(max_epochs):
        model.train()
        order = idx["train"][task_grouped_order(df.task.values[idx["train"]], rng)] if rank_w > 0 \
            else rng.permutation(idx["train"])
        order = order[:max_steps * bs]  # epoch = at most max_steps random mini-batches (only binds on Reason-GD)
        for k in range(0, len(order), bs):
            b = torch.tensor(order[k:k + bs], device=DEV)
            logit = model(data, wf_all[b], task_all[b])
            loss = F.binary_cross_entropy_with_logits(logit, y_all[b])
            if rank_w > 0:
                loss = loss + rank_w * pairwise_rank_loss(logit, y_all[b], task_all[b])
            opt.zero_grad(); loss.backward(); opt.step()
        lv = predict(idx["val"])
        score = ((lv > 0) == yv).mean() + 1e-3 * (-np.mean(np.logaddexp(0, -np.where(yv == 1, lv, -lv))))
        if verbose:
            print(f"ep {ep} val acc {((lv > 0) == yv).mean():.4f}", flush=True)
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    out = {s: predict(idx[s]) for s in ("val", "test")}
    if mc_passes:
        with torch.no_grad():
            for s in ("val", "test"):
                acc = 0
                for k_ in range(mc_passes):
                    torch.manual_seed(10_000 + k_)
                    model.train(); ps = []
                    for k in range(0, len(idx[s]), 8192):
                        b = torch.tensor(idx[s][k:k + 8192], device=DEV)
                        ps.append(torch.sigmoid(model(data, wf_all[b], task_all[b]).float()))
                    acc = acc + (torch.cat(ps).cpu().numpy() if ps else np.zeros(0))
                pm = np.clip(acc / mc_passes, 1e-6, 1 - 1e-6)
                out[f"{s}_mc"] = np.log(pm) - np.log1p(-pm)
        model.eval()
    return out, idx, ep + 1


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def load_emb(name="minilm"):
    return torch.tensor(np.load(ROOT / "cache" / f"emb_{name}.npy"))
