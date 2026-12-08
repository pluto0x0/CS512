"""Item 3: train the predictor directly for per-task workflow ranking (pairwise / LambdaRank / listwise losses).

Training lists: for every training task, its training rows (candidate workflows). A mini-batch = T tasks x up to K
candidates each (tasks whose candidates all have the same label give no ranking signal and are skipped).

losses
  bce        pointwise BCE (same list sampler), i.e. the pointwise baseline trained/selected like the rankers
  pair       RankNet: mean softplus(-(s_i - s_j)) over within-task pairs with y_i > y_j
  lambda     LambdaRank-style: RankNet pairs weighted by |delta NDCG| of swapping i and j at the current ranking
  list       ListNet top-one: cross-entropy between softmax(s) and the label distribution y / sum(y)
  bce_list   BCE + ListNet (keeps calibrated probabilities while optimising the list)

model selection: validation NDCG@5 (per-task, among the validation candidates), patience 8.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import DEV, Predictor, set_seed


def dcg(g):
    return float(np.sum(g / np.log2(np.arange(2, len(g) + 2))))


def ranking(task, wf, y, p, seed=0):
    """Per-task ranking metrics, identical to s04_post.ranking (duplicate (task, wf) pairs are averaged)."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    df = pd.DataFrame({"task": task, "wf": wf, "y": y, "p": p})
    pair = df.groupby(["task", "wf"]).agg(y=("y", "mean"), p=("p", "mean")).reset_index()
    hit, rnd, orc, nd, auc, nd1 = [], [], [], [], [], []
    for _, g in pair.groupby("task"):
        if len(g) < 2:
            continue
        g = g.sample(frac=1.0, random_state=seed)
        top = g.sort_values("p", ascending=False, kind="stable")
        hit.append(top.y.iloc[0]); rnd.append(g.y.mean()); orc.append(g.y.max())
        if g.y.max() > 0:
            ideal = np.sort(g.y.values)[::-1][:5]
            nd.append(dcg(top.y.values[:5]) / dcg(ideal))
        yb = (g.y >= 0.5).astype(int)
        if 0 < yb.sum() < len(yb):
            auc.append(roc_auc_score(yb, g.p))
    w = df.groupby("wf").agg(y=("y", "mean"), p=("p", "mean"))
    wf_rho = spearmanr(w.y, w.p).correlation if len(w) > 2 else np.nan
    m = lambda x: float(np.mean(x)) if x else np.nan
    return {"n_rank_tasks": len(hit), "hit1": m(hit), "hit1_random": m(rnd), "hit1_oracle": m(orc),
            "ndcg5": m(nd), "task_auc": m(auc), "wf_rho": wf_rho}


def fast_ndcg5(task, y, s):
    """Vectorised mean NDCG@5 over tasks with >=1 positive (row level, used only for early stopping)."""
    o = np.lexsort((-s, task)); t, yy = task[o], y[o]
    start = np.r_[0, np.flatnonzero(np.diff(t)) + 1]
    rank = np.arange(len(t)) - np.repeat(start, np.diff(np.r_[start, len(t)]))
    disc = np.where(rank < 5, 1 / np.log2(rank + 2), 0.0)
    dcg_ = np.bincount(np.searchsorted(start, np.arange(len(t)), side="right") - 1, yy * disc)
    # ideal
    o2 = np.lexsort((-y, task)); y2 = y[o2]
    idcg = np.bincount(np.searchsorted(start, np.arange(len(t)), side="right") - 1, y2 * disc)
    ok = idcg > 0
    return float(np.mean(dcg_[ok] / idcg[ok])) if ok.any() else 0.0


def list_loss(s, y, mask, kind):
    """s, y, mask: [T, K]."""
    neg = torch.finfo(s.dtype).min / 4
    if kind in ("list", "bce_list"):
        tgt = y * mask
        tgt = tgt / tgt.sum(1, keepdim=True).clamp_min(1e-9)
        logp = F.log_softmax(s.masked_fill(~mask, neg), 1)
        return -(tgt * logp).sum(1).mean()
    pm = (y[:, :, None] > y[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    diff = s[:, :, None] - s[:, None, :]
    l = F.softplus(-diff)
    if kind == "pair":
        return (l * pm).sum() / pm.sum().clamp_min(1)
    if kind == "lambda":
        with torch.no_grad():
            sm = s.masked_fill(~mask, neg)
            rank = sm.argsort(1, descending=True).argsort(1).float()
            disc = 1.0 / torch.log2(rank + 2)
            ys = (y * mask).sort(1, descending=True).values
            idcg = (ys / torch.log2(torch.arange(ys.size(1), device=s.device).float() + 2)).sum(1, keepdim=True)
            w = (y[:, :, None] - y[:, None, :]).abs() * (disc[:, :, None] - disc[:, None, :]).abs()
            w = w / idcg.unsqueeze(-1).clamp_min(1e-9)
        return (l * w * pm).sum() / pm.sum().clamp_min(1)
    raise ValueError(kind)


def train_eval_rank(data, split, model_kind, seed, loss="list", T=32, K=32, lr=5e-4, wd=5e-4, patience=8,
                    max_steps=120, max_epochs=150):
    set_seed(seed)
    df = data.samples
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    wf_all = torch.tensor(df.wf.values, device=DEV); task_all = torch.tensor(df.task.values, device=DEV)
    y_np = df.label.values.astype(np.float32)
    model = Predictor(model_kind, data.emb.size(1)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.RandomState(seed)

    tr = idx["train"]
    g = pd.Series(tr).groupby(df.task.values[tr])
    lists = [v.values for _, v in g]
    lists = [l for l in lists if 0 < y_np[l].sum() < len(l)]  # informative tasks only
    n_rows = sum(min(len(l), K) for l in lists)
    steps = int(np.clip(n_rows // (T * K), 20, max_steps))  # epoch = 20..120 list-batches

    @torch.no_grad()
    def predict(ii):
        model.eval(); out = []
        for k in range(0, len(ii), 8192):
            b = torch.tensor(ii[k:k + 8192], device=DEV)
            out.append(model(data, wf_all[b], task_all[b]))
        return torch.cat(out).float().cpu().numpy() if out else np.zeros(0)

    best, best_state, bad = -1, None, 0
    vt, vy = df.task.values[idx["val"]], y_np[idx["val"]]
    for ep in range(max_epochs):
        model.train()
        for _ in range(steps):
            sel = rng.choice(len(lists), size=min(T, len(lists)), replace=False)
            rows = np.full((len(sel), K), -1)
            for r, li in enumerate(sel):
                l = lists[li]
                c = l if len(l) <= K else rng.choice(l, K, replace=False)
                rows[r, :len(c)] = c
            mask_np = rows >= 0
            flat = torch.tensor(rows[mask_np], device=DEV)
            logit = model(data, wf_all[flat], task_all[flat])
            s = torch.zeros(rows.shape, device=DEV); s[torch.tensor(mask_np, device=DEV)] = logit
            y = torch.tensor(np.where(mask_np, y_np[np.maximum(rows, 0)], 0), device=DEV)
            mask = torch.tensor(mask_np, device=DEV)
            if loss == "bce":
                l_ = F.binary_cross_entropy_with_logits(logit, y[mask])
            else:
                l_ = list_loss(s, y, mask, loss)
                if loss == "bce_list":
                    l_ = l_ + F.binary_cross_entropy_with_logits(logit, y[mask])
            opt.zero_grad(); l_.backward(); opt.step()
        sv = predict(idx["val"])
        score = fast_ndcg5(vt, vy, sv + 1e-6 * rng.rand(len(sv)))
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {s: predict(idx[s]) for s in ("val", "test")}, idx, ep + 1
