"""Step 1: parse FLORA-Bench jsonl -> deduplicated workflows/tasks/samples + leakage report.

Outputs (data/processed/):
  texts.json            global list of unique strings (node prompts + tasks)
  <domain>.pkl          dict(workflows=[{'nodes':[text_id..], 'edges':[[s,t]..]}], tasks=[text_id..],
                             samples=DataFrame[split, wf, task, label, src_wf_id, src_task_id, source])
  leakage.csv           per-domain leakage statistics of the official random split
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
DOMAINS = ["Coding-GD", "Coding-AF", "Math-GD", "Math-AF", "Reason-GD", "Reason-AF"]

texts, text_id = [], {}


def tid(s):
    if s not in text_id:
        text_id[s] = len(texts)
        texts.append(s)
    return text_id[s]


def process(domain):
    wf_key2idx, workflows = {}, []
    task_key2idx, tasks = {}, []
    rows = []
    files = sorted((RAW / domain).glob("*.jsonl"))
    for f in files:
        split = {"train_1": "train", "train_2": "train"}.get(f.stem, f.stem)
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                keys = sorted(r["nodes"], key=int)
                remap = {int(k): i for i, k in enumerate(keys)}
                node_ids = [tid(r["nodes"][k]) for k in keys]
                edges = sorted({(remap[int(s)], remap[int(t)]) for s, t in r["edge_index"]})
                wkey = hashlib.md5(json.dumps([node_ids, edges]).encode()).hexdigest()
                if wkey not in wf_key2idx:
                    wf_key2idx[wkey] = len(workflows)
                    workflows.append({"nodes": node_ids, "edges": [list(e) for e in edges]})
                t = tid(r["task"])
                if t not in task_key2idx:
                    task_key2idx[t] = len(tasks)
                    tasks.append(t)
                rows.append((split, wf_key2idx[wkey], task_key2idx[t], int(r["label"]),
                             r.get("workflow_id"), r.get("task_id"), r.get("source")))
    df = pd.DataFrame(rows, columns=["split", "wf", "task", "label", "src_wf_id", "src_task_id", "source"])
    with open(OUT / f"{domain}.pkl", "wb") as fh:
        pickle.dump({"workflows": workflows, "tasks": tasks, "samples": df}, fh)
    return df, workflows, tasks


def leakage(domain, df, workflows):
    tr, te = df[df.split == "train"], df[df.split == "test"]
    pair_tr = set(zip(tr.wf, tr.task))
    pair_all = df.groupby(["wf", "task"]).label.agg(["count", "nunique"])
    return {
        "domain": domain,
        "n_samples": len(df), "n_train": len(tr), "n_val": int((df.split == "val").sum()), "n_test": len(te),
        "n_workflows": df.wf.nunique(), "n_src_workflow_ids": df.src_wf_id.nunique(),
        "n_tasks": df.task.nunique(), "avg_nodes": sum(len(w["nodes"]) for w in workflows) / len(workflows),
        "n_unique_node_prompts": len({n for w in workflows for n in w["nodes"]}),
        "pos_rate": df.label.mean(),
        "test_wf_seen_in_train": te.wf.isin(set(tr.wf)).mean(),
        "test_task_seen_in_train": te.task.isin(set(tr.task)).mean(),
        "test_both_seen": (te.wf.isin(set(tr.wf)) & te.task.isin(set(tr.task))).mean(),
        "test_pair_dup_in_train": pd.Series([p in pair_tr for p in zip(te.wf, te.task)]).mean(),
        "dup_pairs_total": int((pair_all["count"] > 1).sum()),
        "dup_pairs_conflicting_label": int((pair_all["nunique"] > 1).sum()),
    }


if __name__ == "__main__":
    doms = sys.argv[1:] or DOMAINS
    stats = []
    for d in doms:
        df, wfs, _ = process(d)
        s = leakage(d, df, wfs)
        stats.append(s)
        print(json.dumps(s, default=float), flush=True)
    with open(OUT / "texts.json", "w", encoding="utf-8") as fh:
        json.dump(texts, fh)
    pd.DataFrame(stats).to_csv(ROOT / "results" / "leakage.csv", index=False)
    print("unique texts:", len(texts))
