# Lightweight graph learning for LLM multi-agent workflows — FLORA-Bench experiments

All numbers come from code in `experiments/src`, run locally on one RTX 3060 Ti (8 GB) on 2026-12-05.
Mean ± std is taken over seeds. "6-domain average" means: average the 6 domains within each seed, then take mean ± std over seeds.
Full per-domain tables: [`results/summary.md`](results/summary.md) (seeds 0-2, every model) and [`results/tables.md`](results/tables.md) (all seeds).
Raw per-run metrics: `results/post_metrics.csv`. Saved test/val logits: `results/preds/*.npz`.

## TL;DR

1. **Reproduction works.** On the official random split, GCN averages **0.781** accuracy over the 6 domains (paper: 0.7812).
2. **The random split is fully leaky.** 100% of test workflows *and* 100% of test tasks also appear in train, in every domain. In Coding-AF (45%) and Reason-AF (34%), a large share of test rows are exact (workflow, task) duplicates of train rows.
   Two simple baselines show what this split rewards:
   - A non-neural *memorisation* baseline (logistic regression on one-hot task id + workflow id) reaches 0.756.
   - A *task-only* MLP that never sees the workflow reaches 0.710. It ties every GNN on Coding-GD (0.837) and Math-GD.

   So most random-split accuracy measures task difficulty and workflow identity, not structure.
3. **Graph structure helps most on unseen workflows, but only with a direction-aware GNN.** On held-out workflows:
   - Standard GCN/GAT are **no better than the text-only MLP**. AUC: 0.762 / 0.751 vs 0.769.
   - A small **directed GNN** (separate in-/out-edge messages, mean‖max readout, no structural ids) gives:

     | Metric | Directed GNN | MLP |
     |---|---|---|
     | AUC | 0.790 ± 0.002 | 0.769 ± 0.035 |
     | Accuracy | 0.745 | 0.728 |
     | FLORA utility | **0.784 ± 0.017** | 0.700 |
     | Workflow-level Spearman | **0.635** | 0.419 |

     It beats the MLP in 14/18 (domain, seed) pairs. The largest gain is on Reason-AF (+0.075 AUC, +0.094 accuracy).
4. **On unseen tasks, nothing learns useful task × workflow interactions.** All task-aware models land at AUC 0.64–0.66. For per-task ranking, a *task-blind* workflow prior beats every GNN: memo has seen only the workflow ids, and gets per-task AUC 0.670 vs 0.630–0.656, winning 16/18 pairs vs the directed GNN.
5. **Cross-system transfer (GD↔AF) fails for every model.** AUC is 0.565–0.570, workflow ranking is at chance, and the systems share no node prompts.
6. **Calibration degrades out of distribution**, and split conformal under-covers when the calibration data come from a different distribution:

   | Split | ECE | Fitted temperature T | Conformal coverage (target 0.90) |
   |---|---|---|---|
   | Random | 0.03 | — | ≈0.90 |
   | Unseen workflows | 0.05–0.08 | — | 0.85–0.88 |
   | Unseen tasks | 0.09–0.13 | ≈4–5 (strongly over-confident) | 0.87 |
   | Cross-system | 0.16 | — | 0.78 |

   On unseen tasks, temperature scaling only partly helps (ECE 0.13 → 0.10).
7. **A pairwise ranking loss did not help.** Within-task AUC changed by −0.013 to +0.002 vs plain BCE.
8. **Cost.** Total API spend was **$0**: the `.env` endpoint serves no embedding model, so the local MiniLM was used. Embedding all 3,013 unique texts takes 23 s. One training run takes 1–20 s on the small domains and about 1–2 min on Reason-GD.

## 1. Data (FLORA-Bench) and leakage of the official split

- **Source.** Hugging Face `YuanshuoZhang/FLORA-Bench` (Apache-2.0), linked from the official repo `github.com/youngsoul0731/FLORA-Bench` (paper arXiv 2503.11301). I used the six main domains; the `ext_*` (other-LLM) folders are not used.
- **Record fields:** `label` (0/1 success with gpt-4o-mini), `nodes` (id → agent system prompt), `edge_index` (directed `[src, dst]` list), `task` (problem text), `source`, `model`, `task_id`, `workflow_id`.
- **Deduplication.** `s01_prepare.py` deduplicates workflows by content (node texts + edge set) and tasks by text.
- **Embeddings.** Every unique string (3,013 in total) is embedded once with `all-MiniLM-L6-v2` (384-d) and cached in `cache/emb_minilm.npy`.

| domain    | samples | workflows (distinct graphs) | workflow ids | tasks | avg nodes | distinct node prompts | pos. rate | test wf seen in train % | test task seen in train % | test (wf,task) pair duplicated in train % | dup. pairs | dup. pairs w/ conflicting labels |
|:----------|--------:|----:|----:|-----:|-----:|---:|------:|----:|----:|-----:|-----:|----:|
| Coding-GD |  30,683 | 1026 | 1026 |   57 | 5.96 |  5 | 0.622 | 100 | 100 |  0.3 |   52 |   1 |
| Coding-AF |   7,362 |   56 |   56 |  233 | 7.48 | 50 | 0.661 | 100 | 100 | **45.3** | 1134 | 190 |
| Math-GD   |  12,561 |  155 |  155 |   97 | 6.12 |  4 | 0.478 | 100 | 100 |  2.2 |  182 |  71 |
| Math-AF   |   4,059 |   40 |   41 |   99 | 5.50 | 53 | 0.661 | 100 | 100 |  3.9 |   99 |  13 |
| Reason-GD | 453,600 |  189 |  189 | 2400 | 6.58 |  9 | 0.608 | 100 | 100 |  0.0 |    0 |   0 |
| Reason-AF |  72,000 |   23 |   30 | 2400 | 5.87 | 25 | 0.459 | 100 | 100 | **34.1** | 9600 | 830 |

Notes:
- **The released data differ from the paper's Table 1.** Examples:
  - Coding-GD: 1,026 graphs and 57 tasks (paper: 739 and 233).
  - Math-GD: 155 graphs and 97 tasks (paper: 300 and 782).
  - Reason-AF: 30 workflow ids, but only 23 distinct graphs. Seven AF workflow ids are exact duplicates, so the same (graph, task) pair appears several times, sometimes with different labels.
- **GD (G-Designer) workflows reuse only 4–9 distinct role prompts.** They differ almost only in topology and role multiset. AF (AFlow) workflows have 25–53 distinct operator prompts.
- **Cross-system overlap.** Across GD/AF of the same category, no node prompt is shared. Tasks are shared fully for Reason, 13 for Coding and none for Math.

## 2. Setup

| Model | Description |
|---|---|
| `memo` | Logistic regression on one-hot(task id) + one-hot(workflow id). An unseen id contributes nothing, so on unseen tasks it is a pure *workflow prior* and on unseen workflows a *task prior*. |
| `task_mlp` | MLP on the task embedding only (ignores the workflow). |
| `graph_only` | Directed GNN without the task (ablation). |
| `mlp` | Text-only: node embeddings → shared layer → mean pool, concatenated with the projected task embedding → MLP head. No edges. |
| `gcn`, `gat` | Two layers of PyG GCNConv / GATConv (4 heads), hidden 512 (as in the paper), undirected edges, residuals, mean pool, same task fusion and head. |
| `dirgnn` | Directed, edge-direction-aware GNN: `h ← h + ReLU(LN(W_s h + W_in·mean_{pred} h + W_out·mean_{succ} h))`, ×2 layers. Readout = mean ‖ max. Plus learned structural ids (in-degree, out-degree, depth from root). |
| `dirgnn_nope` | `dirgnn` without the structural ids. |
| `dirgnn_t` | `dirgnn` plus task-conditioned FiLM on node features (task-aware message passing). |
| `*_rank` | Same model trained with BCE + in-batch pairwise logistic ranking loss over same-task pairs (task-grouped batches). |

- **Training.** AdamW, lr 5e-4, weight decay 5e-4, dropout 0.2, BCE. Batch 256 (or 1024 when there are ≥50k training samples). Early stopping on validation accuracy (patience 8). At most 120 mini-batches per epoch: this only affects Reason-GD, to keep its runtime manageable.
- **Splits:**
  - `random`: official files.
  - `wf`: 80/10/10 split by distinct workflow graph.
  - `task`: 80/10/10 split by task.
  - `cross`: train + validate on one system (GD or AF), test on all rows of the other system in the same category.
- **Seeds:** 3 (0–2); the main models on `wf` also have seeds 3–4 (see `tables.md`). Every comparison below uses the same seeds for all models.

**Metrics:**

| Group | Metric | Definition |
|---|---|---|
| Prediction | accuracy (threshold 0.5), ROC-AUC | standard |
| Prediction | FLORA utility | Mean over k = 1..N of top-k overlap between workflows ranked by mean predicted vs. mean true success on the test set (as in the GLOW code). Ties are broken at random, averaged over 20 draws. |
| Prediction | `wf_rho` | Spearman of the same per-workflow scores |
| Per-task ranking | `hit1` | success of the top-scored candidate |
| Per-task ranking | random / oracle hit@1 | baselines for `hit1` |
| Per-task ranking | NDCG@5 | binary gains |
| Per-task ranking | within-task AUC | AUC computed within each task |
| Calibration | ECE | 15 bins |
| Calibration | temperature scaling | fitted on validation |
| Calibration | split-conformal (α = 0.1) | score 1 − p(y), calibrated on validation; reports coverage and mean set size |

## 3. Results

### 3.1 Random split (reproduction), 6-domain average

| model    | acc         | auc         | utility     |
|:---------|:------------|:------------|:------------|
| memo (id lookup)  | 0.756 | 0.814 | 0.704 |
| task_mlp (no workflow) | 0.710±0.001 | 0.737±0.005 | 0.600±0.003 |
| mlp (text only) | 0.768±0.001 | 0.830±0.001 | 0.694±0.007 |
| gcn      | **0.781±0.007** | 0.840±0.009 | 0.701±0.003 |
| gat      | 0.780±0.008 | **0.843±0.008** | 0.708±0.005 |
| dirgnn   | 0.769±0.003 | 0.830±0.003 | **0.720±0.003** |
| *paper (avg of 5 GNNs)* | *0.7812* | – | *0.7227* |

Per domain (accuracy): GCN gets 0.841 / 0.838 / 0.784 / 0.628 / 0.863 / 0.730 (Coding-AF, Coding-GD, Math-AF, Math-GD, Reason-AF, Reason-GD). This matches the paper's per-domain numbers closely.
- **GCN − MLP = +0.012 accuracy (wins 15/18).** The gain comes from the AF domains. On Coding-GD every model, including the task-only one, gets exactly 0.837–0.838.

### 3.2 Leak-free splits — prediction (6-domain average, seeds 0–2)

| model | unseen-wf acc | unseen-wf AUC | unseen-wf utility | unseen-wf wf-ρ | unseen-task acc | unseen-task AUC | unseen-task utility | cross acc | cross AUC |
|:--|--|--|--|--|--|--|--|--|--|
| memo        | 0.708±0.005 | 0.753±0.015 | 0.604±0.010 | 0.20 | 0.638±0.015 | 0.632±0.008 | **0.666±0.021** | 0.492 | 0.500 |
| task_mlp    | 0.693±0.012 | 0.746±0.012 | 0.605±0.010 | 0.24 | 0.609±0.012 | 0.557±0.025 | 0.535±0.011 | 0.558 | 0.566 |
| graph_only  | 0.631±0.016 | 0.564±0.021 | 0.686±0.038 | 0.36 | 0.637±0.020 | 0.632±0.011 | 0.647±0.022 | – | – |
| mlp         | 0.728±0.019 | 0.769±0.035 | 0.700±0.037 | 0.42 | 0.641±0.012 | 0.639±0.021 | 0.631±0.028 | 0.561 | 0.568 |
| gcn         | 0.721±0.019 | 0.762±0.023 | 0.691±0.046 | 0.43 | 0.646±0.015 | 0.639±0.021 | 0.644±0.031 | 0.564 | 0.565 |
| gat         | 0.732±0.018 | 0.751±0.039 | 0.691±0.034 | 0.42 | 0.646±0.009 | 0.639±0.017 | 0.649±0.025 | **0.570** | **0.570** |
| dirgnn      | 0.737±0.015 | 0.784±0.009 | 0.698±0.018 | 0.47 | 0.647±0.014 | 0.644±0.025 | 0.644±0.020 | 0.558 | 0.567 |
| **dirgnn_nope** | **0.745±0.016** | **0.790±0.002** | **0.784±0.017** | **0.64** | 0.645±0.017 | 0.653±0.022 | 0.659±0.028 | – | – |
| dirgnn_t (task FiLM) | 0.738±0.015 | 0.789±0.012 | 0.698±0.035 | 0.48 | 0.649±0.018 | 0.651±0.019 | 0.641±0.022 | – | – |
| dirgnn_rank | 0.726±0.021 | 0.775±0.020 | 0.712±0.026 | 0.53 | **0.658±0.010** | 0.661±0.015 | 0.630±0.026 | – | – |
| gat_rank    | 0.725±0.009 | 0.772±0.020 | 0.687±0.029 | 0.45 | 0.653±0.014 | **0.663±0.023** | 0.646±0.028 | – | – |

Paired differences (same split and seed; from `summary.md`):

| Comparison | Split | Mean Δ | Wins | Per-domain detail |
|---|---|---|---|---|
| dirgnn_nope − mlp, AUC | unseen-wf | **+0.022** | 14/18 | Reason-AF +0.075, Math-AF +0.042, Coding-GD +0.015, Coding-AF −0.012 |
| gcn − mlp, AUC | unseen-wf | −0.007 | 10/18 | |
| gat − mlp, AUC | unseen-wf | −0.017 | 7/18 | |
| dirgnn − mlp, AUC | unseen-task | +0.005 | 8/18 | |
| gcn − mlp, AUC | unseen-task | +0.000 | 8/18 | |
| dirgnn_nope − dirgnn, AUC | unseen-wf | +0.006 | 13/18 | Structural ids mostly hurt; the exception is Reason-AF (−0.059). |

- **Variance is high.** Per-domain std on the AF domains is large: there are only 23–56 graphs, so a test fold holds 2–6 graphs. Treat the AF per-domain numbers as indicative.
- **Math-GD on unseen tasks.** Every task-aware model scores AUC < 0.5 (0.41–0.46). The learned task-difficulty signal does not transfer across MATH problems and even inverts.

### 3.3 Ranking candidate workflows per task (seeds 0–2, 6-domain average)

| model | random hit@1 | unseen-wf hit@1 | unseen-wf NDCG@5 | unseen-wf task-AUC | unseen-task hit@1 | unseen-task NDCG@5 | unseen-task task-AUC | cross hit@1 | cross task-AUC |
|:--|--|--|--|--|--|--|--|--|--|
| *random choice* | 0.572 | 0.549 | – | 0.5 | 0.566 | – | 0.5 | 0.574 | 0.5 |
| *oracle* | 0.900 | 0.887 | 1 | 1 | 0.932 | 1 | 1 | 0.956 | 1 |
| memo / workflow prior | 0.668 | 0.553 | 0.742 | 0.500 | 0.716 | **0.768** | **0.670** | 0.578 | 0.500 |
| graph_only | – | 0.651 | 0.788 | 0.636 | **0.732** | 0.767 | 0.656 | – | – |
| mlp | 0.673 | 0.641 | 0.782 | 0.619 | 0.713 | 0.744 | 0.630 | **0.633** | 0.500 |
| gcn | **0.706** | 0.638 | 0.784 | 0.617 | 0.687 | 0.739 | 0.638 | 0.605 | 0.500 |
| gat | 0.695 | 0.634 | 0.788 | 0.628 | 0.688 | 0.730 | 0.636 | 0.612 | 0.494 |
| dirgnn | 0.662 | 0.632 | 0.789 | 0.625 | 0.699 | 0.738 | 0.642 | 0.585 | 0.510 |
| **dirgnn_nope** | – | **0.672** | **0.814** | **0.668** | 0.715 | 0.746 | 0.656 | – | – |
| dirgnn_rank | – | 0.624 | 0.781 | 0.612 | 0.706 | 0.747 | 0.636 | – | – |
| gat_rank | – | 0.637 | 0.788 | 0.641 | 0.707 | 0.767 | 0.646 | – | – |

Per-task selection gains over random choice are modest (+0.06 to +0.17 hit@1) and far below the oracle (0.89–0.96).
- **New workflows for a known task:** the directed GNN without structural ids ranks best.
- **New tasks, known workflows:** a task-blind workflow prior (memo / graph_only) is as good as or better than any task-conditioned model.
- **Ranking loss:** the pairwise loss did not improve within-task ranking (dirgnn_rank − dirgnn task-AUC: −0.013 on unseen-wf, −0.005 on unseen-task).

### 3.4 Calibration and conformal prediction (seeds 0–2, 6-domain average)

| split | model | ECE | fitted T | ECE after TS | conformal coverage (target 0.90) | mean set size |
|:--|:--|--|--|--|--|--|
| random | gcn | 0.027 | 1.09 | 0.028 | 0.896 | 1.29 |
| unseen-wf | mlp | 0.070 | 1.14 | 0.072 | 0.859 | 1.34 |
| unseen-wf | gcn | 0.072 | 1.13 | 0.073 | 0.850 | 1.33 |
| unseen-wf | dirgnn_nope | 0.055 | 1.07 | 0.062 | 0.858 | 1.29 |
| unseen-wf | dirgnn_t | 0.050 | 1.13 | 0.051 | 0.872 | 1.34 |
| unseen-task | mlp | 0.129 | 5.3 | 0.099 | 0.865 | 1.52 |
| unseen-task | gcn | 0.128 | 5.2 | 0.104 | 0.868 | 1.54 |
| unseen-task | dirgnn | 0.095 | 4.7 | 0.089 | 0.879 | 1.55 |
| unseen-task | memo | 0.062 | 3.3 | 0.051 | 0.902 | 1.62 |
| cross | gcn | 0.160 | 1.09 | 0.154 | 0.791 | 1.48 |
| cross | dirgnn | 0.157 | 1.03 | 0.153 | 0.784 | 1.48 |

- **Validation fold is OOD for test.** On the `wf` and `task` splits, the validation fold also holds unseen workflows/tasks, but different ones from test. That is why temperature scaling only partly fixes ECE and conformal coverage falls 2–5 points short.
- **Cross-system.** Validation comes from the source system. The fitted T ≈ 1 does nothing, and coverage drops to about 0.78: exchangeability is violated.
- **Mean set size is 1.3–1.6.** Many test points get the uninformative {0,1} set, i.e. the predictors are genuinely uncertain.

### 3.5 Runtime and cost

- **Embeddings:** 23 s for all 3,013 unique texts (GPU, MiniLM). Data preparation: 20 s.
- **Training time per run (random split, seconds; Reason-GD capped at 120 steps/epoch):**

  | model | Coding-AF | Coding-GD | Math-AF | Math-GD | Reason-AF | Reason-GD |
  |---|---|---|---|---|---|---|
  | mlp | 2 | 6 | 2 | 2 | 16 | 32 |
  | gcn | 5 | 11 | 4 | 3 | 37 | ~100* |
  | gat | 5 | 15 | 4 | 4 | 45 | 122 |
  | dirgnn | 5 | 17 | 3 | 4 | 59 | 107 |

  \*The 698 s mean in `summary.md` includes one run slowed down by GPU contention.
- **Whole pipeline:** about 720 training runs, roughly 6 h of wall time. That includes time lost when I ran two jobs in parallel on the 8 GB GPU.
- **API spend: $0.** The OpenAI-compatible endpoint in `../.env` lists only chat/image models (no `text-embedding-*`; it returns 404). The key is only read via python-dotenv inside `s02_embed.py` and never printed or written anywhere. `.env` is in `experiments/.gitignore`.

## 4. Key findings: does graph structure help beyond text?

- **On the paper's random split: barely, and the comparison is not very meaningful.**
  - GNNs beat a text-only MLP by about +1 accuracy point.
  - An id-lookup table already gets within 2.5 points of the GNNs.
  - A model that ignores the workflow ties them on two domains.
  - Every test workflow and task (and in AF up to 45% of exact pairs) is seen in training.
- **On unseen workflows: yes, but not with standard GCN/GAT.**
  - Undirected GCN/GAT are not better than the MLP.
  - Treating edges as directed data flow (separate predecessor/successor messages, mean‖max readout) gives the only consistent gain: AUC +0.022, utility +0.08, workflow-level Spearman +0.22.
  - The gain is largest on Reason-AF, Math-AF and Coding-GD (the latter's graphs differ mostly in topology).
  - Learned degree/depth ids overfit and should be dropped.
- **On unseen tasks: no.** Neither GNNs nor task-conditioned message passing (FiLM) learn task × workflow interactions that transfer. A workflow-only prior is the best per-task selector.
- **Across systems (G-Designer ↔ AFlow): no model transfers.** Node prompts are disjoint, so the text-encoded graph does not generalise across workflow generators.
- **Reliability:**
  - Every model is well calibrated in distribution (ECE ≈ 0.03).
  - On unseen tasks they are strongly over-confident (optimal T ≈ 4–5).
  - Split conformal needs in-distribution calibration data to keep its guarantee.

## 5. Limitations and caveats

- **AF domains are small.** They have 23–56 graphs, so unseen-workflow test folds contain few graphs and the per-domain std is large. More seeds or grouped cross-validation would tighten the conclusions.
- **Hyperparameters were not tuned per model.** All models share one configuration (lr 5e-4, hidden 512, 2 layers), with early stopping on validation accuracy.
- **Reason-GD differs from the paper's 200 full epochs.** Its epochs are capped at 120 random mini-batches. Results are still close to the paper.
- **Only one text encoder was tested.** MiniLM truncates long prompts at 256 word-pieces. The planned comparison against OpenAI embeddings was not possible with the provided endpoint.
- **Utility definition.** The paper does not state k. I used the GLOW-code definition (average precision@k over all k). Absolute utility values are therefore not directly comparable to the paper.
- **Duplicate pairs with conflicting labels** were kept as-is, matching the release. They put a ceiling on achievable accuracy in Coding-AF and Reason-AF.

## 6. Reproduce

```bash
cd experiments
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
# data: download the 6 domain folders of hf.co/datasets/YuanshuoZhang/FLORA-Bench into data/raw/<Domain>/
cd src
python s01_prepare.py            # dedup + leakage report  -> results/leakage.csv
python s02_embed.py minilm       # cached embeddings       -> cache/emb_minilm.npy
bash ../run_main.sh              # random / wf / task / cross grid (s03_run.py), resumable
bash ../run_ablate.sh            # graph_only, dirgnn_nope, dirgnn_t, *_rank on wf/task
python s04_post.py               # all metrics, ranking, calibration, conformal -> results/post_metrics.csv
python s05_tables.py             # full tables -> results/tables.md
python s06_summary.py            # compact tables -> results/summary.md
```

All seeds are fixed. `s03_run.py` skips runs whose prediction file already exists.

## 7. Follow-up (2026-12-07): robustness of the unseen-workflow result, edge-direction ablation, ranking as the main task

All numbers in this section come from `src/s07_run.py`, `src/rank.py` and `src/s08_stats.py`, run on one RTX 5090 (2,040 runs, about 75 min of wall time with 18 jobs sharing the GPU).
Full tables, including every per-domain number: [`results/v2/stats.md`](results/v2/stats.md). Raw per-run metrics: `results/v2/metrics_all.csv`. Predictions: `results/v2/preds/`.
Sections 1–6 above are unchanged; this section uses a new, stricter protocol, so its numbers are not identical to §3.

### 7.1 Protocol

- **10-fold grouped cross-validation instead of 3–5 random splits.**
  - `wfcv`: the distinct workflow graphs of each domain are split into 10 folds. Fold *f* is the test set, fold *f*+1 is the validation set, and the other 8 folds are used for training. Every workflow is tested exactly once.
  - `taskcv`: the same, with folds over tasks.
  - All models see identical folds, so every comparison is paired by (domain, fold): 60 pairs.
- **Statistics.**
  - "6-domain average": average the 6 domains within each fold, then take the mean over the 10 folds.
  - 95% CI and p-value: **corrected resampled t-test** (Nadeau & Bengio 2003). It inflates the variance by (1/10 + n_test/n_train) because the training sets of different folds overlap. It is deliberately conservative.
  - Also reported: Wilcoxon signed-rank over the 60 (domain, fold) differences, the number of wins, and a Holm correction within each table.
- **Models.** `dg_both` is the same architecture as `dirgnn_nope` (§2): separate predecessor/successor weights, no structural ids, mean‖max readout. Training settings are as in §2.

### 7.2 Item 1 — is the directed-GNN gain on unseen workflows real?

**6-domain average, `wfcv`** (mean ± 95% CI half-width):

| model | AUC | acc | utility | wf-ρ | hit@1 | NDCG@5 | within-task AUC |
|---|---|---|---|---|---|---|---|
| memo | 0.761 ± 0.027 | 0.707 ± 0.018 | 0.614 ± 0.032 | 0.31 | 0.578 | 0.751 | 0.500 |
| task_mlp | 0.754 ± 0.026 | 0.694 ± 0.020 | 0.614 ± 0.027 | 0.31 | 0.577 | 0.751 | 0.500 |
| mlp (text only) | 0.773 ± 0.027 | 0.720 ± 0.028 | 0.710 ± 0.041 | 0.42 | 0.597 | 0.769 | 0.564 |
| gcn | 0.777 ± 0.027 | 0.723 ± 0.027 | 0.697 ± 0.053 | 0.35 | 0.601 | 0.767 | 0.558 |
| gat | 0.784 ± 0.028 | 0.731 ± 0.025 | 0.699 ± 0.048 | 0.38 | 0.614 | 0.773 | 0.585 |
| **dg_both** (directed) | **0.795 ± 0.030** | **0.739 ± 0.036** | **0.737 ± 0.058** | **0.55** | **0.646** | **0.800** | **0.639** |

**Paired differences vs. the text-only MLP:**

| comparison | metric | Δ | 95% CI | p (corr. t) | p Holm | p Wilcoxon | wins |
|---|---|---|---|---|---|---|---|
| dg_both − mlp | AUC | **+0.022** | [+0.003, +0.041] | 0.025 | 0.10 | <0.001 | 49/60 |
| dg_both − mlp | acc | +0.019 | [+0.002, +0.037] | 0.036 | 0.14 | <0.001 | 44/60 |
| dg_both − mlp | wf-ρ | +0.127 | [−0.041, +0.296] | 0.12 | 0.36 | 0.002 | 38/53 |
| dg_both − mlp | utility | +0.027 | [−0.033, +0.087] | 0.34 | 1 | 0.010 | 37/60 |
| gcn − mlp | AUC | +0.005 | [−0.005, +0.015] | 0.29 | 0.36 | 0.97 | 29/60 |
| gat − mlp | AUC | +0.012 | [−0.004, +0.027] | 0.12 | 0.36 | 0.070 | 33/60 |
| dg_both − gcn | AUC | +0.018 | [+0.005, +0.030] | 0.012 | 0.06 | <0.001 | 49/60 |

Per-domain AUC gain of dg_both over mlp (* = corrected-t p < 0.05):

| Coding-GD | Coding-AF | Math-GD | Math-AF | Reason-GD | Reason-AF |
|---|---|---|---|---|---|
| +0.017* | +0.042 | +0.003 | +0.014 | +0.004* | +0.054 |

What this shows:
- **The gain replicates under 10-fold CV:** +0.022 AUC, the same size as in §3.2.
  - It is positive in all 6 domains and in 49 of 60 (domain, fold) pairs. The Wilcoxon test is clearly significant (p < 0.001).
  - The conservative corrected t-test gives p = 0.025 before and p = 0.10 after Holm correction. So the effect is consistent, but small relative to the fold-to-fold variance.
- **Where the gain is significant.** It is individually significant on the two large GD domains (Coding-GD, Reason-GD). It is largest but noisy on the small AF domains: there are only 2–6 test graphs per fold.
- **Standard GCN/GAT do not beat the text-only MLP** (p = 0.29 and 0.12), confirming §3.2.
- **Ranking and utility.** Workflow-level Spearman and utility improve on average (+0.13 and +0.03), but with wide CIs. The utility gain comes mainly from Reason-GD (+0.107*), and Reason-AF goes the other way (−0.10).

### 7.3 Item 1 — edge-direction ablation

All variants share dg_both's layers, readout and head; only the message passing changes:

| variant | messages |
|---|---|
| `dg_both` | from predecessors and from successors, separate weights (direction-aware) |
| `dg_fwd` | from predecessors only |
| `dg_rev` | from successors only |
| `dg_undir` | from both, **one tied weight**: direction-blind, same parameter count as a GCN-style layer |
| `dg_flip` | like dg_both, but every edge's orientation is randomised (p = 0.5, fixed per edge): the graph is kept, the direction is scrambled |
| `dg_noedge` | no messages: same depth, readout and parameters, but no graph |

| variant | AUC | wf-ρ | Δ AUC vs dg_both (95% CI) | p Holm | Wilcoxon p | Δ AUC vs mlp | wins vs mlp |
|---|---|---|---|---|---|---|---|
| dg_both | **0.795** | **0.55** | – | – | – | +0.022 | 49/60 |
| dg_rev | 0.793 | 0.51 | −0.002 [−0.014, +0.010] | 1 | 0.025 | +0.020 | 45/60 |
| dg_undir | 0.790 | 0.46 | −0.005 [−0.019, +0.009] | 1 | 0.002 | +0.017 | 36/60 |
| dg_fwd | 0.784 | 0.47 | −0.011 [−0.028, +0.006] | 1 | 0.31 | +0.012 | 42/60 |
| dg_noedge | 0.774 | 0.37 | **−0.021** [−0.037, −0.006] | 0.11 | <0.001 | +0.001 | 29/60 |
| dg_flip | 0.769 | 0.34 | **−0.026** [−0.041, −0.011] | **0.031** | <0.001 | −0.004 | 30/60 |

What this shows:
- **The gain comes from the graph, not from the extra layers or the mean‖max readout.** With the same architecture but no edges (`dg_noedge`), the model is exactly at MLP level (+0.001 AUC).
- **Scrambling the edge orientations removes the whole gain.** `dg_flip` scores −0.026 AUC and −0.21 wf-ρ vs dg_both (significant after Holm correction) and is no better than the MLP. So the model is reading real data-flow structure, and a wrong direction is worse than no direction: `dg_flip` is below `dg_undir`.
- **How much the true direction adds on top of the undirected graph is small.**
  - The direction-blind tied-weight variant `dg_undir` keeps most of the gain (+0.017 vs mlp). dg_both beats it by only +0.005 AUC.
  - That margin is consistent (43/60 wins, Wilcoxon p = 0.002) but not significant under the conservative t-test.
  - It is concentrated in Coding-GD (+0.017 AUC*, +0.08 wf-ρ*) and in Reason-GD's workflow ranking (+0.23 wf-ρ*). These are the domains whose graphs differ mostly in topology.
  - Using both directions beats either one alone. Successor messages (`dg_rev`) carry more than predecessor messages (`dg_fwd`).
- **Updated claim for the paper:** *on unseen workflows, the gain over text comes from message passing over the true workflow graph. Treating the two edge directions separately adds a small, consistent extra gain, mostly on G-Designer domains. Randomly oriented edges destroy it.* "The gain comes entirely from direction" would overstate the evidence.
- **Why GCN still loses while `dg_undir` wins.** Both use undirected edges. `dg_undir` differs in its residual self-weight + LayerNorm update and its mean‖max readout. That combination is what lets undirected structure help; `dg_noedge` shows the readout alone does not.

### 7.4 Item 3 — training for per-task ranking

**Setup:**
- **Ranking losses.** Each mini-batch has 32 training tasks × up to 32 of their candidate workflows. Tasks whose candidates all share one label are skipped. Early stopping uses validation NDCG@5, computed per task over the validation candidates. Losses:
  - `pair`: RankNet
  - `lambda`: LambdaRank, i.e. RankNet weighted by |ΔNDCG|
  - `list`: ListNet top-one, cross-entropy against y / Σy
  - `bce_list`: BCE + ListNet
- **Two pointwise baselines.**
  - `@bce` uses the same list sampler and NDCG early stopping, so it isolates the loss.
  - The plain `mlp` / `dg_both` rows use the §2 pointwise protocol.
- **Evaluation.** Same per-task metrics as §3.3, among each test task's test candidates.

**Unseen workflows (`wfcv`)**: rank new workflows for known tasks.

Baselines: random hit@1 = 0.563, oracle = 0.875.

| | hit@1 | NDCG@5 | within-task AUC | global AUC |
|---|---|---|---|---|
| memo (task prior only) | 0.578 | 0.751 | 0.500 | 0.761 |
| mlp, pointwise | 0.597 | 0.769 | 0.564 | 0.773 |
| mlp@pair | 0.612 | 0.777 | 0.581 | 0.575 |
| mlp@lambda | 0.606 | 0.774 | 0.565 | 0.544 |
| mlp@list | 0.624 | 0.783 | 0.598 | 0.579 |
| **dg_both, pointwise** | **0.646** | **0.800** | **0.639** | **0.795** |
| dg_both@bce | 0.621 | 0.783 | 0.607 | 0.697 |
| dg_both@pair | 0.641 | 0.796 | 0.629 | 0.599 |
| dg_both@lambda | 0.636 | 0.791 | 0.620 | 0.579 |
| dg_both@list | 0.640 | 0.794 | 0.633 | 0.613 |
| dg_both@bce_list | **0.646** | **0.801** | **0.639** | 0.729 |

**Unseen tasks (`taskcv`)**: rank known workflows for a new task.

Baselines: random hit@1 = 0.573, oracle = 0.956.

| | hit@1 | NDCG@5 | within-task AUC |
|---|---|---|---|
| **memo (workflow prior, task-blind)** | **0.727** | **0.743** | **0.664** |
| mlp, pointwise | 0.697 | 0.721 | 0.630 |
| mlp@pair / @lambda / @list | 0.698 / 0.692 / 0.682 | 0.721 / 0.717 / 0.721 | 0.628 / 0.618 / 0.629 |
| dg_both, pointwise | 0.672 | 0.723 | 0.645 |
| dg_both@pair / @lambda / @list / @bce_list | 0.694 / 0.693 / 0.684 / 0.697 | 0.732 / 0.724 / 0.707 / 0.721 | 0.655 / 0.647 / 0.642 / 0.644 |

**Key paired tests (hit@1):**

| comparison | split | Δ | 95% CI | p (corr. t) | Wilcoxon p | wins |
|---|---|---|---|---|---|---|
| dg_both@list − dg_both (pointwise) | wf | −0.006 | [−0.036, +0.024] | 0.68 | 0.027 | 13/60 |
| dg_both@bce_list − dg_both | wf | +0.000 | [−0.030, +0.031] | 0.98 | 0.58 | 25/60 |
| dg_both@pair − dg_both@bce (same sampler) | wf | +0.020 | [−0.009, +0.049] | 0.15 | 0.008 | 30/60 |
| mlp@list − mlp | wf | +0.027 | [−0.023, +0.078] | 0.25 | 0.024 | 35/60 |
| dg_both − memo | wf | **+0.068** | [+0.019, +0.118] | 0.012 | <0.001 | 43/60 |
| dg_both@bce_list − dg_both | task | +0.025 | [−0.019, +0.068] | 0.23 | 0.077 | 22/60 |
| dg_both − memo | task | **−0.055** | [−0.099, −0.011] | 0.020 | <0.001 | 4/60 |


What this shows:
- **Training directly for ranking does not beat the best pointwise model.** On unseen workflows, the pointwise directed GNN already reaches hit@1 0.646 and NDCG@5 0.800. No ranking loss improves on it: the best, BCE+ListNet, ties it exactly. Within-task AUC is also unchanged (0.639).
- **Ranking losses do help relative to pointwise BCE under the same list sampler** (+0.015 to +0.025 hit@1, Wilcoxon p ≈ 0.01). But that sampler/selection protocol itself costs about 0.025 hit@1 vs. the plain pointwise protocol (`dg_both@bce − dg_both` = −0.025, p = 0.035). In net terms they only recover what the protocol lost.
- **For the weaker text-only MLP, ListNet gives the largest gain** (+0.027 hit@1, +0.034 within-task AUC; Wilcoxon p ≈ 0.02, corrected t n.s.). It still stays well below the directed GNN.
- **Graph structure matters more for ranking than the loss does.** On unseen workflows, dg_both beats the MLP and the task prior by +0.05 / +0.07 hit@1. Changing the loss moves hit@1 by at most ±0.03.
- **On unseen tasks, the task-blind workflow prior (memo) is still the best per-task selector.** It beats the pointwise directed GNN by 0.055 hit@1; the GNN wins only 4 of 60 pairs. Ranking losses close about half of that gap (dg_both@bce_list 0.697, @pair 0.694), but none reaches memo's 0.727. This agrees with §3.3: no model learns task × workflow interactions that transfer to new tasks, so a ranking objective has little task-specific signal to exploit.
- **Cost of pure ranking losses:** they are shift-invariant within a task, so their scores lose global calibration. Global AUC falls from 0.80 to about 0.58–0.61. Use BCE+ListNet if one model must both rank and give probabilities.
- **The gap to the oracle is still large:** 0.65 vs 0.875 on unseen workflows, and 0.73 vs 0.956 on unseen tasks.

### 7.5 Takeaways for the report

1. **Main claim, now with proper statistics.** A directed message-passing GNN improves over a text-only MLP on unseen workflows:
   - AUC +0.022, 95% CI [+0.003, +0.041]
   - 49/60 paired wins, Wilcoxon p < 0.001
   - positive in all 6 domains

   GCN/GAT do not.
2. **The improvement needs the true workflow graph.** Removing the edges or randomising their orientation erases it. Modelling the two directions separately adds a small, consistent extra gain on top of a direction-blind variant, mainly on G-Designer domains.
3. **Ranking losses (RankNet, LambdaRank, ListNet) are not a better route to per-task workflow selection** than a good pointwise model. Architecture choice (directed GNN vs text MLP) matters more than the loss. For new tasks, the workflow prior remains the strongest selector.

### 7.6 Reproduce

```bash
cd experiments/src
bash ../run_v2.sh        # 10-fold wfcv/taskcv grid: item 1 models + item 3 losses -> results/v2/preds, metrics__*.csv
python s08_stats.py      # CIs, paired tests, Holm -> results/v2/stats.md, metrics_all.csv
```

- **Server environment.** Python 3.12, torch 2.14 + CUDA 13.2, torch-geometric 2.8, pyarrow. Only `data/processed/*.pkl` and `cache/emb_minilm.npy` are needed; the raw data are not.
- **Code changes.** `common.py` only gained new options: the `wfcv`/`taskcv` splits, the `dg_*` models, and a fixed random-flip copy of the edges. Every existing model and split behaves exactly as before.

## 8. Follow-up (2026-12-08): unseen-task generalisation and calibration under shift

All numbers in this section come from `src/s09_embed.py`, `src/s10_v3_run.py` and `src/s11_v3_post.py`, run on the RTX 5090 (2,430 training runs). The protocol is the one from §7.1: 10-fold grouped CV with the same folds, corrected resampled t-test with Holm correction, and Wilcoxon over the 60 (domain, fold) pairs.
Full tables, including every per-domain number: [`results/v3/stats.md`](results/v3/stats.md). Per-run rows: `results/v3/item2_rows.csv`, `results/v3/item4_rows.csv`, `results/v3/metrics__*.csv`. Sections 1–7 are unchanged.
The v3 rerun of `dg_both` with MiniLM gives the same numbers as v2 (unseen-workflow AUC 0.795), so v2 and v3 rows are comparable.

### 8.1 Item 2 — can new tasks be handled better?

**What was tried:**

- **Stronger frozen text encoders**, all run locally:
  - `bge` = BAAI/bge-large-en-v1.5
  - `e5` = intfloat/e5-large-v2
  - `gte` = thenlper/gte-large
  - `qwen3` = Qwen/Qwen3-Embedding-0.6B, with a 1,024-token window

  The first three are 1,024-d with a 512-token window; only 14–15 of the 3,013 texts are truncated. Each encoder replaces MiniLM for `task_mlp`, `mlp` and `dg_both`.
- **Task-side kNN features.** These are built only from training tasks; the validation fold chooses *k* and the shrinkage.
  - `diff`: estimated task difficulty, i.e. the similarity-weighted pass rate of the *k* nearest training tasks.
  - `cf`: kNN workflow affinity, i.e. how much better than average workflow *w* did on the neighbouring tasks, shrunk towards *w*'s global average.
- **Combining the workflow prior with the models.** Logistic regression on the validation fold, which holds unseen tasks disjoint from test. Combiners:
  - `prior+diff` = memo + diff
  - `knn` = memo + diff + cf
  - `prior+gnn` = memo + GNN logit
  - `stack` = memo + diff + cf + GNN logit

**Results.** 6-domain average on unseen tasks (`taskcv`), mean ± 95% CI:

| model | global AUC | ECE | hit@1 | NDCG@5 | within-task AUC |
|---|---|---|---|---|---|
| *random / oracle hit@1* | | | *0.573 / 0.956* | | |
| **memo (workflow prior)** | 0.632 ± 0.012 | **0.060** | **0.727 ± 0.042** | **0.743** | **0.664** |
| dg_both, MiniLM | 0.649 ± 0.036 | 0.098 | 0.676 | 0.723 | 0.645 |
| dg_both, best encoder (gte) | 0.664 ± 0.047 | 0.086 | 0.689 | 0.721 | 0.645 |
| dg_both, qwen3 | 0.654 | 0.093 | 0.697 | 0.726 | 0.648 |
| cf only (kNN affinity, gte) | 0.639 | 0.089 | **0.734** | **0.752** | **0.666** |
| prior+diff (bge) | 0.669 ± 0.042 | 0.087 | 0.715 | 0.735 | 0.661 |
| knn = prior+diff+cf (bge) | 0.669 ± 0.040 | 0.086 | 0.714 | 0.729 | 0.656 |
| prior+gnn (dg_both, qwen3) | 0.669 ± 0.040 | 0.074 | 0.708 | 0.738 | 0.662 |
| stack (dg_both gte + kNN + prior) | **0.669 ± 0.040** | 0.090 | 0.713 | 0.735 | 0.656 |

Per-domain global AUC:

| | Coding-AF | Coding-GD | Math-AF | Math-GD | Reason-AF | Reason-GD |
|---|---|---|---|---|---|---|
| memo | 0.812 | 0.506 | 0.689 | 0.517 | 0.740 | 0.525 |
| dg_both, MiniLM | 0.787 | 0.708 | 0.666 | 0.465 | 0.728 | 0.541 |
| knn (bge) | 0.809 | 0.691 | 0.697 | 0.500 | 0.744 | 0.571 |
| stack (dg_both gte) | 0.805 | 0.696 | 0.695 | 0.502 | 0.748 | 0.570 |

**Key paired tests** (Δ, 95% CI, corrected-t p, Wilcoxon p, pairs where the first model is better). None survives Holm correction within its table.

| comparison | metric | Δ | 95% CI | p | Wilcoxon | better |
|---|---|---|---|---|---|---|
| dg_both gte − dg_both MiniLM | AUC | +0.015 | [−0.012, +0.042] | 0.24 | 0.004 | 41/60 |
| dg_both qwen3 − dg_both MiniLM | hit@1 | +0.021 | [−0.032, +0.074] | 0.39 | 0.13 | 19/60 |
| dg_both (any encoder) − MiniLM | within-task AUC | 0.000 to +0.004 | | ≥0.48 | | |
| mlp e5 / gte − mlp MiniLM | within-task AUC | −0.015 / −0.012 | | 0.006 / 0.008 | | |
| prior+diff bge − memo | AUC | +0.037 | [−0.005, +0.078] | 0.078 | 0.007 | 41/60 |
| stack (dg_both gte) − memo | AUC | +0.037 | [−0.005, +0.079] | 0.075 | 0.021 | 40/60 |
| prior+gnn (dg_both qwen3) − memo | AUC | +0.037 | [−0.002, +0.076] | 0.061 | 0.002 | 40/60 |
| stack (dg_both MiniLM) − dg_both MiniLM | hit@1 | +0.025 | [−0.011, +0.060] | 0.15 | 0.016 | 21/60 |
| best combiner − memo | hit@1 | −0.011 to −0.028 | | ≥0.12 | | ≤16/60 |

What this shows:

- **A bigger frozen encoder does not fix unseen tasks.**
  - With the directed GNN, the 335M–600M encoders raise global AUC by only +0.005 to +0.015 over MiniLM (0.649 → at most 0.664). They lift hit@1 by +0.01 to +0.02. Within-task AUC does not move (0.645–0.648).
  - None of these changes is significant under the corrected t-test.
  - For the text-only MLP, the larger encoders even slightly *hurt* within-task ranking.
  - The bottleneck is not the quality of the task text representation. Even the best models have no task × workflow signal that transfers to new tasks.
- **Task difficulty is the transferable signal, and it helps global AUC.**
  - Adding the kNN difficulty estimate to the workflow prior raises global AUC from 0.632 to **0.669** (+0.037, Wilcoxon p = 0.007, 41/60). That is above every single model (best: 0.664).
  - Almost all of it comes from Coding-GD, where AUC goes from 0.51 to 0.69. Coding-GD has only 57 tasks, so task difficulty dominates there.
  - Smaller gains appear on Reason-GD (+0.046) and none on Math-GD (≈0.50). On MATH, similar problems do not have similar difficulty for these workflows.
  - Adding the GNN on top (`stack`) gives the same AUC, 0.669. So the GNN adds nothing beyond prior + difficulty on new tasks.
- **For choosing a workflow per new task, the workflow prior still wins.**
  - No model and no combiner significantly beats memo's hit@1 of 0.727. Combiners fitted pointwise (by log-loss) lose 0.01–0.03 hit@1, because their weights optimise global accuracy, not within-task order.
  - The only methods at or above the prior are the kNN affinity scores alone (`cf_only`: hit@1 0.720–0.734, NDCG@5 up to 0.752). The margin, +0.007 hit@1, is well inside the noise.
  - So "workflows that worked on similar past tasks" is about as good as "workflows that work on average", but not better.
  - Every method stays far below the oracle (0.956).
- **Answer to item 2:**
  - Global AUC on unseen tasks can be lifted past ~0.66, to 0.669, cheaply and without a GNN: a workflow prior plus a kNN task-difficulty estimate.
  - Per-task selection on unseen tasks cannot be improved beyond the workflow prior with frozen-embedding methods. All variants are within ±0.03 hit@1 of it, and none is significant.

### 8.2 Item 2 side result — encoders on unseen workflows

The same encoder swap on `wfcv` does **not** help. dg_both with MiniLM stays best (AUC 0.795). bge, e5 and gte are 0.003–0.016 worse; gte is significantly worse, p = 0.042 uncorrected.

The directed-GNN gain over the text-only MLP holds with every encoder:

| encoder | Δ AUC vs mlp | better |
|---|---|---|
| MiniLM | +0.021 | 46/60 |
| bge | +0.022 | 41/60 |
| e5 | +0.015 | 42/60 |
| gte | +0.021 | 38/60 |
| qwen3 | +0.019 | 44/60 |

With qwen3 the gain is significant after Holm correction (p = 0.001, p Holm = 0.015). So the §7 main claim does not depend on the choice of encoder.

### 8.3 Item 4 — calibration under shift: temperature scaling vs. deep ensembles vs. MC dropout

**Setup:**
- Model: `dg_both`, MiniLM.
- `ens5` / `ens3`: mean probability of 5 / 3 independently initialised members trained on the same split.
- `mc_dropout`: member 0 with dropout on at test time, averaged over 30 passes.
- `+TS`: temperature fitted on the validation fold, which is itself OOD (unseen workflows or tasks, disjoint from test).
- `err_auroc`: how well predictive entropy flags misclassified rows (AUROC).

6-domain average, mean over folds; cross-system = mean over the 6 source→target pairs:

| split | method | ECE | Brier | NLL | AUC | err-AUROC | fitted T |
|---|---|---|---|---|---|---|---|
| unseen wf | single | **0.049** | 0.173 | 0.530 | 0.795 | 0.701 | – |
| | single+TS | 0.061 | 0.176 | 0.528 | 0.795 | 0.701 | 1.23 |
| | mc_dropout | **0.048** | 0.172 | 0.525 | 0.794 | 0.699 | – |
| | ens5 | **0.049** | **0.169** | **0.514** | **0.803** | **0.706** | – |
| | ens5+TS | 0.057 | 0.171 | 0.516 | 0.803 | 0.706 | 1.09 |
| unseen task | single | 0.098 | 0.225 | 0.652 | 0.645 | 0.612 | – |
| | single+TS | 0.079 | 0.219 | 0.626 | 0.645 | 0.612 | 2.9 |
| | mc_dropout | 0.097 | 0.225 | 0.652 | 0.645 | 0.613 | – |
| | mc_dropout+TS | 0.079 | 0.219 | 0.626 | 0.645 | 0.613 | 2.9 |
| | ens5 | 0.089 | 0.220 | 0.631 | 0.650 | 0.616 | – |
| | **ens5+TS** | 0.075 | **0.216** | **0.620** | 0.650 | 0.616 | 3.1 |
| | memo+TS (reference) | **0.045** | 0.219 | 0.625 | 0.632 | 0.593 | 3.8 |
| cross-system | single | 0.132 | 0.267 | 0.973 | 0.584 | 0.541 | – |
| | single+TS | **0.118** | 0.265 | 0.901 | 0.584 | 0.541 | 1.18 |
| | mc_dropout+TS | 0.119 | 0.264 | 0.858 | 0.584 | 0.541 | 1.11 |
| | ens5 | 0.122 | **0.261** | 0.837 | **0.587** | **0.556** | – |
| | ens5+TS | 0.122 | 0.262 | **0.830** | 0.587 | 0.556 | 1.00 |

**Key paired tests** (unseen tasks; lower is better):

| comparison | metric | Δ | 95% CI | p Holm | Wilcoxon | better |
|---|---|---|---|---|---|---|
| single+TS − single | ECE | −0.019 | [−0.031, −0.007] | 0.040 | 0.002 | 38/60 |
| ens5+TS − single | ECE | −0.024 | [−0.034, −0.014] | 0.005 | <0.001 | 39/60 |
| ens5 − single | ECE | −0.009 | [−0.021, +0.004] | 0.58 | 0.075 | 34/60 |
| ens5 − single | NLL | −0.020 | [−0.033, −0.008] | 0.039 | <0.001 | 42/60 |
| ens5+TS − single+TS | ECE | −0.004 | [−0.013, +0.004] | 0.86 | 0.29 | 34/60 |
| ens5+TS − single+TS | Brier | −0.003 | [−0.005, +0.000] | 0.22 | <0.001 | 46/60 |
| mc_dropout+TS − single+TS | ECE | 0.000 | [−0.003, +0.003] | 1 | 0.65 | 29/60 |
| ens5 − single+TS | ECE | +0.010 | [−0.003, +0.023] | 0.52 | 0.19 | 26/60 |

What this shows:
- **MC dropout does nothing here.** Its predictions are within ±0.001 ECE / NLL of the single model on every split. With dropout 0.2 and early-stopped models, the 30 stochastic passes barely disagree. They do not express the OOD uncertainty.
- **Deep ensembles help a little and consistently, mostly in NLL/Brier, and are the best scoring-rule option.**
  - On unseen workflows, ens5 lowers Brier in 49/60 pairs and NLL in 47/60 (Wilcoxon p < 0.001). It also adds +0.008 AUC.
  - On unseen tasks, ens5 lowers NLL by 0.020 (p Holm = 0.039).
  - Across systems, ens5 gives the lowest NLL (0.84 vs 0.97) and the best error detection (err-AUROC 0.556 vs 0.541).
  - But the ensemble *alone* does not fix ECE on unseen tasks (0.098 → 0.089, n.s.). It is not better than a single model with temperature scaling (+0.010 ECE, n.s.).
- **Temperature scaling on an OOD validation fold is still the most effective single fix for over-confidence on new tasks.**
  - The fitted temperature is ≈3, meaning the model is strongly over-confident. Scaling cuts ECE 0.098 → 0.079 (p Holm = 0.04).
  - Ensemble + TS is the best combination (ECE 0.075, NLL 0.620, Brier 0.216), but its edge over single+TS is small: −0.004 ECE, n.s.; Brier better in 46/60 pairs.
  - On unseen workflows TS is *not* needed (T ≈ 1.1–1.2) and slightly hurts ECE (+0.008 to +0.011, n.s.). The validation fold's few workflows give a noisy temperature.
- **Across systems, nothing gets ECE below ≈0.12.**
  - Temperature scaling fitted on the source system barely moves it (T ≈ 1, ECE 0.132 → 0.118).
  - Ensembles improve NLL but not ECE.
  - Calibration cannot be repaired without some target-system labelled data. This agrees with the conformal under-coverage in §3.4.
- **A task-blind prior is the best-calibrated predictor on new tasks** (memo+TS ECE 0.045). Its probabilities are close to base rates, and its error detection is the weakest (0.593).
- **Answer to item 4:**
  - Deep ensembles > MC dropout, but under OOD shift neither replaces post-hoc temperature scaling on an OOD validation fold. The recommended recipe is a 5-member ensemble + TS.
  - It gives the best NLL/Brier on unseen tasks and the best NLL across systems. It removes about a quarter of the excess ECE on unseen tasks (0.098 → 0.075).
  - About 0.07–0.12 ECE remains on unseen tasks and across systems. Uncertainty-based error detection is weak everywhere (err-AUROC 0.54–0.71).

### 8.4 Takeaways for the report

1. **Unseen tasks are limited by the lack of transferable task × workflow signal, not by the text encoder.**
   - Four stronger local encoders (up to Qwen3-Embedding-0.6B) change within-task ranking by ≤0.004 AUC.
   - Workflow prior + kNN task difficulty raises global AUC to 0.669 (+0.037 vs the prior; Wilcoxon p = 0.007, corrected t n.s.).
   - For per-task selection, the workflow prior (hit@1 0.727) remains unbeaten.
2. **The directed-GNN advantage on unseen workflows is encoder-independent:** +0.015 to +0.022 AUC over the MLP with all 5 encoders.
3. **Uncertainty under OOD:**
   - MC dropout is ineffective.
   - Deep ensembles give small but consistent NLL/Brier/AUC gains.
   - Temperature scaling fitted on an OOD validation fold is the main fix for over-confidence on new tasks.
   - Ensemble + TS is the best overall but leaves ECE ≈0.075 on unseen tasks and ≈0.12 across systems.

### 8.5 Reproduce

```bash
cd experiments/src
HF_ENDPOINT=https://hf-mirror.com python s09_embed.py bge e5 gte qwen3   # -> cache/emb_<enc>.npy (the 5090 box has no direct huggingface.co access)
bash ../run_v3.sh cal      # item 4: 5-member ensembles + MC dropout, wfcv / taskcv / cross -> results/v3/preds
bash ../run_v3.sh enc 5    # item 2: 5 encoders x {task_mlp, mlp, dg_both} x {taskcv, wfcv}
python s11_v3_post.py      # kNN features, combiners, calibration metrics, stats -> results/v3/item*_rows.csv, stats.md
```

- **Code changes.** `common.train_eval` gained two optional arguments: `init_seed` (ensemble members) and `mc_passes` (MC dropout). With their defaults, behaviour is unchanged, which is why the v2 numbers are reproduced exactly.
- **Run time.** About 2.5 h of wall time on the 5090 for all 2,430 runs. The CPU post-processing takes about 2 min.
- **Not synced.** The prediction files (`results/v3/preds`, about 240 MB) stay on the server; only the metrics CSVs and `stats.md` were copied back.

## 9. Follow-up (2026-12-08): case study of where the GNN wins, and task difficulty as a model input

The RTX 5090 used for §7–8 was no longer reachable, so this section ran on the local RTX 3060 Ti (shared with other programs).
Item A (case study) needs no training: it re-reads the v2 `wfcv` predictions, in which every workflow is tested exactly once.
Item B trains 120 new models (2 models × 6 domains × 10 `taskcv` folds) with the §7.1 folds and protocol.
Code: `src/s12_case.py` (A), `src/s13_diff_run.py` + `src/s14_diff_post.py` (B). Full tables: [`results/v4/case.md`](results/v4/case.md) and [`results/v4/diff.md`](results/v4/diff.md).
Sections 1–8 are unchanged. The only change to shared code is an optional extra per-task input in `common.Predictor` (model names ending in `+x`); every existing model behaves exactly as before.

### 9.1 Item A — which workflows does the directed GNN get right and the MLP wrong?

**Row-level view (unseen workflows).** Share of test rows that the directed GNN (`dg_both`) classifies correctly and the text-only MLP does not (G✓M✗), and the reverse (M✓G✗):

| domain | graphs | distinct node multisets | graphs sharing their multiset with another graph | G✓M✗ | M✓G✗ | workflows with net gain > 0 |
|---|---|---|---|---|---|---|
| Coding-GD | 1026 | **20** | 100% | 2.5% | 1.6% | 285/1026 |
| Coding-AF | 56 | 55 | 4% | 8.3% | 6.0% | 25/56 |
| Math-GD | 155 | **5** | 100% | 2.4% | 2.2% | 59/155 |
| Math-AF | 40 | 39 | 5% | 7.2% | 7.1% | 17/40 |
| Reason-GD | 189 | **24** | 100% | 4.4% | 4.0% | 108/189 |
| Reason-AF | 23 | 23 | 0% | 14.3% | 6.3% | 18/23 |

The key structural fact is in the third column. **In the G-Designer domains, the 155–1,026 graphs are built from only 5–24 distinct multisets of agents.** Every GD graph has at least one "twin": another graph with exactly the same agents (same role prompts, same counts) but different edges.
The text-only MLP mean-pools node embeddings, so it gives identical inputs to twins. It cannot tell them apart at all.

**Twin graphs isolate the effect of wiring.** For every test task, take all (positive, negative) pairs of *different* workflows in the same test fold. Twin pairs have the same agents and differ only in the edges. Within-task AUC on those pairs:

| model | Coding-GD | Reason-GD | Math-GD |
|---|---|---|---|
| mlp (by construction) | 0.500 | 0.500 | 0.500 |
| dg_noedge | 0.500 | 0.500 | 0.500 |
| gcn | 0.494 | 0.504 | 0.531 |
| gat | 0.497 | 0.504 | 0.513 |
| dg_flip (random orientation) | 0.508 | 0.499 | 0.513 |
| dg_undir (direction-blind) | 0.522 | 0.523 | 0.513 |
| **dg_both (directed)** | **0.651** | **0.542** | 0.526 |
| twin pairs (share of all discordant same-task pairs) | 14,284 (5.7%) | 110,487 (7.6%) | 6,186 (17.7%) |

Per-fold paired comparison (dg_both − other model, 10 folds, Wilcoxon):

| | Coding-GD | Reason-GD | Math-GD |
|---|---|---|---|
| vs mlp / dg_noedge | +0.155, 10/10 folds, p = 0.002 | +0.040, 10/10, p = 0.002 | +0.026, 9/10, p = 0.004 |
| vs dg_undir | **+0.135, 10/10, p = 0.002** | +0.018, 8/10, p = 0.014 | +0.015, 8/10, p = 0.037 |
| vs dg_flip | +0.148, 10/10, p = 0.002 | +0.040, 10/10, p = 0.002 | +0.013, 7/10, p = 0.13 |
| vs gcn / gat | +0.161 / +0.159, 10/10, p = 0.002 | +0.041 / +0.039, 10/10, p = 0.002 | −0.005 / +0.014, n.s. |

(The AF domains have almost no twins: 0–2 graphs per domain share a multiset. There the twin-pair AUC is undefined or 0.5 for every model and is omitted.)

What this shows:
- **The directed GNN is the only model that can rank graphs that differ only in their wiring.** On Coding-GD it reaches 0.651 within-task AUC on twin pairs. Every other model, including the direction-blind `dg_undir`, stays at 0.49–0.52. The gap holds in all 10 folds.
- **Here, direction does matter.** On the full test set (§7.3), the direction-blind variant kept most of the AUC gain. On twin pairs, where agent identity gives no signal, it loses almost all of it: 0.522 vs 0.651 on Coding-GD, 0.523 vs 0.542 on Reason-GD. This refines §7.3: undirected structure is enough to exploit *which agents are connected*, but telling apart two wirings of the same agents needs the edge direction (who reads whose output).
- **Math-GD is the exception.** With only 5 agent multisets, twin pairs are 18% of all discordant pairs, but no model ranks them well (≤0.53). The effect of wiring on MATH success is either small or not learnable from 155 graphs.

**Which structure matters? Simple graph statistics do not explain it.** Within each GD multiset group, the task-adjusted pass rate of a workflow (its mean of label − task mean) was correlated with simple features (Spearman, twins only):

| feature | Coding-GD ρ (p) | Math-GD ρ (p) | Reason-GD ρ (p) |
|---|---|---|---|
| number of edges | +0.02 (0.44) | −0.09 (0.27) | −0.13 (0.08) |
| density | +0.02 (0.58) | −0.09 (0.26) | −0.07 (0.31) |
| longest path (depth) | +0.06 (0.07) | +0.08 (0.34) | −0.00 (0.95) |
| number of sources | −0.08 (0.011) | −0.05 (0.58) | +0.03 (0.71) |
| number of sinks | −0.02 (0.51) | +0.04 (0.62) | −0.12 (0.09) |
| max in-/out-degree | ≤ 0.03 | −0.11 / −0.13 (n.s.) | −0.08 / −0.03 (n.s.) |
| **dg_both score (same adjustment)** | **+0.31 (<0.001)** | **+0.23 (0.004)** | **+0.53 (<0.001)** |
| dg_undir score | +0.06 | +0.10 | +0.19 |

No single count (edges, density, depth, sources, sinks, degrees) explains more than |ρ| = 0.13 of the within-multiset effect, and only one is significant (Coding-GD: fewer source nodes is slightly better). Yet the directed GNN's score tracks the true effect at ρ = 0.23–0.53, two to five times better than the direction-blind variant. **What the GNN uses is role-specific positional structure, not global graph statistics.**

One such pattern is visible: **which agent produces the final output (the sink nodes).** Grouping twins by the role(s) of their sink nodes (groups with ≥5 graphs; Kruskal-Wallis test across groups):
- **Reason-GD** (p = 8×10⁻⁷): graphs whose only sink is the "excellent critic" are the worst (adjusted pass rate −0.036). The GNN gives them its lowest scores (−0.16 adjusted logit). Over the sink-role groups, GNN score and true effect have Spearman 0.65.
- **Coding-GD** (p = 0.034): graphs that end in a single "test analyst" are the best (+0.029), and the GNN scores them high (+0.11); Spearman over groups 0.24.
- **Math-GD** (p = 0.61): no sink-role effect.

**A concrete twin pair (Coding-GD).** Both graphs contain the same six agents: programming expert, project manager, bug fixer, algorithm designer and two test analysts.
- **wf 797, pass rate 0.45 (task-adjusted −0.22).** A test analyst fans out to the project manager, bug fixer and algorithm designer. The programming expert, the agent that writes the code, is isolated: it receives nothing and nobody reads its output. Three different agents end the workflow in parallel.
- **wf 8, pass rate 0.90 (task-adjusted +0.23).** The programming expert writes first and feeds the test analyst, bug fixer and algorithm designer. The bug fixer and the test analysts then also feed the algorithm designer, which is the single final node.
- The MLP's scores for the two differ by only 0.004 logits (they are not exactly equal only because the two graphs were tested in different folds and on different tasks). The directed GNN scores wf 8 0.80 logits higher (adjusted −0.07 vs −0.87), the correct order.

**AF domains.** AF graphs almost never share an agent multiset, so the MLP can already separate them by their operator prompts. The GNN still wins clearly more rows than it loses in Reason-AF (14.3% vs 6.3%; 18/23 workflows) and Coding-AF (8.3% vs 6.0%). The workflows with the largest gain are short pipelines where the order of generic operators matters, e.g. *generate → review → extract answer* (Reason-AF wf 6, net +0.28) and *ensemble of 3 code blocks → review → validate* (Coding-AF wf 47, net +0.26). With 23–56 graphs, no structural feature correlates significantly with the per-workflow gain.

**Takeaway for item A.** On G-Designer workflows, many graphs are built from the same agents, so text alone is blind to most of what distinguishes them. The directed GNN is the only model that recovers a real within-multiset signal, and it needs the edge direction to do so. The signal is not a simple graph statistic; the clearest interpretable part is *which role produces the final answer*.

### 9.2 Item B — task difficulty as a GNN input (early fusion) instead of a late combiner

**Setup.**
- Feature: the kNN difficulty from §8.1, i.e. the similarity-weighted pass rate of the *k* nearest training tasks. It uses MiniLM, because the larger encoders' caches were only on the 5090. With MiniLM, v3's `prior+diff` reaches AUC 0.662 instead of 0.669 with BGE.
  - Training tasks get a leave-one-out estimate (they are never their own neighbour), so training rows see the feature the way a new task would.
  - *k* is chosen per fold on the validation fold, by the log-loss of the difficulty alone.
- **Early fusion** (`dg_both+x`, `mlp+x`): the standardised logit of the difficulty is appended to the head input, and the model is trained end-to-end. Everything else is as in §7.
- **Late fusion** (as in v3): logistic regression on the logits of a separately trained model and the difficulty, fitted on the validation fold. `late:dg_both+diff` uses the same two inputs as `dg_both+x`. `late:prior+dg_both+diff` adds the workflow prior.
- `prior+early:dg_both+x` puts the workflow prior on top of the early-fusion model in the same way, so the comparison with `late:prior+dg_both+diff` is like for like.
- Unseen tasks (`taskcv`), same 10 folds; 120 new training runs.

**6-domain average** (mean ± 95% CI):

| model | AUC | ECE | ECE after TS | NLL | hit@1 | NDCG@5 | within-task AUC |
|---|---|---|---|---|---|---|---|
| memo (workflow prior) | 0.632 ± 0.012 | **0.060** | **0.045** | 0.628 | **0.727** | **0.744** | **0.664** |
| dg_both | 0.647 ± 0.035 | 0.098 | 0.077 | 0.651 | 0.672 | 0.723 | 0.645 |
| **dg_both+x (early)** | 0.649 ± 0.031 | 0.099 | 0.083 | 0.648 | 0.699 | 0.721 | 0.649 |
| late:dg_both+diff | 0.651 ± 0.046 | 0.102 | 0.103 | 0.690 | 0.650 | 0.714 | 0.640 |
| mlp / mlp+x (early) | 0.639 / 0.636 | 0.124 / 0.115 | 0.079 / 0.076 | 0.691 / 0.670 | 0.697 / 0.703 | 0.722 / 0.724 | 0.630 / 0.630 |
| prior+diff (no GNN) | **0.662 ± 0.040** | 0.088 | 0.088 | 0.652 | 0.715 | 0.734 | 0.661 |
| late:prior+dg_both+diff | 0.661 ± 0.043 | 0.096 | 0.096 | 0.684 | 0.711 | 0.735 | 0.656 |
| **prior+early:dg_both+x** | 0.654 ± 0.034 | 0.077 | 0.078 | **0.626** | 0.716 | 0.738 | 0.661 |

**Key paired tests** (Δ, 95% CI, corrected-t p, Wilcoxon p, pairs where the first is better). None survives Holm correction.

| comparison | metric | Δ | 95% CI | p | Wilcoxon | better |
|---|---|---|---|---|---|---|
| dg_both+x − dg_both | AUC | +0.002 | [−0.008, +0.012] | 0.69 | 0.63 | 34/60 |
| dg_both+x − dg_both | hit@1 | +0.027 | [−0.013, +0.067] | 0.16 | 0.061 | 18/60 (most tie) |
| dg_both+x − dg_both | within-task AUC | +0.005 | [−0.006, +0.015] | 0.34 | 0.072 | 36/60 |
| mlp+x − mlp | AUC | −0.003 | [−0.011, +0.005] | 0.47 | 0.98 | 33/60 |
| dg_both+x − late:dg_both+diff | AUC | −0.002 | [−0.035, +0.030] | 0.88 | 0.79 | 29/60 |
| dg_both+x − late:dg_both+diff | hit@1 | +0.049 | [+0.001, +0.098] | 0.047 | 0.003 | 21/60 |
| dg_both+x − late:dg_both+diff | within-task AUC | +0.009 | [−0.015, +0.032] | 0.43 | 0.002 | 40/60 |
| prior+early − late:prior+dg_both+diff | AUC | −0.006 | [−0.023, +0.010] | 0.40 | 0.22 | 23/60 |
| prior+early − late:prior+dg_both+diff | ECE | −0.020 | [−0.040, +0.001] | 0.063 | 0.008 | 37/60 |
| prior+early − late:prior+dg_both+diff | NLL | −0.058 | [−0.121, +0.005] | 0.068 | 0.024 | 35/60 |
| prior+early − prior+diff | AUC | −0.008 | [−0.023, +0.007] | 0.27 | 0.18 | 29/60 |
| dg_both+x − mlp+x | within-task AUC | +0.019 | [+0.001, +0.037] | 0.044 | <0.001 | 46/60 |

Per-domain AUC (Coding-GD is where difficulty matters):

| | Coding-AF | Coding-GD | Math-AF | Math-GD | Reason-AF | Reason-GD |
|---|---|---|---|---|---|---|
| memo | 0.812 | 0.506 | 0.689 | 0.517 | 0.740 | 0.525 |
| difficulty alone | 0.512 | **0.721** | 0.537 | 0.478 | 0.532 | 0.552 |
| dg_both | 0.788 | 0.696 | 0.666 | 0.465 | 0.728 | 0.539 |
| dg_both+x (early) | 0.788 | 0.690 | 0.672 | 0.478 | 0.728 | 0.537 |
| late:dg_both+diff | 0.787 | 0.689 | 0.658 | 0.499 | 0.727 | 0.547 |
| prior+diff | 0.808 | 0.697 | 0.676 | 0.496 | 0.742 | 0.556 |
| prior+early:dg_both+x | 0.806 | 0.664 | 0.684 | 0.488 | 0.742 | 0.542 |

What this shows:
- **Feeding the difficulty into the GNN does not improve global prediction.** dg_both+x and dg_both have the same AUC (+0.002, 34/60), and the same holds for the MLP (−0.003). On Coding-GD, the domain where difficulty alone reaches 0.721, the early-fusion GNN stays at 0.690.
- **Early fusion is better than late fusion for per-task ranking, but only because late fusion hurts it.**
  - With the same two ingredients, end-to-end training keeps the GNN's within-task order: hit@1 is +0.049 over the late combiner (Wilcoxon p = 0.003, corrected t p = 0.047, n.s. after Holm), and within-task AUC is +0.009 (40/60).
  - The late combiner is fitted by log-loss on validation tasks and lets the task-constant difficulty dominate. On Math-GD its hit@1 falls to 0.30.
  - Against the plain GNN, early fusion gives +0.027 hit@1 (n.s.; most folds tie).
- **On top of the workflow prior, early fusion gives better-calibrated probabilities, not a better ranking.**
  - `prior+early:dg_both+x` vs the late three-way combiner: ECE −0.020 (37/60, Wilcoxon p = 0.008), NLL −0.058 (Wilcoxon p = 0.024). The gain comes almost entirely from Coding-GD, where ECE goes 0.259 → 0.179 and NLL −0.32. AUC is −0.006 (n.s.).
  - It is the best-NLL combination (0.626) apart from memo itself.
  - **The cheapest model is still the best for global AUC**: prior + difficulty, without any GNN (0.662 here with MiniLM, 0.669 with BGE in §8.1). The workflow prior's hit@1 (0.727) is still unbeaten.
- **Side result.** With the difficulty input, the directed GNN beats the MLP in within-task AUC on unseen tasks (+0.019, 46/60, Wilcoxon p < 0.001; corrected t p = 0.044, n.s. after Holm). This is mostly on Reason-AF (+0.05) and Math-AF (+0.03).

**Why Coding-GD benefits most** (domain profile; R² = share of label variance explained by the task or workflow mean):

| | Coding-GD | Coding-AF | Math-GD | Math-AF | Reason-GD | Reason-AF |
|---|---|---|---|---|---|---|
| tasks / workflows | 57 / 1026 | 233 / 56 | 97 / 155 | 99 / 40 | 2400 / 189 | 2400 / 23 |
| R² of task id | **0.51** | 0.17 | 0.12 | 0.19 | 0.25 | 0.23 |
| R² of workflow id | 0.05 | **0.30** | 0.02 | 0.11 | 0.00 | 0.19 |
| sd of task pass rate | **0.40** | 0.19 | 0.17 | 0.21 | 0.25 | 0.24 |
| ρ(task pass rate, pass rate of its 5 most similar tasks) | **0.60** | 0.07 | −0.09 | 0.07 | 0.14 | 0.07 |
| ρ over test tasks: difficulty estimate vs true task pass rate | **0.58** | 0.07 | −0.04 | 0.19 | 0.18 | 0.12 |
| same, dg_both's mean prediction for the task | 0.45 | 0.17 | −0.17 | 0.05 | 0.13 | 0.10 |

Three conditions hold only in Coding-GD:
1. **Task difficulty is most of the signal.** The task id explains 51% of the label variance and the workflow id only 5%. Coding-GD tasks are close to all-pass or all-fail (sd of task pass rate 0.40). So the workflow prior, which ignores the task, is at chance (AUC 0.506), and any difficulty estimate helps a lot.
2. **Similar tasks have similar difficulty.** A Coding-GD task's pass rate correlates ρ = 0.60 with that of its 5 nearest neighbours in MiniLM space; in every other domain ρ ≤ 0.14. On Math-GD it is even negative (−0.09): similar-looking MATH problems are not similarly hard for these workflows. So the kNN estimate is informative only on Coding-GD (ρ = 0.58 with the true rate of new tasks).
3. **There are only 57 tasks.** Each fold tests about 6 of them, which explains the very wide per-fold spread.

The same profile explains why early fusion adds nothing on Coding-GD. The GNN already infers a large part of the difficulty from the task embedding (ρ = 0.45). Each training task also has ~540 rows, so a model can fit the difficulty of the *training* tasks exactly from their embeddings. The leave-one-out kNN feature then carries no extra information on the training data and gets little weight, even though it would transfer better to new tasks. This is an interpretation that fits the numbers (dg_both+x stays below difficulty alone, 0.690 vs 0.721), not something we tested directly. The late combiner does not have this problem because it is fitted on unseen validation tasks. But it is over-confident there (ECE 0.26), which early fusion partly fixes.

**Answer to item B.**
- Making the difficulty an input of the GNN, rather than combining it afterwards, does not raise global AUC on unseen tasks (Δ ≈ 0 vs both the plain GNN and late fusion).
- Compared with late fusion it preserves the per-task ranking (+0.05 hit@1) and, with the workflow prior on top, gives better-calibrated probabilities (ECE −0.020, NLL −0.058; Wilcoxon-significant, corrected t n.s.).
- The recommendation from §8 stands: for global prediction on new tasks, use the workflow prior + a kNN difficulty estimate; for choosing a workflow, use the workflow prior.
- The difficulty signal is useful only where tasks are few, sharply easy or hard, and similar tasks really are similarly hard. In FLORA-Bench that is only Coding-GD.

### 9.3 Takeaways for the report

1. **What the GNN sees that text cannot.** In G-Designer domains, every graph shares its agent multiset with other graphs ("twins"), so text-only models are blind to the wiring. Only the direction-aware GNN ranks twins above chance (Coding-GD within-task AUC 0.651 vs ≤0.52 for every other model, including the direction-blind GNN; 10/10 folds). Direction matters precisely here. The useful structure is role-specific (e.g., which agent produces the final output), not a global statistic such as density or depth.
2. **Difficulty as an input is not better than difficulty as a combiner feature for AUC.** It keeps the per-task ranking that late fusion damages and gives better-calibrated combined probabilities. Coding-GD benefits most because only there is task difficulty dominant (51% of label variance) and predictable from similar tasks (ρ = 0.60).

### 9.4 Reproduce

```bash
cd experiments/src
python s12_case.py                # item A (CPU, ~1 min) -> results/v4/case.md, case_*.csv
python s13_diff_run.py            # item B training (GPU), 6 domains x 10 taskcv folds x {dg_both+x, mlp+x}
python s14_diff_post.py           # item B combiners, stats, domain profile (CPU, ~15 min) -> results/v4/diff.md
```
Run time on the local RTX 3060 Ti: about 25 min for the 120 training runs. Reason-GD takes about 1–3 min per run; every other domain takes under 1 min.
