# v4 item A -- case study: directed GNN vs text-only MLP on unseen workflows (`wfcv`)

## Overview

| domain    |   graphs |   node multisets |   graphs sharing a multiset % |   rows G✓M✗ % |   rows M✓G✗ % | wf with net>0   |
|:----------|---------:|-----------------:|------------------------------:|--------------:|--------------:|:----------------|
| Coding-GD |     1026 |               20 |                         100   |          2.53 |          1.64 | 285/1026        |
| Coding-AF |       56 |               55 |                           3.6 |          8.31 |          6.03 | 25/56           |
| Math-GD   |      155 |                5 |                         100   |          2.36 |          2.22 | 59/155          |
| Math-AF   |       40 |               39 |                           5   |          7.17 |          7.1  | 17/40           |
| Reason-GD |      189 |               24 |                         100   |          4.37 |          3.99 | 108/189         |
| Reason-AF |       23 |               23 |                           0   |         14.25 |          6.27 | 18/23           |

## Twin graphs: same node multiset, different edges

Within-task pairwise AUC over (positive, negative) pairs of workflows in the same test fold and task. For twin pairs the text-only MLP gets identical inputs, so its AUC is exactly 0.5.

| model     |   Coding-GD |   Math-GD |   Reason-GD |
|:----------|------------:|----------:|------------:|
| dg_both   |       0.651 |     0.526 |       0.542 |
| dg_flip   |       0.508 |     0.513 |       0.499 |
| dg_noedge |       0.5   |     0.5   |       0.5   |
| dg_undir  |       0.522 |     0.513 |       0.523 |
| gat       |       0.497 |     0.513 |       0.504 |
| gcn       |       0.494 |     0.531 |       0.504 |
| mlp       |       0.5   |     0.5   |       0.5   |

Per-fold paired comparison of the twin-pair AUC, dg_both − model (10 folds, Wilcoxon):

| domain    | model     |   folds |   dg_both − model (fold mean) |   folds dg_both better |   p Wilcoxon |
|:----------|:----------|--------:|------------------------------:|-----------------------:|-------------:|
| Coding-GD | mlp       |      10 |                         0.155 |                     10 |        0.002 |
| Coding-GD | dg_undir  |      10 |                         0.135 |                     10 |        0.002 |
| Coding-GD | dg_flip   |      10 |                         0.148 |                     10 |        0.002 |
| Coding-GD | dg_noedge |      10 |                         0.155 |                     10 |        0.002 |
| Coding-GD | gcn       |      10 |                         0.161 |                     10 |        0.002 |
| Coding-GD | gat       |      10 |                         0.159 |                     10 |        0.002 |
| Math-GD   | mlp       |      10 |                         0.026 |                      9 |        0.004 |
| Math-GD   | dg_undir  |      10 |                         0.015 |                      8 |        0.037 |
| Math-GD   | dg_flip   |      10 |                         0.013 |                      7 |        0.131 |
| Math-GD   | dg_noedge |      10 |                         0.026 |                      9 |        0.004 |
| Math-GD   | gcn       |      10 |                        -0.005 |                      5 |        0.492 |
| Math-GD   | gat       |      10 |                         0.014 |                      8 |        0.084 |
| Reason-GD | mlp       |      10 |                         0.04  |                     10 |        0.002 |
| Reason-GD | dg_undir  |      10 |                         0.018 |                      8 |        0.014 |
| Reason-GD | dg_flip   |      10 |                         0.04  |                     10 |        0.002 |
| Reason-GD | dg_noedge |      10 |                         0.04  |                     10 |        0.002 |
| Reason-GD | gcn       |      10 |                         0.041 |                     10 |        0.002 |
| Reason-GD | gat       |      10 |                         0.039 |                     10 |        0.002 |

Non-twin pairs (different multisets) for reference:

| model     |   Coding-GD |   Math-GD |   Reason-GD |
|:----------|------------:|----------:|------------:|
| dg_both   |       0.665 |     0.533 |       0.545 |
| dg_flip   |       0.521 |     0.521 |       0.507 |
| dg_noedge |       0.537 |     0.501 |       0.517 |
| dg_undir  |       0.537 |     0.523 |       0.526 |
| gat       |       0.534 |     0.511 |       0.514 |
| gcn       |       0.53  |     0.507 |       0.521 |
| mlp       |       0.53  |     0.51  |       0.516 |

Share of discordant within-task pairs that are twins:

| domain    |   twin pairs |   twin share of discordant pairs |
|:----------|-------------:|---------------------------------:|
| Coding-GD |        14282 |                            0.057 |
| Math-GD   |         6115 |                            0.175 |
| Reason-GD |       110487 |                            0.076 |

## Structure features vs the within-multiset workflow effect (GD domains, Spearman)

| domain    | feature       |   ρ(feature, true) |     p |   ρ(feature, dg_both) |   ρ(feature, dg_undir) |
|:----------|:--------------|-------------------:|------:|----------------------:|-----------------------:|
| Coding-GD | n_edges       |              0.024 | 0.435 |                 0.061 |                  0.022 |
| Coding-GD | density       |              0.017 | 0.578 |                 0.065 |                  0.029 |
| Coding-GD | depth         |              0.057 | 0.068 |                 0.082 |                  0.074 |
| Coding-GD | n_sources     |             -0.079 | 0.011 |                -0.126 |                 -0.076 |
| Coding-GD | n_sinks       |             -0.021 | 0.511 |                -0.014 |                  0.008 |
| Coding-GD | max_in        |             -0.009 | 0.776 |                 0.015 |                  0.006 |
| Coding-GD | max_out       |              0.025 | 0.427 |                 0.072 |                  0.01  |
| Coding-GD | (model score) |            nan     | 0     |                 0.305 |                  0.055 |
| Math-GD   | n_edges       |             -0.089 | 0.27  |                -0.048 |                 -0.005 |
| Math-GD   | density       |             -0.092 | 0.256 |                -0.037 |                 -0.017 |
| Math-GD   | depth         |              0.077 | 0.34  |                 0.168 |                  0.168 |
| Math-GD   | n_sources     |             -0.045 | 0.577 |                -0.058 |                 -0.155 |
| Math-GD   | n_sinks       |              0.041 | 0.615 |                 0.023 |                  0.092 |
| Math-GD   | max_in        |             -0.112 | 0.164 |                -0.122 |                 -0.085 |
| Math-GD   | max_out       |             -0.127 | 0.116 |                -0.08  |                  0.01  |
| Math-GD   | (model score) |            nan     | 0.004 |                 0.23  |                  0.104 |
| Reason-GD | n_edges       |             -0.128 | 0.08  |                 0.057 |                 -0.005 |
| Reason-GD | density       |             -0.074 | 0.314 |                 0.054 |                  0.009 |
| Reason-GD | depth         |             -0.004 | 0.952 |                 0.063 |                  0.068 |
| Reason-GD | n_sources     |              0.027 | 0.712 |                -0.099 |                 -0.105 |
| Reason-GD | n_sinks       |             -0.123 | 0.091 |                -0.113 |                 -0.048 |
| Reason-GD | max_in        |             -0.077 | 0.291 |                 0.08  |                 -0.076 |
| Reason-GD | max_out       |             -0.033 | 0.656 |                 0.051 |                  0.031 |
| Reason-GD | (model score) |            nan     | 0     |                 0.531 |                  0.187 |

## Structure vs per-workflow net gain (G✓M✗ − M✓G✗), Spearman

| feature   |   Coding-AF |   Coding-GD |   Math-AF |   Math-GD |   Reason-AF |   Reason-GD |
|:----------|------------:|------------:|----------:|----------:|------------:|------------:|
| density   |        0.19 |        0.07 |      0.31 |     -0.08 |        0.1  |       -0    |
| depth     |       -0.17 |        0.07 |     -0.12 |      0.14 |        0.19 |        0    |
| max_in    |       -0.03 |        0    |     -0.23 |      0.14 |       -0.27 |       -0.02 |
| n_edges   |       -0.07 |        0.06 |     -0.21 |      0.19 |       -0.29 |        0.05 |
| n_nodes   |       -0.13 |        0.03 |     -0.23 |      0.21 |       -0.21 |        0.04 |
| n_sinks   |      nan    |       -0    |    nan    |      0.1  |       -0.29 |       -0.01 |

### Coding-GD: within-multiset effect of the sink-node role(s) (task- and multiset-adjusted)

`true` = mean adjusted pass rate; `dg_both`/`mlp` = mean adjusted logit. Groups with ≥5 graphs.

| sink_roles                                                |   n |   true |   dg_both |    mlp |
|:----------------------------------------------------------|----:|-------:|----------:|-------:|
| ('algorithm designer', 'bug fixer', 'programming expert') |   8 | -0.03  |    -0.3   | -0.007 |
| ('bug fixer', 'programming expert')                       |  28 | -0.02  |     0.014 | -0.019 |
| ('bug fixer', 'project manager')                          |  15 | -0.015 |    -0.308 |  0.008 |
| ('programming expert',)                                   | 100 | -0.009 |    -0.003 |  0     |
| ('bug fixer',)                                            | 128 | -0.008 |    -0.039 |  0.001 |
| ('programming expert', 'test analyst')                    |  23 | -0.007 |    -0.102 |  0.007 |
| ('algorithm designer', 'algorithm designer')              |  25 | -0.005 |     0.059 |  0.008 |
| ('bug fixer', 'test analyst')                             |  23 | -0.003 |     0.096 |  0.005 |
| ('algorithm designer', 'bug fixer')                       |  44 | -0.003 |     0.067 | -0.014 |
| ('algorithm designer', 'bug fixer', 'test analyst')       |   6 | -0.003 |    -0.011 |  0.019 |
| ('algorithm designer', 'programming expert')              |  52 | -0.002 |     0.272 |  0.009 |
| ('algorithm designer',)                                   | 213 | -0.001 |    -0.067 |  0.002 |
| ('project manager',)                                      |  74 | -0.001 |    -0.007 | -0.01  |
| ('bug fixer', 'bug fixer')                                |  10 |  0.005 |    -0.153 |  0.023 |
| ('algorithm designer', 'test analyst')                    |  50 |  0.006 |    -0.174 | -0.002 |
| ('algorithm designer', 'project manager')                 |  29 |  0.006 |     0.354 | -0.008 |
| ('project manager', 'test analyst')                       |  27 |  0.008 |    -0.237 | -0.014 |
| ('programming expert', 'project manager')                 |  17 |  0.009 |    -0.019 |  0.012 |
| ('bug fixer', 'project manager', 'test analyst')          |   5 |  0.025 |     0.035 | -0.01  |
| ('test analyst',)                                         | 108 |  0.029 |     0.112 |  0.003 |

Kruskal-Wallis test of the true adjusted pass rate across sink-role groups: p = 0.0335

Spearman over sink-role groups, true vs dg_both: 0.24

### Coding-GD: example twin graphs (same agents, different wiring)

- **worse** wf 797: adj. pass -0.220 (raw 0.452, n=31); dg_both adj. logit -0.869; mlp -0.038; sinks=['algorithm designer', 'bug fixer', 'programming expert'], depth=3, edges=6
  - 1:project manager→5:test analyst; 2:test analyst→1:project manager; 2:test analyst→3:bug fixer; 2:test analyst→4:algorithm designer; 5:test analyst→3:bug fixer; 5:test analyst→4:algorithm designer | isolated: 0:programming expert
- **better** wf 8: adj. pass +0.232 (raw 0.903, n=31); dg_both adj. logit -0.068; mlp -0.034; sinks=['algorithm designer'], depth=3, edges=10
  - 0:programming expert→2:test analyst; 0:programming expert→3:bug fixer; 0:programming expert→4:algorithm designer; 1:project manager→2:test analyst; 1:project manager→5:test analyst; 2:test analyst→4:algorithm designer; 3:bug fixer→2:test analyst; 3:bug fixer→4:algorithm designer; 3:bug fixer→5:test analyst; 5:test analyst→4:algorithm designer
- **worse** wf 326: adj. pass -0.252 (raw 0.419, n=31); dg_both adj. logit -0.331; mlp -0.013; sinks=['bug fixer'], depth=6, edges=14
  - 0:programming expert→3:bug fixer; 0:programming expert→4:algorithm designer; 1:project manager→0:programming expert; 1:project manager→3:bug fixer; 1:project manager→4:algorithm designer; 1:project manager→6:test analyst; 2:test analyst→0:programming expert; 2:test analyst→1:project manager; 2:test analyst→3:bug fixer; 2:test analyst→4:algorithm designer; 3:bug fixer→4:algorithm designer; 4:algorithm designer→5:bug fixer; 4:algorithm designer→6:test analyst; 6:test analyst→5:bug fixer
- **better** wf 542: adj. pass +0.168 (raw 0.839, n=31); dg_both adj. logit +1.178; mlp +0.011; sinks=['test analyst'], depth=5, edges=18
  - 0:programming expert→2:test analyst; 0:programming expert→3:bug fixer; 0:programming expert→4:algorithm designer; 0:programming expert→5:bug fixer; 0:programming expert→6:test analyst; 1:project manager→2:test analyst; 1:project manager→4:algorithm designer; 1:project manager→5:bug fixer; 1:project manager→6:test analyst; 3:bug fixer→1:project manager; 3:bug fixer→4:algorithm designer; 3:bug fixer→5:bug fixer; 3:bug fixer→6:test analyst; 4:algorithm designer→2:test analyst; 4:algorithm designer→6:test analyst; 5:bug fixer→2:test analyst; 5:bug fixer→6:test analyst; 6:test analyst→2:test analyst

### Coding-AF: workflows with the largest GNN-over-MLP row gain

- wf 25: net +0.307 (G✓M✗ 0.396, M✓G✗ 0.089), pass 0.391, n_nodes 8, edges 12, depth 4.0, sinks=['Given a code problem and a python code s']
  - 0:This workflow starts with task initializ→1:Fill CodeBlock; 0:This workflow starts with task initializ→2:Fill CodeBlock; 0:This workflow starts with task initializ→3:Fill CodeBlock; 0:This workflow starts with task initializ→4:Fill CodeBlock; 0:This workflow starts with task initializ→6:Several answers have been generated to a; 0:This workflow starts with task initializ→7:Given a code problem and a python code s; 1:Fill CodeBlock→5:Please check for errors or improvements.; 2:Fill CodeBlock→5:Please check for errors or improvements.; 3:Fill CodeBlock→5:Please check for errors or improvements.;
- wf 47: net +0.258 (G✓M✗ 0.323, M✓G✗ 0.065), pass 0.032, n_nodes 7, edges 9, depth 4.0, sinks=['Validate this solution, ensuring it only']
  - 0:This workflow starts with task initializ→1:Fill CodeBlock; 0:This workflow starts with task initializ→2:Fill CodeBlock; 0:This workflow starts with task initializ→3:Fill CodeBlock; 0:This workflow starts with task initializ→4:Several answers have been generated to a; 1:Fill CodeBlock→4:Several answers have been generated to a; 2:Fill CodeBlock→4:Several answers have been generated to a; 3:Fill CodeBlock→4:Several answers have been generated to a; 4:Several answers have been generated to a→5:Review this solution for potential issue; 5:Review this solution for potential issue→6:Validate this s
- wf 24: net +0.226 (G✓M✗ 0.226, M✓G✗ 0.000), pass 0.726, n_nodes 8, edges 11, depth 5.0, sinks=['Given a code problem and a python code s']
  - 0:This workflow starts with task initializ→1:Fill CodeBlock; 0:This workflow starts with task initializ→2:Fill CodeBlock; 0:This workflow starts with task initializ→3:Fill CodeBlock; 0:This workflow starts with task initializ→4:Several answers have been generated to a; 0:This workflow starts with task initializ→7:Given a code problem and a python code s; 1:Fill CodeBlock→4:Several answers have been generated to a; 2:Fill CodeBlock→4:Several answers have been generated to a; 3:Fill CodeBlock→4:Several answers have been generated to a; 4:Several answers have been generated to a→5:Review this sol

### Math-GD: within-multiset effect of the sink-node role(s) (task- and multiset-adjusted)

`true` = mean adjusted pass rate; `dg_both`/`mlp` = mean adjusted logit. Groups with ≥5 graphs.

| sink_roles                                     |   n |   true |   dg_both |    mlp |
|:-----------------------------------------------|----:|-------:|----------:|-------:|
| ('mathematical analyst', 'programming expert') |   5 | -0.026 |    -0.022 |  0.001 |
| ('mathematical analyst',)                      |  17 | -0.017 |     0.018 |  0     |
| ('math expert',)                               |  12 | -0.016 |     0.021 |  0     |
| ('programming expert',)                        |  20 | -0.005 |    -0.027 |  0     |
| ('math expert', 'programming expert')          |   7 | -0.001 |    -0.013 | -0.003 |
| ('Inspector', 'programming expert')            |  15 |  0.004 |    -0.014 |  0     |
| ('Inspector',)                                 |  33 |  0.007 |    -0.002 |  0     |
| ('Inspector', 'math expert')                   |  15 |  0.019 |     0.022 | -0.001 |
| ('Inspector', 'mathematical analyst')          |  12 |  0.024 |     0.02  |  0     |

Kruskal-Wallis test of the true adjusted pass rate across sink-role groups: p = 0.605

Spearman over sink-role groups, true vs dg_both: 0.42

### Math-GD: example twin graphs (same agents, different wiring)

- **worse** wf 131: adj. pass -0.212 (raw 0.271, n=59); dg_both adj. logit -0.033; mlp -0.008; sinks=['programming expert'], depth=4, edges=8
  - 0:math expert→2:programming expert; 0:math expert→3:Inspector; 0:math expert→4:programming expert; 1:mathematical analyst→0:math expert; 1:mathematical analyst→2:programming expert; 1:mathematical analyst→3:Inspector; 2:programming expert→3:Inspector; 3:Inspector→4:programming expert
- **better** wf 129: adj. pass +0.116 (raw 0.609, n=46); dg_both adj. logit -0.010; mlp -0.009; sinks=['programming expert'], depth=4, edges=7
  - 0:math expert→4:programming expert; 1:mathematical analyst→2:programming expert; 1:mathematical analyst→4:programming expert; 2:programming expert→0:math expert; 2:programming expert→3:Inspector; 2:programming expert→4:programming expert; 3:Inspector→0:math expert
- **worse** wf 113: adj. pass -0.188 (raw 0.289, n=97); dg_both adj. logit -0.026; mlp +0.001; sinks=['Inspector', 'math expert', 'programming expert'], depth=1, edges=3
  - 2:mathematical analyst→0:programming expert; 2:mathematical analyst→1:math expert; 2:mathematical analyst→3:Inspector
- **better** wf 121: adj. pass +0.133 (raw 0.607, n=28); dg_both adj. logit -0.054; mlp +0.000; sinks=['Inspector'], depth=3, edges=5
  - 0:programming expert→1:math expert; 0:programming expert→3:Inspector; 1:math expert→3:Inspector; 2:mathematical analyst→0:programming expert; 2:mathematical analyst→1:math expert

### Math-AF: workflows with the largest GNN-over-MLP row gain

- wf 28: net +0.141 (G✓M✗ 0.212, M✓G✗ 0.071), pass 0.455, n_nodes 3, edges 3, depth 2, sinks=["problem + Analysis: {analysis['output']}"]
  - 0:This workflow starts with task initializ→1:professional Python programmer; 0:This workflow starts with task initializ→2:problem + Analysis: {analysis['output']}; 1:professional Python programmer→2:problem + Analysis: {analysis['output']}
- wf 31: net +0.071 (G✓M✗ 0.303, M✓G✗ 0.232), pass 0.495, n_nodes 4, edges 6, depth 3, sinks=['Several answers have been generated to a']
  - 0:This workflow starts with task initializ→1:problem initialization; 0:This workflow starts with task initializ→2:professional Python programmer; 0:This workflow starts with task initializ→3:Several answers have been generated to a; 1:problem initialization→2:professional Python programmer; 1:problem initialization→3:Several answers have been generated to a; 2:professional Python programmer→3:Several answers have been generated to a
- wf 29: net +0.061 (G✓M✗ 0.152, M✓G✗ 0.091), pass 0.354, n_nodes 2, edges 1, depth 1, sinks=['problem initialization']
  - 0:This workflow starts with task initializ→1:problem initialization

### Reason-GD: within-multiset effect of the sink-node role(s) (task- and multiset-adjusted)

`true` = mean adjusted pass rate; `dg_both`/`mlp` = mean adjusted logit. Groups with ≥5 graphs.

| sink_roles                                                                               |   n |   true |   dg_both |    mlp |
|:-----------------------------------------------------------------------------------------|----:|-------:|----------:|-------:|
| ('excellent critic',)                                                                    |  16 | -0.036 |    -0.156 |  0.009 |
| ('knowlegable expert in question answering',)                                            |   7 | -0.011 |    -0.094 | -0.015 |
| ('mathematician who is good at math games',)                                             |  10 |  0.001 |     0.032 |  0.003 |
| ('You are a doctor and come up with creati',)                                            |  15 |  0.004 |     0.028 |  0.001 |
| ('psychologist',)                                                                        |  23 |  0.005 |     0.02  |  0.002 |
| ('You are good at computer science, engine',)                                            |  18 |  0.006 |     0.034 |  0     |
| ('You are good at law, politics, and histo',)                                            |  17 |  0.007 |     0.024 | -0.004 |
| ('You are good at economics, finance, and ',)                                            |  24 |  0.01  |     0.055 |  0     |
| ('You research and analyze cultural, econo',)                                            |  14 |  0.014 |     0.027 | -0.005 |
| ('You are good at computer science, engine', 'You are good at law, politics, and histo') |   5 |  0.016 |     0.039 | -0.005 |

Kruskal-Wallis test of the true adjusted pass rate across sink-role groups: p = 8.44e-07

Spearman over sink-role groups, true vs dg_both: 0.65

### Reason-GD: example twin graphs (same agents, different wiring)

- **worse** wf 83: adj. pass -0.099 (raw 0.509, n=2400); dg_both adj. logit -0.278; mlp -0.053; sinks=['excellent critic'], depth=3, edges=5
  - 0:knowlegable expert in question answering→1:excellent critic; 2:mathematician who is good at math games→0:knowlegable expert in question answering; 2:mathematician who is good at math games→3:psychologist; 3:psychologist→0:knowlegable expert in question answering; 3:psychologist→1:excellent critic
- **better** wf 169: adj. pass +0.004 (raw 0.612, n=2400); dg_both adj. logit +0.106; mlp -0.178; sinks=['psychologist'], depth=3, edges=4
  - 0:knowlegable expert in question answering→3:psychologist; 1:excellent critic→2:mathematician who is good at math games; 1:excellent critic→3:psychologist; 2:mathematician who is good at math games→0:knowlegable expert in question answering
- **worse** wf 184: adj. pass -0.056 (raw 0.552, n=2400); dg_both adj. logit -0.088; mlp +0.038; sinks=['excellent critic'], depth=6, edges=19
  - 0:knowlegable expert in question answering→1:mathematician who is good at math games; 0:knowlegable expert in question answering→4:You are good at computer science, engine; 0:knowlegable expert in question answering→5:psychologist; 0:knowlegable expert in question answering→7:You are good at economics, finance, and ; 0:knowlegable expert in question answering→8:excellent critic; 1:mathematician who is good at math games→5:psychologist; 2:You are a doctor and come up with creati→3:You research and analyze cultural, econo; 2:You are a doctor and come up with creati→6:You are good at law, politics, and histo; 2:You are a doctor and come up with creati→8:excellent critic; 3:You research and analyze cultural, econo→0:knowlegable expert in question answering; 3:You research and analyze cultural, econo→1:mathematician who is good at math games; 3:You research and analyze cultural, econo→5:psychologist; 3:You research and analyze cultural, econo→6:You are good at law, politics, and histo; 3:You research and analyze cultural, econo→7:You are good at economics, finance, and ; 4:You are good at computer science, engine→5:psychologist; 4:You are good at computer science, engine→7:You are good at economics, finance, and ; 5:psychologist→7:You are good at economics, finance, and ; 6:You are good at law, politics, and histo→4:You are good at computer science, engine; 7:You are good at economics, finance, and →8:excellent critic
- **better** wf 180: adj. pass +0.047 (raw 0.655, n=2400); dg_both adj. logit +0.074; mlp +0.010; sinks=['You are good at economics, finance, and ', 'excellent critic'], depth=6, edges=16
  - 0:knowlegable expert in question answering→1:psychologist; 0:knowlegable expert in question answering→2:You research and analyze cultural, econo; 0:knowlegable expert in question answering→3:excellent critic; 0:knowlegable expert in question answering→4:You are a doctor and come up with creati; 0:knowlegable expert in question answering→7:mathematician who is good at math games; 1:psychologist→2:You research and analyze cultural, econo; 1:psychologist→4:You are a doctor and come up with creati; 1:psychologist→6:You are good at computer science, engine; 2:You research and analyze cultural, econo→4:You are a doctor and come up with creati; 2:You research and analyze cultural, econo→7:mathematician who is good at math games; 4:You are a doctor and come up with creati→7:mathematician who is good at math games; 5:You are good at law, politics, and histo→0:knowlegable expert in question answering; 5:You are good at law, politics, and histo→2:You research and analyze cultural, econo; 5:You are good at law, politics, and histo→6:You are good at computer science, engine; 6:You are good at computer science, engine→4:You are a doctor and come up with creati; 7:mathematician who is good at math games→8:You are good at economics, finance, and 

### Reason-AF: workflows with the largest GNN-over-MLP row gain

- wf 6: net +0.275 (G✓M✗ 0.394, M✓G✗ 0.120), pass 0.370, n_nodes 5, edges 4, depth 4, sinks=['please extract a short and concise answe']
  - 0:This workflow starts with task initializ→1:problem initialization; 1:problem initialization→2:Think step by step and solve the problem; 2:Think step by step and solve the problem→3:Review this solution.; 3:Review this solution.→4:please extract a short and concise answe
- wf 14: net +0.220 (G✓M✗ 0.264, M✓G✗ 0.044), pass 0.667, n_nodes 4, edges 3, depth 3, sinks=['please extract a short and concise answe']
  - 0:This workflow starts with task initializ→1:problem initialization; 1:problem initialization→2:Several answers have been generated to a; 2:Several answers have been generated to a→3:please extract a short and concise answe
- wf 10: net +0.214 (G✓M✗ 0.366, M✓G✗ 0.152), pass 0.605, n_nodes 6, edges 6, depth 5, sinks=['please extract a short and concise answe']
  - 0:This workflow starts with task initializ→1:Think step by step and solve the problem; 0:This workflow starts with task initializ→2:Generate a comprehensive solution based ; 1:Think step by step and solve the problem→2:Generate a comprehensive solution based ; 2:Generate a comprehensive solution based →3:Several answers have been generated to a; 3:Several answers have been generated to a→4:Review this solution for accuracy and co; 4:Review this solution for accuracy and co→5:please extract a short and concise answe
