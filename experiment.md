# GREPO capstone experiment plan

**Main question.** How much does learned graph message passing improve repository-level bug localization beyond semantic retrieval and supervised node scoring?

The initial GAT, UniXcoder and CodeRankEmbed runs are complete. Their scores still need to be entered below. Start with **Qwen3 dense retrieval, BM25 and a feature-only MLP**. These three comparisons help separate the effects of the embedding model, lexical matching and graph propagation.

## 1. Experiment roadmap

| ID | Experiment | Priority | Expected cost | What it tests |
|---|---|---|---|---|
| E1 | BM25 | High | Low | How far lexical matching gets us |
| E2 | Qwen3 dense retrieval | High | Low | How well the GNN's underlying embeddings rank nodes alone |
| E3 | MLP without message passing | High | One training run | Whether supervised node scoring explains the gain |
| E4 | GNN architecture comparison | High | Three training runs | Which neighborhood aggregation method works best |
| E5 | Edge type ablation | High | One run per edge type | Which relationships carry useful information |
| E6 | Candidate coverage | High | Low | How much ground truth the reranker can reach |
| E7 | Feature ablation | High | One run per feature group | How much the model depends on each input |
| E8 | BM25 + Qwen3 hybrid | Medium | Low | Whether lexical and semantic signals complement each other |
| E9 | Neighborhood radius | Medium | Low to high | How graph context changes accuracy and cost |
| E10 | Personalized PageRank | Medium | Low to medium | Whether graph propagation helps without supervision |
| E11 | Training data scaling | Optional | Three or more training runs | How repository diversity and data volume affect transfer |
| E12 | Efficiency | Medium | Low | Runtime, memory and cost per issue |
| E13 | Bug complexity | High | Low | Which kinds of fixes benefit from graph context |
| E14 | Qualitative case studies | High | Low | How graph connections help or mislead the model |

### Suggested run order

1. **Use existing results first.** Save the exact configurations and issue-level predictions from the three completed runs. Check candidate coverage and identify any differences in evaluated issue IDs.
2. **Run retrieval baselines.** Start with Qwen3 and BM25. Save rankings so hybrid fusion and error analysis can reuse them. Add Personalized PageRank if time permits.
3. **Run seven core neural experiments.** Train the MLP, GCN, GraphSAGE, GATv2, GAT without similarity, GAT without call edges and GAT without containment edges. This budget assumes one seed per configuration and reuses the completed GAT run.
4. **Check robustness.** Repeat the main neural comparisons with multiple seeds. Add inheritance, neighborhood radius and training data scaling experiments as compute permits.
5. **Explain the results.** Report efficiency, analyze single-file and multi-file fixes, and illustrate three contrasting issues.

## 2. Common evaluation protocol

### Fixed repository split

| Partition | Repositories | Usage |
|---|---:|---|
| [Training](configs/repos/manual_train_59.txt) | 59 | Fit supervised models and select hyperparameters |
| [Held-out evaluation](configs/repos/manual_eval_9.txt) | 9 | Measure transfer to unseen repositories |

The nine evaluation repositories are dvc, geopandas, streamlink, networkx, pydicom, sqlfluff, poetry, urllib3 and shapely.

- Reuse all eligible test issues from the completed manual runs. Match records by **repository and issue ID**. Report missing or failed issues explicitly.
- Keep the nine test repositories out of training and checkpoint selection. For new tuning, reserve the latest 20% of issues within each training repository for validation. Record whether ordering uses creation time or issue ID. After choosing settings, refit on all eligible training issues for the fixed epoch budget.
- Use the same issue text or query rewrites for comparable methods. Document any model-specific query prompts, truncation and score aggregation.
- Restrict predictions to functions and classes present at the issue's historical snapshot. Use the same node IDs and snapshot convention across methods.
- For end-to-end comparisons, search the full eligible snapshot or run the method's normal candidate generator. For controlled ranking comparisons, give every method the **same candidate set**.
- Use the full ground-truth set for scoring. A modified node missing from the candidate set remains in the denominator.

### Metrics

For issue $q$, let $G_q$ be its set of modified functions and classes and $P_{q,K}$ its top $K$ predicted nodes. GREPO's Hit@K gives partial credit for multi-location fixes.

$$
\mathrm{Hit@K}(q) = \frac{|G_q \cap P_{q,K}|}{|G_q|}
$$

Report Hit@1, Hit@5, Hit@10 and Hit@20 as percentages. Average the per-issue scores across all eligible test issues. Also show per-repository scores and label any equally weighted average across repositories separately. A fix with three modified functions and two in the top ten scores 66.67% at Hit@10.

Use **Hit@10** as the primary comparison metric. Report score differences in percentage points. Where possible, calculate paired 95% bootstrap confidence intervals by resampling matched issues within repositories. For repeated neural runs, report the seed list, mean and standard deviation separately.

The [GREPO paper](https://arxiv.org/html/2602.13921v1#S5.SS1) defines the metric. Our manual split differs from the paper's repository selection, so compare methods on our split and keep published scores separate.

## 3. RQ1 — How effective are GNNs compared with retrieval baselines?

### End-to-end results

An em dash indicates a score that has yet to be entered.

| Method | Status | Hit@1 | Hit@5 | Hit@10 | Hit@20 |
|---|---|---:|---:|---:|---:|
| BM25 | Planned | — | — | — | — |
| UniXcoder | Run complete | — | — | — | — |
| CodeRankEmbed | Run complete | — | — | — | — |
| Qwen3-Embedding-8B | Planned | — | — | — | — |
| BM25 + Qwen3 | Planned | — | — | — | — |
| Qwen3 + Personalized PageRank | Planned | — | — | — | — |
| GAT pipeline | Run complete | — | — | — | — |

### E1. BM25

Reuse the raw Arrow tables under `01_graph_construction/savedata/repos/<repo>/`. Construct one document per node from its path, name and code attributes. Split snake_case and camelCase identifiers while retaining the original identifiers. Compute document frequencies using the historical snapshot so future versions cannot affect scores. Record tokenization, BM25 parameters and how multiple query rewrites are combined.

### E2. Qwen3 dense retrieval

Reuse the released code and query embeddings. Score every eligible node by cosine similarity and take the highest score across query rewrites, matching the current dense retrieval protocol. Record any difference between this similarity calculation and the actual feature used by GAT.

Run Qwen3 twice using the same embeddings. First rank the full snapshot, then rank only the GAT candidates. The first run measures retrieval quality. The second provides the baseline for isolating reranking gains.

### E8. Hybrid retrieval

Combine BM25 and Qwen3 using reciprocal rank fusion. Use one-based ranks and give a node zero contribution from a list where it is absent.

$$
\mathrm{RRF}(v) = \sum_{m \in \{\mathrm{BM25},\mathrm{Qwen3}\}}
\frac{1}{60 + \mathrm{rank}_m(v)}
$$

Save a deeper ranking than the final top 20 for fusion. Record the chosen depth and keep it fixed across issues.

### E10. Personalized PageRank

Initialize a nonnegative, normalized restart distribution $s$ from semantic retrieval scores. Propagate relevance over the historical repository graph using a row-normalized transition matrix $P$.

$$
p^{(t+1)} = \alpha s + (1-\alpha)P^\top p^{(t)}
$$

Record the restart probability, edge directions, handling of nodes with no outgoing edges and stopping criterion. Rank only eligible functions and classes. Compare with Qwen3 to estimate the contribution of graph propagation without training.

## 4. RQ2 — Which neural architecture works best?

### E3. Feature-only MLP

Score each candidate independently using a feedforward network with a hidden layer, ReLU and a scalar output. Use the same node features, candidate nodes, ranking loss, negative sampling and training issues as GAT. Match parameter counts where practical and report the remaining difference.

The **GAT versus MLP** comparison is the main test of learned message passing. The MLP can still benefit from graph-based candidate extraction, so describe the result as a comparison of rerankers.

### E4. Controlled architecture comparison

| Method | Scoring mechanism | Parameters | Hit@1 | Hit@5 | Hit@10 | Hit@20 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3 on GAT candidates | Semantic similarity | — | — | — | — | — |
| MLP | Independent node scoring | — | — | — | — | — |
| GCN | Normalized neighbor aggregation | — | — | — | — | — |
| GraphSAGE | Neighborhood aggregation | — | — | — | — | — |
| GIN (optional) | Sum aggregation with an MLP | — | — | — | — | — |
| GAT | Attention-weighted aggregation | — | — | — | — | — |
| GATv2 | Dynamic attention | — | — | — | — | — |

Start with 10 epochs, hidden dimension 128, four graph layers, learning rate 0.0001 and ranking loss. Verify these against the completed GAT run's configuration before launching additional jobs. Keep candidate extraction, optimizer, issue budget, seeds and evaluation protocol fixed. Record any necessary architecture-specific changes.

## 5. RQ3 — Which graph components contribute to accuracy?

### E5. Edge type ablation

Extract the same candidate subgraphs for every variant. Remove the selected edges **after extraction**, including corresponding inverse edges, then retrain. Confirm the edge IDs in the graph schema and retain a consistent self-loop policy.

| Variant | Hit@5 | Hit@10 | Hit@20 | Change in Hit@10 (pp) |
|---|---:|---:|---:|---:|
| Full GAT | — | — | — | 0.00 |
| Without containment | — | — | — | — |
| Without calls | — | — | — | — |
| Without inheritance | — | — | — | — |
| Without inter-node edges | — | — | — | — |

### E6. Candidate coverage

Let $C_q$ be all candidates available to the reranker. Measure how much of the actual fix the reranker could possibly retrieve.

$$
\mathrm{Coverage}(q) = \frac{|G_q \cap C_q|}{|G_q|}
$$

For example, retrieving three of four modified nodes gives 75% coverage. If the top five contain two, Hit@5 is 50%. Among the three reachable nodes, conditional recall is 66.67%. Report the fraction of issues with zero coverage separately because their conditional recall is undefined.

Inspect existing evaluation outputs before rerunning extraction. Confirm that the recorded coverage refers to the complete candidate set used for scoring.

| Repository | Issues | Coverage | Hit@5 | Hit@10 | Hit@20 |
|---|---:|---:|---:|---:|---:|
| dvc | — | — | — | — | — |
| geopandas | — | — | — | — | — |
| streamlink | — | — | — | — | — |
| networkx | — | — | — | — | — |
| pydicom | — | — | — | — | — |
| sqlfluff | — | — | — | — | — |
| poetry | — | — | — | — | — |
| urllib3 | — | — | — | — | — |
| shapely | — | — | — | — | — |
| Overall | — | — | — | — | — |

### E7. Feature ablation

Remove one feature group at a time and retrain. Start with query-code similarity and anchor indicators. Test node types, edge types and temporal features only when the completed model actually uses them.

| Variant | Candidates fixed? | Coverage | Hit@10 | Change in Hit@10 (pp) |
|---|---|---:|---:|---:|
| Full GAT | Yes | — | — | 0.00 |
| Without similarity features | Yes | — | — | — |
| Without anchor indicators | Yes | — | — | — |
| Without node type features | Yes | — | — | — |
| Without edge type features | Yes | — | — | — |
| Without temporal candidate generation | No | — | — | — |
| Without semantic candidate generation | No | — | — | — |

The last two rows change candidate generation. Interpret their scores alongside coverage because a missing candidate cannot be recovered through reranking.

### E9. Neighborhood radius

Vary the number of hops from the same anchors. Hold graph depth, extraction policy and maximum subgraph size constant. Record how often the size cap is reached.

| Radius | Mean nodes | Coverage | Hit@10 | Peak VRAM | Time per issue |
|---|---:|---:|---:|---:|---:|
| 0 hops, anchors only | — | — | — | — | — |
| 1 hop | — | — | — | — | — |
| 2 hops | — | — | — | — | — |
| 3 hops | — | — | — | — | — |

Start with one fixed checkpoint to measure inference sensitivity. Label those results separately from variants retrained at each radius.

## 6. RQ4 — When does graph reasoning help?

### E11. Training data scaling

Use nested subsets of the 59 training repositories, chosen with a recorded random seed. Keep the nine test repositories fixed. Report both issue counts and optimizer steps so increased training volume is visible alongside repository diversity.

| Training repositories | Training issues | Optimizer steps | Hit@5 | Hit@10 | Hit@20 |
|---:|---:|---:|---:|---:|---:|
| 5 | — | — | — | — | — |
| 15 | — | — | — | — | — |
| 30 | — | — | — | — | — |
| 59 | — | — | — | — | — |

### E12. Computational efficiency

Separate one-time embedding or indexing work from query-time ranking. Record hardware, batch size and caching policy. For released Qwen3 embeddings, mark the original generation cost as unavailable unless measured.

| Method | Training time | Encoding or indexing time | Ranking time per issue | Peak VRAM | Modal cost |
|---|---:|---:|---:|---:|---:|
| BM25 | N/A | — | — | N/A | — |
| UniXcoder | N/A | — | — | — | — |
| CodeRankEmbed | N/A | — | — | — | — |
| Qwen3 | N/A | — | — | — | — |
| GAT | — | — | — | — | — |

### E13. Bug complexity

Group the same issues independently by number of changed nodes and by number of distinct changed file paths. Use the ground-truth nodes for grouping. Report the issue count in every group, and use a prespecified dense baseline such as Qwen3.

| Group | Issues | Dense Hit@10 | GAT Hit@10 | GAT minus dense (pp) |
|---|---:|---:|---:|---:|
| 1 modified node | — | — | — | — |
| 2–3 modified nodes | — | — | — | — |
| 4–5 modified nodes | — | — | — | — |
| 6 or more modified nodes | — | — | — | — |
| Single-file fix | — | — | — | — |
| Multi-file fix | — | — | — | — |

For issues with more than ten changed nodes, even a perfect ranking cannot reach 100% Hit@10. Interpret the results alongside the per-issue ceiling $\min(10, |G_q|)/|G_q|$.

### E14. Case studies

Select one issue from each group below using a reproducible rule, such as the lowest issue ID in a prespecified repository order. Define a successful localization for these examples as retrieving at least one changed node in the top ten. Keep fractional Hit@10 for the quantitative results.

1. GAT retrieves a changed node and dense retrieval misses all of them.
2. Both methods retrieve a changed node.
3. Dense retrieval retrieves a changed node and GAT misses all of them.

For each case, show the repository, issue ID, a short issue description, ground truth, top predictions and a small graph visualization. Distinguish failures caused by missing candidates from failures caused by ranking. Treat individual examples as illustrations of the aggregate findings.

## 7. Reproducibility checklist

- [ ] Record the source revision, model checkpoints, configuration, seeds and split files.
- [ ] Export repository and issue IDs, ground-truth node IDs, candidates, ranked predictions and scores.
- [ ] Verify that all compared methods use the same eligible issues and historical snapshots.
- [ ] Report per-repository metrics, overall means, missing predictions and paired differences.
- [ ] Record runtime, peak memory, hardware, cache status and total cost.
- [ ] Separate completed runs, planned runs and exploratory analyses in the final report.

Useful project entry points include the [training notebook](modal.ipynb), [dense retrieval notebook](dense_retrieval.ipynb), [retrieval evaluator](tools/dense_retrieval.py) and [GNN trainer](GNN_Joint_Train/bugloc_trainer.py).
