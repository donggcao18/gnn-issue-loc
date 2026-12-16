# Repository-Level Bug Localization with Graph Neural Networks

*An evaluation of dense retrieval and graph attention on unseen Python repositories*

## Scope and structure

**Primary question.** On repositories excluded from supervised training, how much of a bug fix does a graph attention network (GAT) recover within ten predictions compared with dense retrieval?

Use the organization of the [GREPO paper](GREPO.md) within the [six-chapter report](document/Report.tex). Wang et al. introduce a benchmark. This report evaluates two approaches on a repository-disjoint subset of that benchmark. The main evidence is the difference in mean Hit@10 on matched issues. A separate comparison with independent node scoring can test the contribution of message passing.

Target **12–15 pages** of main text, including figures and tables, in the current single-column format. Allow approximately 3,200–3,900 words. Keep the abstract, front matter, references and appendix outside this estimate.

| Chapter | Pages | Content | Corresponding GREPO sections |
|---|---:|---|---|
| [1. Introduction](document/content/Chapter1.tex) | 1 | Motivation, question and contribution | §1 |
| [2. Related Work](document/content/Chapter2.tex) | 1–2 | Localization benchmarks and ranking methods | §2 |
| [3. Problem Formulation and Data](document/content/Chapter3.tex) | 2 | Prediction targets, graph and repository split | §§3–4.2 |
| [4. Methods](document/content/Chapter4.tex) | 3–4 | Dense retrieval, candidate extraction and GAT scoring | §§3, 4.3 and Appendix H |
| [5. Experiments](document/content/Chapter5.tex) | 4–5 | Protocol, main comparison, ablations and limitations | §§5.1, 5.2 and 5.4 |
| [6. Conclusion](document/content/Chapter6.tex) | 1 | Principal finding, scope and next experiment | §6 |

Use short paragraphs with one purpose each. Define notation once, introduce each figure where it supports the argument, and discuss only the comparisons needed to interpret each table. Reserve implementation details for the appendix. Use “we” for the team's experimental choices and cite GREPO for the released data, features and model.

## Abstract

Write one paragraph of 120–150 words after completing Table 2. Use the following draft as a guide. Bracketed fields are placeholders throughout the plan.

> Repository-level bug localization ranks code entities according to their relevance to a reported defect. We investigate whether graph-based reranking improves function- and class-level localization on Python repositories excluded from supervised training. Using GREPO, we partition 68 repositories into 59 training and nine evaluation repositories. We compare dense retrieval over historical code snapshots with a graph attention network that scores candidates in neighborhoods of issue-specific anchors. We measure the mean fraction of modified entities recovered within a fixed prediction budget. Across [N matched issues], the graph model achieves [GAT Hit@10]% at ten predictions, compared with [baseline Hit@10]% for [retrieval method]. [State one finding from a controlled comparison or error analysis.] [Conclude with the implication supported by these results.]

**Keywords** — Bug localization, code retrieval, graph attention networks, GREPO.

## 1. Introduction

**Paragraph 1 — Motivation.** Begin with the task and the difficulty of localizing changes across related definitions. A concise opening would be “Bug reports often describe an observable failure without naming the functions responsible for it. Even when a report identifies the affected operation, the corresponding patch may modify several interacting definitions.”

**Paragraph 2 — Research question.** Dense retrieval ranks definitions by their similarity to the report. A repository graph also represents dependencies between definitions. Explain why those dependencies may help recover indirectly described locations, then ask whether this advantage persists on unseen repositories.

**Paragraph 3 — Contribution.** Identify the repository-disjoint evaluation, the implementation of full-snapshot retrieval and the comparison with GREPO's GAT pipeline. End with the main quantitative finding from §5.2 once available. Introduce ablations only if they appear in the results.

Omit the opening GeoPandas walkthrough, the chapter roadmap and the separate list of four research questions. A single motivating question can carry the introduction.

## 2. Related Work

### 2.1 Bug localization benchmarks

Use one paragraph to distinguish file-level localization, function- and class-level localization, and end-to-end issue resolution. Explain why GREPO's historical graphs and patch labels support evaluation at the definition level. Cite Wang et al. and one relevant benchmark study. Leave collection procedures and counts to Chapter 3.

### 2.2 Retrieval and graph-based localization

Use two paragraphs. First, place lexical matching and frozen code encoders in the context of issue-based retrieval. Cite UniXcoder and CodeRankEmbed where introduced. Then distinguish graph traversal from learned neighborhood aggregation, citing the GAT and GREPO papers. Close with the reason for a controlled comparison. Candidate selection and supervised scoring can both change the final ranking.

Use the [bibliography](document/Refs/references.bib) for citations. Omit the BM25 derivation, a general neural network tutorial and separate summaries of each related system.

## 3. Problem Formulation and Data

### 3.1 Task definition

Define an issue $q$ by its title and initial description, together with the repository at the base commit of the linked fix. The output is a ranked list of functions and classes. Let $G_q$ be the set of distinct modified definitions mapped to that pre-fix snapshot. State that GREPO derives the labels from the patch and the query rewrites from the issue. The patch is used for supervision and evaluation.

### 3.2 Repository graph

Describe the versioned graph in one paragraph. Directories and files provide structural context. Classes and functions are the target entities. Containment, call and inheritance edges specify how information can pass between them. Explain in one sentence how node lifetimes determine which version is active.

> **[FIGURE 1 — Insert a repository graph and its patch labels here]**
>
> Show a small pre-fix graph with a file, a class and several functions. Label the relations, distinguish the prediction targets and mark the changed definitions in a separate evaluation panel.
>
> *Proposed caption.* A repository graph at the base commit of a bug fix. The linked patch identifies the function and class nodes used as evaluation labels.

### 3.3 Repository-disjoint split

Introduce the source benchmark in one sentence, with **47,294 tasks across 86 Python repositories**. Explain that the project selected 68 repositories from the available pool and reserved nine entire repositories for evaluation. Give the selection criteria briefly and place the repository names and exclusions in the appendix. GREPO §5.1 uses a chronological 80/20 split and also evaluates transfer with nine repositories withheld. Our evaluation uses a different repository selection and includes all eligible issues in each held-out repository.

**Table 1. Composition of the experimental subset.**

| Partition | Repositories | Eligible issues |
|---|---:|---:|
| Training | 59 | 15,570 |
| Evaluation | 9 | 6,228 |
| Total | 68 | 21,798 |

These counts follow the [training list](../configs/repos/manual_train_59.txt), [evaluation list](../configs/repos/manual_eval_9.txt) and saved split records checked with the [data summary script](analysis/summarize.py). They describe eligibility. Report the number of matched predictions separately in Chapter 5. One sentence on the median of four modified nodes per test issue motivates partial credit.

## 4. Methods

### 4.1 Overview

Introduce the two ranking procedures in one paragraph. Both use an issue and repository data. Dense retrieval scores eligible definitions directly. The GAT pipeline first extracts a candidate subgraph and then scores its nodes.

> **[FIGURE 2 — Insert the two ranking pipelines here]**
>
> Start with the issue, rewrites and repository. Show the upper branch as frozen encoding, cosine similarity and ranking. Show the lower branch as anchor selection, neighborhood extraction, query–node features and GAT scoring. Connect both rankings to the same evaluation labels. Mark trainable components and keep the patch outside both inference paths.
>
> *Proposed caption.* Dense retrieval scores definitions in the historical snapshot. Graph reranking scores an issue-specific subgraph extracted around anchor nodes.

### 4.2 Dense retrieval

Describe [UniXcoder and CodeRankEmbed evaluation](../tools/dense_retrieval.py) in two paragraphs. Construct node documents from paths, names and code. Encode documents and query rewrites with the same frozen encoder for each baseline. Rank active functions and classes by the maximum cosine similarity across rewrites. Give this score in one equation. Move prompts, pooling, sequence limits and batching to the appendix.

### 4.3 Candidate extraction and node features

Describe the union of one-hop neighborhoods around extracted and inferred anchors in the standard runs. Denote the resulting candidate set by $C_q$. Explain that a target omitted at this stage cannot be recovered by the reranker. State the actual node filters in §5.1.

Define the six input features in one display, following the [feature builder](../GNN_Joint_Train/bugloc_subgraph.py).

$$
x_v = [z_v^\top u_1,\ldots,z_v^\top u_5,\mathbf{1}(v\in A_q)]^\top .
$$

Here $z_v$ and $u_j$ are the released Qwen3 embeddings of node $v$ and rewrite $j$, and $A_q$ is the anchor set. Specify zero padding for missing rewrites. Keep these dot products distinct from the normalized retrieval score.

### 4.4 Graph attention and training

Use one paragraph for relation-aware attention, aggregation over incoming neighbors and the scalar scoring head. Use a second paragraph for the [pairwise ranking loss](../GNN_Joint_Train/bugloc_query.py). Give the single-pair expression $\max(0,1-f_p+f_n)$ for a labeled candidate $p$ and an unlabeled candidate $n$. Explain that issues with no positive candidate supply no training pairs but still contribute to evaluation.

If a feature-only multilayer perceptron (MLP) is evaluated, define it here as an independent scorer on the same six inputs. Leave layer dimensions and optimizer settings to the experimental protocol or appendix.

## 5. Experiments

### 5.1 Experimental settings

**Protocol.** Identify the checkpoint and training settings for GAT A and B. Both use four attention layers, four heads and ten epochs. A uses a learning rate of $10^{-5}$ and ten issues per optimizer update. B uses $10^{-4}$ and one issue per update. Report the two configurations together because both settings vary. Specify the primary run independently of test scores.

**Comparability.** Match predictions by repository and issue ID. Record [matched issue count], [missing issues by method] and [primary GAT configuration]. Dense retrieval restricts predictions to active functions and classes. The saved GAT runs disable strict temporal filtering. Only the inferred-anchor branch applies the final function and class filter. Disclose these differences before interpreting the pipeline comparison.

**Metric.** Let $T$ be the matched test issues and $P_{q,K}$ the first $K$ predictions. Following GREPO §5.1, report mean per-issue recall as a percentage.

$$
\mathrm{Hit@}K = \frac{100}{|T|}\sum_{q\in T}
\frac{|P_{q,K}\cap G_q|}{|G_q|},\qquad K\in\{1,5,10,20\}.
$$

Use **Hit@10** as the primary measure. Count every label in the denominator, including labels outside the candidate graph. Express score differences in percentage points (pp).

### 5.2 End-to-end localization

**Table 2. Mean recall (%) on [N] matched issues from [R] held-out repositories.**

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 |
|---|---:|---:|---:|---:|
| UniXcoder | — | — | — | — |
| CodeRankEmbed | — | — | — | — |
| GAT A | — | — | — | — |
| GAT B | — | — | — | — |

Here and below, **—** marks a result awaiting insertion. Add BM25 or full-snapshot Qwen3 only when evaluated on the same issues. Use the project's measurements throughout. The paper's Table 3 uses a different evaluation population.

**Result paragraph.** “On [N] matched issues, [primary GAT] recovered [X]% of modified definitions within ten predictions, averaged across issues. The strongest retrieval baseline, [method], achieved [Y]%, yielding a difference of [signed X − Y] percentage points. [Describe whether the relative ranking changes at another cutoff or across repositories.]”

Follow with one sentence interpreting the comparison at the pipeline level. If independent scoring results are available, report [MLP Hit@10]%, [matched GAT Hit@10]% and [GAT − MLP] pp on identical candidates, features, training issues and loss. Reserve any claim about learned propagation for this comparison.

### 5.3 Feature ablation

Use the [E7 experiments](../runs/modal_e7_kaggle.ipynb) to examine the contribution of the similarity features and anchor indicator. State whether each variant was retrained or masked at inference. Keep candidate IDs fixed and identify the reference configuration.

**Table 3. Effect of node features on localization. Changes are relative to the full model.**

| Variant | Hit@5 (%) | Hit@10 (%) | Hit@20 (%) | Δ Hit@10 (pp) |
|---|---:|---:|---:|---:|
| Full GAT [configuration] | — | — | — | Reference |
| Without query–node similarities | — | — | — | — |
| Without the anchor indicator | — | — | — | — |

**Result paragraph.** “Removing the similarity features changed Hit@10 by [signed difference] pp. Removing the anchor indicator changed it by [signed difference] pp. [Interpret the relative sensitivity of the scorer to these inputs.]” Removing the indicator retains the anchors used for extraction.

### 5.4 Neighborhood radius and candidate coverage

Follow the [E9 protocol](../runs/modal_e9_kaggle.ipynb). Vary the extraction radius from zero to three hops with one checkpoint and a fixed number of GAT layers. Radius zero retains anchors alone. Define coverage as the mean of $|C_q\cap G_q|/|G_q|$ over issues, expressed as a percentage. Compute it from complete candidate sets.

**Table 4. Candidate coverage, localization and evaluation time at a fixed checkpoint [ID].**

| Radius | Mean nodes | Coverage (%) | Hit@10 (%) | Seconds/issue |
|---|---:|---:|---:|---:|
| 0 hops | — | — | — | — |
| 1 hop | — | — | — | — |
| 2 hops | — | — | — | — |
| 3 hops | — | — | — | — |

**Result paragraph.** “Increasing the radius from [a] to [b] hops changed mean coverage from [X]% to [Y]% and Hit@10 from [U]% to [V]%. [Explain how the change in accessible targets relates to ranking quality and evaluation time.]” Report the node cap and [fraction of issues reaching it] if relevant. This experiment measures sensitivity to the candidate graph at inference.

### 5.5 Discussion and limitations

Use two short paragraphs. First, interpret the main result in light of candidate coverage and patch size. For the full set of 6,228 issues, 1,360 fixes contain more than ten labels. Even perfect ranking would therefore yield at most 88.43% mean Hit@10. Recompute this bound for any smaller matched set. Keep it separate from measured model scores.

Second, address the manual selection of Python projects, patch edits as a proxy for fault locations and the candidate eligibility differences in §5.1. Explain how each affects the scope of the conclusion. Include a case study only if issue-level predictions support it.

## 6. Conclusion

Write one paragraph of 120–160 words. Restate the evaluation population, give the signed Hit@10 difference and summarize the most informative controlled result. End with one improvement motivated by the evidence, such as a common historical filter or a matched independent scorer. Avoid a second summary of the method.

> **[CONCLUSION — Insert the main finding]**
>
> “Across [R] held-out repositories, [primary GAT] achieved [X]% mean Hit@10, compared with [Y]% for [baseline]. [State what the feature or radius comparison establishes.] [Identify the principal limitation and the experiment that would resolve it.]”

## Appendix and completion notes

- **Appendix A — Reproducibility.** List repository membership and exclusions, encoder revisions, run IDs, hyperparameters, seed, hardware and checkpoint selection. Keep the main text independent of notebook and file names.
- **Appendix B — Supplementary results.** Reserve space for [per-repository Hit@10], [Hit@10 by fix size] and [resource measurements]. If useful, add **[FIGURE A1 — GeoPandas record 127]** with the labeled nodes, candidate membership and observed ranks. Caption it “Candidate inclusion and predicted ranks for the modified definitions in GeoPandas record 127.”
- **Result entry.** The existing [Results.tex](document/content/Results.tex) contains placeholders for the main comparison, ablations and supplementary tables. When revising the manuscript, align those rows with the evaluated methods and add Table 4 for the radius study. Use [experiment.md](../experiment.md) to distinguish proposed experiments from completed runs.
- **Final edit.** Fill Table 2 first and reuse its exact comparison in the introduction, abstract and conclusion. Retain §§5.3–5.4 only for experiments with verified results. Remove unused slots, check figure attribution and update cross-references before submission.
