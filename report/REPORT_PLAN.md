# Repository-Level Bug Localization with Graph Neural Networks

**Proposed subtitle**  
An evaluation of retrieval and graph reranking on unseen Python repositories

**Central question**  
When a developer reports a bug in an unfamiliar repository, how much does passing information between connected code locations improve the ranking of likely fixes?

Open with one issue, follow it through the data and model, and return to its predictions in the results. This gives the reader a concrete way to distinguish three possible sources of success. The issue text may identify the right code directly, the graph may bring a relevant neighbor into the candidate set, or a learned model may move that neighbor into the top ten.

## Report at a glance

Keep the six chapter files in the [HUST template](document/Report.tex). The suggested **26–32 pages** cover the main text, including figures and tables. Adjust the length to the evidence available.

| Chapter | Pages | Question for the reader | Main exhibit |
|---|---:|---|---|
| [1. Introduction](document/content/Chapter1.tex) | 2–3 | What would useful localization look like? | A real issue and its fix |
| [2. Background and Related Work](document/content/Chapter2.tex) | 3–4 | How can text and code structure guide a search? | Comparison of method families |
| [3. GREPO Data and Repository Split](document/content/Chapter3.tex) | 4–5 | What can a model see, and what counts as a correct answer? | Snapshot diagram and split statistics |
| [4. Retrieval and Graph Reranking](document/content/Chapter4.tex) | 7–8 | How does each method turn an issue into a ranking? | Pipeline diagram and worked example |
| [5. Experiments and Error Analysis](document/content/Chapter5.tex) | 8–10 | Which method works best, and what explains the difference? | Two comparison tables and case studies |
| [6. Conclusion and Future Work](document/content/Chapter6.tex) | 2 | What does the evidence support? | Answers to the research questions |

The reference report *Nhom01_KHDL_report.pdf* gives separate space to shared data, implementation, evaluation, a demonstration and team contributions. Use that sequence within the HUST format. Put the implementation in §4.6, use issue-level predictions as the demonstration in §5.7, and place the contribution table after Chapter 6.

## Front matter

- **Cover.** Retain the HUST logo and layout. Replace the previous project's title and keywords. Confirm the Deep Learning course code, class, semester, instructor, group, authors and submission date before publication. The existing [course details](document/includes/course-info.tex), [cover](document/includes/document-header.tex), [instructor](document/includes/teacher-info.tex) and [PDF metadata](document/includes/metadata.tex) belong to the template.
- **Abstract.** Write 150–200 words after the results are verified. Give the task, the 59/9 repository split, the methods compared, one quantitative Hit@10 difference in percentage points and the main limitation. Use the strongest claim supported by the comparisons below.
- **Contents, figures and tables.** Keep the automatic lists. Define GREPO, GNN, GAT and MLP at first use.

## 1. Introduction

**1.1 Motivation and running example.** Choose a held-out issue whose symptom appears in one function and whose patch touches a helper. Show the short issue text, the relevant call and the changed function. Explain how a ranked list could reduce the amount of code a developer must inspect. Use the patch only to illustrate the answer.

**1.2 Task and scope.** Given an issue and a pre-fix repository snapshot, rank functions and classes by their likelihood of being changed in the fix. Explain why a single issue may have several correct locations. The study ends at localization. Patch generation and execution are outside its scope.

**1.3 Research questions.** Introduce the four questions in this order. Reuse their numbering in Chapters 5 and 6.

| ID | Research question | Evidence needed |
|---|---|---|
| RQ1 | How well does the GAT pipeline perform against retrieval on unseen repositories? | End-to-end Hit@K on matched issues |
| RQ2 | What does learned message passing add beyond scoring each candidate independently? | GAT and a feature-only MLP on identical candidates and inputs |
| RQ3 | Which graph relations and node features matter? | Retrained variants removing one component at a time |
| RQ4 | When does graph context help or hurt? | Candidate coverage, fix size, repository differences and examples |

**1.4 Contributions and organization.** Credit GREPO for the benchmark, released artifacts and original model. Identify the team's work on repository selection, running the pipeline, implementing retrieval baselines and analyzing predictions. Include only work the team completed. End with a short guide to Chapters 2–6.

## 2. Background and Related Work

**2.1 Issue-based bug localization.** Distinguish ranking files from ranking functions and classes. Contrast evaluation on future issues from familiar repositories with transfer to unseen repositories. Explain why results from different splits cannot be compared directly.

**2.2 Lexical and dense retrieval.** Use one issue phrase and code identifier to explain when token overlap helps BM25 and when embeddings might bridge a vocabulary gap. Introduce UniXcoder, CodeRankEmbed and the released Qwen3 embeddings. Explain what a frozen encoder means for this project.

**2.3 Code graphs and message passing.** Draw a file containing two functions with one calling the other. Explain how containment, calls and inheritance give different neighborhoods. Introduce neighborhood aggregation and attention. Motivate an MLP that receives the same features but scores each node independently.

**2.4 GREPO and related studies.** Compare the [original GREPO study](https://arxiv.org/abs/2602.13921) and relevant localization studies by prediction unit, inputs, supervision, search space, split and metric. End by stating which comparison would isolate the effect of learned message passing. Reserve the project's own scores for Chapter 5.

## 3. GREPO Data and Repository Split

**3.1 From issue to labeled example.** Show an issue ID, title and description, query rewrites, snapshot time, linked pull request and changed node IDs. Draw a timeline separating inputs available at prediction time from labels derived from the later fix. Explain why a changed node is an imperfect proxy for the root cause.

**3.2 Historical graph and shared inputs.** Describe directories, files, classes and functions, their relations, and how node lifetimes identify the snapshot. Include a compact table mapping each artifact to its consumer. Dense retrieval reads node text. GAT uses graph neighborhoods, anchor IDs and released query and code embeddings. Both use the issue records and patch labels.

**3.3 Repository selection and issue eligibility.** Show the selection as a flow diagram. The full benchmark contains 47,294 tasks in 86 repositories. The project starts from the [79-repository pool](../configs/repos/repos_train_swe_bench_holdout.txt), removes the [11 exclusions](../exclude.txt), and assigns the remaining 68 repositories to disjoint lists.

| Partition | Repositories | Use |
|---|---:|---|
| [Training](../configs/repos/manual_train_59.txt) | 59 | All eligible issues for the manual GAT training run |
| [Test](../configs/repos/manual_eval_9.txt) | 9 | All eligible issues from dvc, geopandas, streamlink, networkx, pydicom, sqlfluff, poetry, urllib3 and shapely |

Describe the requirements for usable rewrites, anchors and valid patch labels from the [data loader](../GNN_Joint_Train/bugloc_data.py). Obtain actual issue counts from the preparation manifest and evaluation outputs. The benchmark total describes the source data. The manual experiment uses a repository holdout, with no 80/20 division of the nine test repositories.

**3.4 Data analysis.** Report eligible issues per repository, functions and classes per snapshot, modified nodes per fix and the share of multi-file fixes. Distinguish the number of nodes stored across history from the number alive in one snapshot. Use a distribution plot for fix size and a table for repository statistics. Explain how the distributions motivate partial credit and per-repository results.

## 4. Retrieval and Graph Reranking

**4.1 Overview and notation.** Draw a single diagram with a shared issue and snapshot splitting into two paths. One scores the eligible snapshot directly. The other extracts candidates and reranks them. Both return an ordered list of node IDs to the same evaluation procedure. Mark frozen and trainable components.

**4.2 Retrieval baselines.** Document how the [dense evaluator](../tools/dense_retrieval.py) combines path, name and code attributes, encodes query rewrites, normalizes vectors and takes the maximum cosine score over rewrites per eligible node. Record the token limit and model-specific prompt or pooling. Describe BM25 tokenization and Qwen3 scoring if those runs are added. State which models received task-specific training.

**4.3 Candidate extraction.** Follow the opening issue from extracted and inferred anchors to the union of their neighborhoods. Show which changed nodes enter the subgraph. Explain the hop count, filtering, node limit and mapping back to original IDs. Include GETv2 as a separate variant only if the run used temporal candidates.

**4.4 GAT features and scoring.** For the standard six-input configuration, illustrate five query–code dot products and one anchor indicator for a single node. Explain padding or truncation of the query features. Show one attention update, how layers combine information and how the scoring head produces a ranking. Distinguish the dot products in the [feature builder](../GNN_Joint_Train/bugloc_subgraph.py) from normalized cosine retrieval unless normalization is verified.

**4.5 Training objective and controls.** Explain the [pairwise margin loss](../GNN_Joint_Train/bugloc_query.py) with a changed node and an unchanged candidate. Show when a pair incurs a penalty. Define the MLP control with the same features, candidate IDs, training issues and loss. Introduce GCN, GraphSAGE or GATv2 here only for comparisons actually run.

**4.6 Implementation and reproducibility.** Map [training](../modal.ipynb) and [dense evaluation](../dense_retrieval.ipynb) to their inputs and outputs. Summarize preparation, the Modal jobs, the final checkpoint and per-issue predictions. Use one table of inputs, processing steps and saved artifacts. Move exact commands and environment details to the appendix.

## 5. Experiments and Error Analysis

**5.1 Protocol and configuration.** Record the actual run settings, hardware, seed, epoch count, learning rate, effective issue batch size and dense encoding batch size. The [manual workflow](../tools/modal_pipeline.py) evaluates the final checkpoint once after training. Document any validation used for tuning separately. Keep the nine test repositories out of checkpoint selection. Match predictions by repository and issue ID, report missing cases, and verify snapshot times and eligible node types across methods.

**5.2 Metrics and candidate coverage.** Let \(G_q\) be all labeled nodes for issue \(q\), \(P_{q,K}\) the top \(K\) predictions and \(C_q\) the complete candidate set before ranking.

$$
\mathrm{Hit@K}(q)=\frac{|G_q\cap P_{q,K}|}{|G_q|},
\qquad
\mathrm{Coverage}(q)=\frac{|G_q\cap C_q|}{|G_q|}.
$$

Use a worked example. If a patch changes four nodes, three reach the reranker and two appear in the top ten, coverage is 75% and Hit@10 is 50%. A missing candidate remains in the denominator. Average per-issue scores across issues and label any equally weighted repository average separately. Report Hit@1, 5, 10 and 20, with **Hit@10 as the primary metric**.

**5.3 RQ1 — End-to-end results.** Build a table with method, supervision, search space, issue count and the four Hit@K columns. Start with UniXcoder, CodeRankEmbed and GAT. Add BM25 and full-snapshot Qwen3 when available. Compare absolute Hit@10 differences in percentage points. Discuss what a developer gains at a budget of five versus twenty inspections. These rows compare complete pipelines whose inputs and candidate sets can differ.

**5.4 RQ2 — Controlled reranking.** Create a second table for Qwen3 similarity, MLP and GAT on identical GAT candidates. Report coverage once for this shared set. The GAT–MLP difference is the primary estimate of the contribution of learned message passing. Other GNNs can extend this table. If the MLP is unavailable, leave this question open.

**5.5 RQ3 — Ablations.** Compare full GAT with variants dropping similarity features, anchor indicators, call edges or containment edges. Keep candidates fixed, remove edges after extraction and retrain. Report the change in Hit@10 from full GAT. Discuss experiments that change candidate generation separately, alongside their coverage.

**5.6 RQ4 — Where errors occur.** Show issue count, coverage and Hit@10 by repository. Compare single-file and multi-file fixes and group issues by the number of changed nodes. Report zero-coverage issues separately. For fixes larger than ten nodes, explain the maximum possible Hit@10. If measured, give encoding time, ranking time per issue and peak GPU memory separately.

**5.7 Demonstration and case studies.** Return to the opening issue. Show its top predictions, ground truth, candidate membership and a small graph path. Pair it with a counterexample where retrieval does better. Explain whether each miss arose during extraction or ranking. Use a stated selection rule and avoid inferring a causal mechanism from a graph picture alone.

**5.8 Threats to validity.** Address manual repository selection, Python-only data, patch labels, possible time or node-type mismatches, unequal pretraining and supervision, and variation across seeds. State how each limitation affects the interpretation of the results.

## 6. Conclusion and Future Work

**6.1 Findings.** Answer each tested research question in one or two sentences. Give the strongest numerical comparison, the population it describes and one important failure mode. If only the initial three runs are available, limit the conclusion to end-to-end performance.

**6.2 Practical implications.** Explain which method a developer might choose given the observed accuracy, data requirements and measured costs. Identify whether candidate generation or ranking offers the clearest opportunity for improvement.

**6.3 Future work.** Prioritize the untested controls first. Use observed failure modes to motivate the next experiments, such as improving anchor recall, evaluating temporal candidates, repeating runs across seeds or testing another repository split.

## Back matter

- **Team contributions.** List each member, work performed and a corresponding deliverable. Confirm responsibilities with the team.
- **References.** Replace unrelated biomedical entries in the [bibliography](document/Refs/references.bib) with verified sources for GREPO, localization studies, encoders, graph architectures and metrics actually discussed.
- **Appendix A.** Include repository lists, exclusion reasons, issue counts, model revisions, run commands and settings.
- **Appendix B.** Include longer per-repository tables, supplementary ablations and additional issue examples when available.

## Writing order and evidence still needed

1. **Draft Chapters 3 and 4 first.** Use the split files and code to establish the inputs, labels and two ranking paths. Pick the running example from matched prediction files.
2. **Build §5.1–5.3 from the completed runs.** The [experiment log](../experiment.md) marks GAT, UniXcoder and CodeRankEmbed as run complete. Their scores remain blank there. Collect the manifest, run configurations, checkpoint, issue-level predictions and summaries before making performance claims.
3. **Prioritize the comparison that answers the main question.** Obtain full candidate IDs for coverage and the matched MLP comparison. A top-20 prediction list alone cannot establish coverage. Add BM25 and Qwen3 for retrieval context, then run feature and edge ablations as resources allow.
4. **Finish Chapters 1, 2 and 6, then the abstract.** Align the questions and contribution claims with the evidence actually reported. Move unrun experiments to future work and remove empty results sections.
