# GREPO: A Benchmark for Graph Neural Networks on Repository-Level Bug Localization

**Authors:** Juntong Wang, Libin Chen, Xiyuan Wang, Shijia Kang, Haotong Yang, Da Zheng, Muhan Zhang

**Source:** arXiv:2602.13921v1 [cs.LG], 14 February 2026. [Code repository](https://github.com/qingpingmo/GREPO).

> Conversion note: This is a full-paper Markdown extraction, not a summary. Page references are to the supplied PDF (46 pages). Figures, image-only prompts and case studies, and original page renders are provided in `assets/`. Some tables use fixed-width text where cells cannot be separated reliably. Numbered display equations are transcribed in LaTeX where possible; original page images remain authoritative for typography, inline formulas, regexes and code. Running page headers are omitted.

## Contents

- Abstract (p. 1)

- 1 Introduction (p. 2)

- 2 Related Work (p. 2)

  - 2.1 Bug Localization Benchmarks (p. 2)

  - 2.2 Bug Localization Methods (p. 2)

- 3 Preliminaries (p. 3)

- 4 GREPO Dataset (p. 3)

  - 4.1 Building the Code Repository Graph (p. 3)

  - 4.2 Label Collection (p. 5)

  - 4.3 Graph Feature Construction (p. 5)

- 5 Experiments (p. 6)

  - 5.1 Experimental Settings (p. 6)

  - 5.2 Benchmarking GNNs on GREPO (p. 7)

  - 5.3 Scaling Law (p. 8)

  - 5.4 Ablation Study (p. 8)

- 6 Conclusion (p. 8)

- References (p. 8)

- A Graph of One Commit (AST & Jedi Details) (p. 11)

  - A.1 Node schema and Edge schema (heterogeneous relations) (p. 11)

  - A.2 Tree-sitter stage (p. 12)

  - A.3 Jedi stage (p. 15)

  - A.4 Temporal metadata and ``graph of one commit'' (p. 16)

- B Additional Branchy Commit-DAG Examples (p. 16)

- C Incremental Building Details (p. 16)

  - C.1 Definitions and measurement protocol (p. 16)

  - C.2 Additional repositories (p. 16)

  - C.3 Implementation notes (p. 16)

- D Temporal Relation Among Commits (p. 17)

- E Task/Label Collection Details (p. 17)

  - E.1 Issue–PR linking regex and keyword set. (p. 17)

  - E.2 Exact regexes and text normalization. (p. 17)

  - E.3 Leakage control and input text construction. (p. 18)

  - E.4 Rule-based issue body parsing (template headings). (p. 18)

  - E.5 LLM segmentation prompt. (p. 18)

  - E.6 Label extraction and graph mapping details. (p. 19)

- F Similarity Feature (p. 19)

  - F.1 Linear Probes on Frozen Embeddings (p. 20)

  - F.2 Similarity Case Studies (p. 20)

- G Feature Validation (p. 28)

- H Method details and diagnostics (p. 28)

- I Rewriter prompt templates (p. 29)

- J Rewrite examples (p. 32)

- K Temporal Anchors (p. 34)

  - K.1 Issue-Conditioned Temporal Prior (GET: Global Event Transformer Retriever) (p. 35)

  - K.2 Prior-Guided Routing for Subgraph Construction (p. 35)

  - K.3 Query-Aware GAT Reranker (p. 35)

  - K.4 Residual Edge Gating for Structure-Level Fusion (p. 36)

  - K.5 Optional: Query-Conditioned Virtual Edges (p. 36)

- L Experimental Details (p. 36)

- M The Repositories in GREPO  (p. 36)

- N Temporal Candidate Overlap Analysis (p. 38)

  - N.1 Overlap Beyond Adjacent Issues (Larger Window) (p. 38)

  - N.2 Is Candidate Overlap Simply Anchor/GT Overlap? (Control Statistics) (p. 38)

  - N.3 Concrete Examples (p. 39)

---

<!-- Source PDF page 1 -->
[Original page 1](assets/page-01.png)

## Author affiliations and publication information

````text
        Juntong Wang∗                        Libin Chen∗                        Xiyuan Wang∗
    jtwang25@stu.pku.edu.cn               chenlibin@nudt.edu.cn               wangxiyuan@pku.edu.cn
Institute for Artificial Intelligence,      College of Intelligence Science and      Institute for Artificial Intelligence,
        Peking University             Technology, National University of             Peking University
School of Intelligence Science and             Defense Technology
  Technology, Peking University
          Shijia Kang                           Da Zheng                        Muhan Zhang†
        Haotong Yang                zhengda.zheng@antgroup.com              muhan@pku.edu.cn
   kangshijia@stu.pku.edu.cn                     Ant Group                 Institute for Artificial Intelligence,
    haotongyang@pku.edu.cn                                                         Peking University
Institute for Artificial Intelligence,
        Peking University
````

![figure 01 — source page 1](assets/figure-01.png)

Figure 1: Left: Scale of our dataset compared to prior benchmarks. GREPO covers significantly more issue-linked tasks. Right: Performance on nine representative repositories, demonstrating that the GNN substantially outperforms strong baselines.

## Abstract

Repository-level bug localization—the task of identifying where code must be modified to fix a bug—is a critical software engineering challenge. Standard Large Language Models (LLMs) are often unsuitable for this task due to context window limitations that prevent them from processing entire code repositories. As a result, various retrieval methods are commonly used, including keyword matching, text similarity, and simple graph-based heuristics such as Breadth-First Search. Graph Neural Networks (GNNs) offer a promising alternative due to their ability to model complex, repository-wide dependencies; however, their application has been hindered by the lack of a dedicated benchmark. To address this gap, we introduce GREPO, the first GNN benchmark for repository-scale bug localization tasks. GREPO comprises 86 Python repositories and 47294 bug-fixing tasks, providing graph-based data structures ready for direct GNN processing. Our evaluation of various GNN architectures shows outstanding performance compared to established information retrieval baselines. This work highlights the potential of GNNs for bug localization and establishes GREPO as a foundational resource for future research. The code is available at https://github.com/qingpingmo/GREPO.

## CCS Concepts

- Computing methodologies →Neural networks; • Software and its engineering →Error handling and recovery; Maintaining software; • Information systems →Information extraction.

## Keywords

Graph Neural Networks, Repository-Level Bug Localization

ACM Reference Format: Juntong Wang, Libin Chen, Xiyuan Wang, Shijia Kang, Haotong Yang, Da Zheng, and Muhan Zhang. 2026. GREPO: A Benchmark for Graph Neural Networks on Repository-Level Bug Localization. In Proceedings of Make

∗Equal Contribution †correspondence to Muhan Zhang

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org. Conference acronym ’XX, Woodstock, NY © 2026 Copyright held by the owner/author(s). Publication rights licensed to ACM. ACM ISBN 978-1-4503-XXXX-X/2018/06 https://doi.org/XXXXXXX.XXXXXXX

<!-- Source PDF page 2 -->
[Original page 2](assets/page-02.png)

sure to enter the correct conference title from your rights confirmation email (Conference acronym ’XX). ACM, New York, NY, USA, 46 pages. https: //doi.org/XXXXXXX.XXXXXXX

## 1 Introduction

Accurate and efficient bug localization within large code repositories is a fundamental challenge in software engineering. Known as repository-level bug localization, this task is a prerequisite for automated program repair, enabling both developers and automated systems to pinpoint the source of a defect and apply an appropriate fix. Böhme et al. [2] found that professional developers spend up to 66% of their debugging time on localization; poor localization often leads to incomplete fixes, the introduction of new bugs, and significantly prolonged development cycles. Modern software repositories can contain millions of lines of code spread across thousands of files, making it impractical for humans—or even Large Language Models (LLMs)—to inspect the entire codebase directly. Moreover, a bug’s root cause is rarely confined to a single file or function; instead, it often stems from complex, non-local interactions among multiple code entities, necessitating multi-hop reasoning over the repository’s intricate structure. Prior research has largely framed bug localization as an Information Retrieval (IR) problem, aiming to identify code snippets that align with natural language bug reports [43]. However, effective localization goes beyond simple lexical or semantic matching. It requires multi-hop reasoning and a deep understanding of the issue description and the code’s structural and semantic properties [4].

Current approaches generally fall into two categories. The first ignores interdependencies within the code repository and evaluates each code entity in isolation, typically by computing the similarity between the bug report and individual code elements. Methods in this category, such as dense vector retrieval, match natural language descriptions to relevant code fragments. While somewhat effective, they are fundamentally limited by their reliance on text similarity and their inability to capture program structure [21, 24]. The second category attempts to model the repository’s structure but is often constrained by the underlying techniques. LLM-powered agents [42, 48] and graph-based methods [27, 52] employ iterative exploration or simple traversal strategies—such as Breadth- First Search (BFS) or Monte Carlo Tree Search (MCTS)—to enable multi-hop reasoning. Although useful, these approaches lack end-to-end learnable mechanisms capable of fully exploiting the rich dependency structure of real-world codebases. Graph Neural Networks (GNNs) offer a promising alternative. By design, GNNs learn expressive representations of nodes and edges in a graph, making them well-suited to model dependencies among code entities and support the multi-hop reasoning required for repository-level bug localization. Despite this potential, their application to bug localization has been hampered by a critical gap: the absence of a dedicated benchmark that provides ready-touse graph-structured data for training and evaluating GNNs. To address this gap and establish a foundation for future GNN research, we introduce GREPO (Graph REPOsitory), the first benchmark specifically designed for GNN-based repository-level bug localization. GREPO comprises 86 Python repositories (see the full list in Appendix M) and includes 47,294 real-world bug-fixing instances, offering a diverse and realistic testbed. Crucially, the

benchmark provides graph features that can be processed directly by GNNs. As shown in Figure 1, our main contributions are:

(1) We introduce GREPO, the first repository-level bug localization

benchmark tailored for GNNs, providing graph-structured data ready for direct GNN application.

(2) Through a scalable collection and preprocessing pipeline, GREPO

delivers unprecedented scale: 86 open-source Python repositories and over 47,294 real-world bug-fixing problems. Moreover, we provide a user-friendly toolkit that allows researchers to easily construct GREPO-like datasets from any Python repository.

(3) We evaluate a range of representative GNN architectures on

GREPO and demonstrate their superior performance against established information retrieval baselines.

## 2 Related Work

### 2.1 Bug Localization Benchmarks

A bug localization benchmark typically consists of a code repository, natural language bug descriptions, and ground-truth labels indicating the location(s) of the fix. Among the most widely used is the dataset introduced by Ye et al. [51], which encompasses six open-source Java projects (AspectJ, Birt, Eclipse Platform UI, JDT, SWT, and Tomcat). Other benchmarks also focus primarily on Java [22, 33, 59, 60]. Datasets for other programming languages have been proposed in [30, 38, 44]. Beyond dedicated bug localization datasets, recent benchmarks for LLMs and AI agents treat bug localization as an intermediate step in end-to-end issue resolution. RepoBench [25] and SWE-bench [16] are two large-scale benchmarks designed to evaluate LLMs on repository-level code understanding and automated issue fixing, respectively. Subsequent works have extended these efforts to additional languages: Zan et al. [55], Rashid et al. [36], and Zan et al. [54] introduce multilingual variants, while Xu et al.

[46] focuses on web development tasks. Yang et al. [50] further in-corporates visual elements of software development, such as syntax highlighting and framework-specific UIs. Despite their breadth, all these benchmarks are significantly smaller in scale than GREPO. For a detailed comparison with prior datasets, see Table 1. While numerous bug localization benchmarks exist, none are specifically designed for evaluating Graph Neural Networks (GNNs). Most lack explicit graph-based representations suitable for direct GNN input. GREPO addresses this gap by providing a plug-and-play benchmark with pre-processed, ready-to-use graph structures, enabling seamless training and evaluation of GNN models. Moreover, our design supports straightforward mapping of GNN predictions back to textual code entities (e.g., files or functions), facilitating direct comparison with LLM- and IR-based approaches.

### 2.2 Bug Localization Methods

Early bug localization methods framed the problem as an information retrieval (IR) task, relying on text similarity to match bug reports with relevant code. These approaches commonly employed techniques such as TF-IDF [21] or learned text embeddings [20, 21] to compute relevance scores. More recently, LLM [5, 8, 23, 24, 29, 39, 56] have been used to derive dense vector representations of both bug reports and code for similarity-based ranking.

<!-- Source PDF page 3 -->
[Original page 3](assets/page-03.png)

Recognizing the limitations of purely textual matching, recent work has explored incorporating program structure through graphs such as Control Flow Graphs (CFGs) and Abstract Syntax Trees (ASTs). Models like GraphCodeBERT [10] and UniXCoder [9] combine graph structures with code text to learn richer representations. Others, such as CFlow [57], leverage code knowledge graphs. While some studies have applied GNNs [13, 28], they encode code pieces only and thus cannot be applied to our repository-level graph.

Recently, the emergence of AI code agents [42, 48] highlights bug localization as a critical intermediate step in autonomous debugging. These agents typically rely on simple heuristics—such as keyword matching and text similarity—combined with file system navigation commands to explore repositories. Although some advanced methods employ hierarchical search strategies [37, 43] and integrate code graphs with basic traversal mechanisms, including Breadth-First Search (BFS) [4, 27, 32] or Monte Carlo Tree Search (MCTS) [52], they remain largely non-learnable and lack the expressivity to model complex, long-range dependencies across large codebases. Our work addresses this limitation by proposing GNNs as a more powerful, end-to-end learnable alternative to handcrafted traversal strategies. GREPO provides the necessary infrastructure to develop, train, and rigorously evaluate such GNN-based approaches.

## 3 Preliminaries

Repository-Level Bug Localization. A bug localization task consists of a code repository, a textual bug description, and ground truth label identifying the localization of the fix at various granularities. In this work, we consider class&function-level localization.

Message Passing Neural Network (MPNN) [6]. MPNN is a popular GNN framework. It consists of multiple message-passing layers, where the 𝑘-th layer is:

$$
h_v^{(k)}=U^{(k)}\left(h_v^{(k-1)},\operatorname{AGG}\left(\{M^{(k)}(h_u^{(k-1)})\mid u\in V,(u,v)\in E\}\right)\right)\tag{1}
$$

where ℎ(𝑘) 𝑣 is the representation of node 𝑣at the 𝑘-th layer, 𝑈(𝑘)

and 𝑀(𝑘) are functions such as Multi-Layer Perceptrons (MLPs), and AGG is an aggregation function like sum or max. The initial node representation ℎ(0) 𝑣 is the node feature 𝑋𝑣. Each layer aggregates information from neighbors to update the center node’s representation.

## 4 GREPO Dataset

GREPO is a large-scale, graph-centric benchmark for repository-level bug localization, constructed from real-world GitHub issue reports and their corresponding bug-fixing pull requests (PRs). Designed to support structural reasoning in realistic, multi-file repository settings, GREPO formulates bug localization as a prediction task grounded in concrete historical code states. Inspired by recent repository-scale benchmarks for code LLMs [15, 26, 35, 49, 53], each instance in GREPO is anchored to a specific repository snapshot: the base commit of a bug-fixing PR serves as the buggy state. The model receives only the issue title and initial description as input—excluding leakage-prone elements such as PR descriptions or developer comments—to isolate the pre-repair localization problem. The goal is to predict the set of functions and classes that were actually modified in the fixing PR, which serve as ground-truth labels. To enable structural and relational reasoning, GREPO represents each repository as a heterogeneous graph. Nodes correspond to code entities, including directories, files, classes, and functions, and edges encode explicit relationships such as containment, function calls, inheritance, and temporal version links across commits. This graph-based representation is central to GREPO’s design, making it particularly suitable for Graph Neural Networks and other structure-aware models. In terms of scale, GREPO comprises 86 Python repositories and 47,294 bug-fixing instances, significantly surpassing prior bug localization benchmarks in both repository diversity and the number of real-world fixing examples (see Table 1). This enables more robust evaluation of generalization. Figure 2 summarizes our dataset construction pipeline, which consists of three main stages:

Table 1: Comparison of GREPO and existing benchmarks.

![table 01 — source page 3](assets/table-01.png)

````text
Benchmark       Scale                    Lang.    Task   Graph
Bench4BL [22]     51 repos / 10,017 tasks                 BL
BugC [31]        21 repos / 2,462 tasks                 BL
BuGL [30]        54 repos / 10,187 tasks                 BL
RepoBench [26]    Multiple repos                      AC
SWE-Bench [15]   12 repos / 2,294 tasks                 IR
SWE-Bench      17 repos / 617 tasks                   IR
MM [49]
SWE-           21 repos / 2,110 tasks         Multi     IR
PolyBench [35]
Multi-SWE [53]    1,632 tasks                         IR
WebBench        – / 1,000 tasks              Web     GEN
GREPO (Ours)     86 repos / 47,294 tasks               BL
  Legend: BL bug localization; IR issue resolving; AC repo auto-completion; GEN repo-level
              generation. Graph:  provided;  not provided.
````

Table 2: GREPO task statistics. We report 10%, 25%, 50%, 75%, 90%, 99% quantile. “Lines changed”: the number of added plus removed lines; “Functions/Classes changed”: the number of changed functions and classes.

| Metric | 10% | 25% | 50% | 75% | 90% | 99% |
| --- | --- | --- | --- | --- | --- | --- |
| Issue text length (chars) | 65 | 142 | 376 | 1,027 | 2,179 | 9,092 |
| #Files changed per fix | 1 | 1 | 2 | 4 | 9 | 40 |
| Lines added | 1 | 5 | 23 | 81 | 231 | 1,335 |
| Lines removed | 0 | 1 | 5 | 22 | 80 | 661 |
| Lines changed (add+remove) | 3 | 9 | 33 | 113 | 320 | 1,880 |
| #Functions Changed | 0 | 0 | 2 | 4 | 9 | 47 |
| #Classes Changed | 0 | 0 | 0 | 0 | 1 | 7 |

- Converting repositories into a temporal graph structure where each commit constitutes a graph snapshot (Section 4.1).

- Collecting and filtering GitHub issues and PRs to derive high-quality ground-truth labels for the localization task (Section 4.2).

- Generating semantic features from source code to enrich graph nodes with textual and syntactic information (Section 4.3).

### 4.1 Building the Code Repository Graph

A code repository evolves continuously over time. Since each bug localization task corresponds to a specific historical state—i.e., a particular commit—we model the repository as a sequence of graph snapshots, each representing the code structure at that commit.

<!-- Source PDF page 4 -->
[Original page 4](assets/page-04.png)

![figure 02 — source page 4](assets/figure-02.png)

Figure 2: An overview of the dataset construction pipeline consisting of three core stages: (1) converting code repositories into a temporal graph structure with incremental updates, (2) collecting and filtering pull requests and issues to derive bug localization labels, and (3) generating graph features and anchor nodes. For each anchor node, we extract a K-hop subgraph centered at it and run GNN on the subgraph.

![figure 03 — source page 4](assets/figure-03.png)

Figure 3: Repository-to-Graph Construction Pipeline for a Single Commit. The left panel shows the repository’s file hierarchy. The upper-right panel illustrates AST extraction using Tree-sitter, which produces containment edges. The lowerright panel depicts inter-procedural relationships, specifically function calls and inheritance (Child/Parent), resolved via static analysis with Jedi.

Constructing a full graph independently for every commit is computationally prohibitive due to the large number of commits and code entities involved. To address this, we build a single temporal graph in which each node is annotated with a start_commit and end_commit indicating its lifespan across the commit history. We initialize the graph using the first commit in the sequence. For subsequent commits, we update the graph incrementally: only code entities modified in the new commit are re-parsed and integrated;

![figure 04 — source page 4](assets/figure-04.png)

Figure 4: Incremental construction efficiency in SciPy repository. Left: per-commit changed .py files together with in-cremental node updates (added/removed). Right: cumulative incremental update volume (added+removed) versus the sum of per-commit alive nodes. The large gap directly quantifies the gain of incremental construction.

unchanged entities are reused from previous snapshots. This design enables efficient, scalable construction by sharing nodes across commits whenever possible.

4.1.1 Graph Structure for a Single Commit. For any given commit, we construct a heterogeneous graph that captures both the structural hierarchy and semantic dependencies of the codebase (see Figure 2). Implementation details are in Appendix A.

Nodes. We parse each Python file using the Tree-sitter library [3] to extract its Abstract Syntax Tree (AST). From the AST, we instantiate nodes representing four types of code entities: Directory, File, Class, and Function.

Edges. We define three primary relation types, each accompanied by a reverse edge to facilitate GNNs’ message passing:

(1) Contain / ContainedIn: Encodes hierarchical nesting (e.g.,

a Directory contains a File; a Class contains a Function). These edges are derived directly from the filesystem layout and AST structure.

(2) Call / Called: Represents function or method invocations.

We use the Jedi static analysis library [11] to resolve cross-file call relationships.

(3) Child / Parent: Models class inheritance (i.e., subclass–

superclass relationships), also inferred using Jedi.

Together, these edges form a rich, multi-relational graph that reflects both syntactic containment and semantic dependencies.

4.1.2 Incremental Graph Construction. As illustrated in Figure 4, most commits touch only a small portion of the codebase, and the cumulative incremental update volume (added+removed nodes) is far smaller than the cost of rebuilding full snapshots at each commit. Leveraging this observation, we adopt an incremental construction strategy along a linear commit path. Each node is created with a start_commit (and corresponding timestamp); when the entity is deleted or significantly altered in a later commit, its end_commit is set accordingly. For a new commit, we:

- Extract the list of changed files from the Git patch (git diff).

<!-- Source PDF page 5 -->
[Original page 5](assets/page-05.png)

- Re-parse only those files to update their AST-derived nodes and local edges (Contain, Call, Child).

- Reuse all unaffected nodes and edges without modification.

This approach avoids redundant parsing and dramatically reduces computational overhead, making temporal graph construction feasible at repository scale. Further implementation details are provided in Appendices C and D.

### 4.2 Label Collection

Our task is to predict the set of code graph nodes that must be modified to fix a bug, given only the natural-language bug report– defined as the GitHub issue title and its initial description (i.e., the body posted at creation time). The ground-truth labels consist of Python function and class nodes—specifically, the set of Function and Class nodes corresponding to code entities modified in the bug-fixing pull request (PR). These are mapped to their respective node IDs in the repository’s graph snapshot at the PR’s base commit (i.e., the buggy state). Figure 5 illustrates our end-to-end labeling pipeline, which consists of the following five steps:

(1) Candidate PR collection and filtering. For each repository,

we retrieve PR metadata and associated commits via the GitHub API [7], retaining only merged PRs to ensure that the reported issues are meaningful and the fixes have been accepted by maintainers.

(2) Issue–PR linking via closing keywords. We associate PRs

with issues using GitHub’s standard closing-keyword convention1. Specifically, we scan the concatenated text of the PR title, PR description, and all commit messages for patterns such as fixes #123. Before matching, we strip HTML comments, deduplicate extracted issue IDs, and discard self-references (where the extracted issue number matches the PR number itself).

(3) Leakage-safe bug report text. For each linked issue, we use

only the title and the initial body (i.e., the original post) as the model input. We explicitly exclude all subsequent discussion comments, PR descriptions, and review threads—any of which might contain hints or even the solution—to prevent data leakage during training or evaluation.

(4) Structured extraction from issue bodies. To provide clean

and comparable inputs across repositories, we convert raw issue bodies into structured text using two complementary strategies:

- Rule-based template parsing: Many repositories use Markdown-based issue templates with headings like ### Steps to reproduce. We split the body by such headings and map common section titles to canonical slots (e.g., Bug Description, Reproduction Steps, Expected Behavior, Actual Behavior, Environment). We also extract code blocks, stack traces, and file mentions.

- LLM-based segmentation: For repositories without consistent templates, we use a large language model to populate the same canonical slots while preserving the original wording (no paraphrasing). Full details including regular expressions, slot-mapping rules, and exact LLM prompts are provided in Appendix E.

1https://docs.github.com/en/issues/tracking-your-work-with-issues/linking-a-pull-request-to-an-issue

(5) Ground-truth label construction. Finally, we identify all Python

functions and classes modified in the fixing PR (via Git diff analysis) and map them to their corresponding Function and Class node IDs in the graph snapshot at the PR’s base commit. These node IDs constitute the ground-truth labels for the localization task.

Task Statistics. Figure 6 summarizes three key dataset characteristics. Panel (a) reports how often linked issues contain common debugging signals (reproduction steps, code blocks, tracebacks) for a representative set of repositories. Panels (b–c) report global distributions aggregated across all repositories with collected PR data: the number of linked issues per PR and the number of changed Python files per PR (log-scaled y-axis with a tail bin).

### 4.3 Graph Feature Construction

We construct two types of features for repository graphs: node text embeddings and query–node similarity scores. These provide strong, lightweight, and ready-to-use features for downstream graph learning models. Specifically, we embed both node texts and a small set of rewritten issue queries using the same 4096-dimensional encoder. We

then compute query–node similarities via inner product and treat these scores as an auxiliary, retrieval-oriented feature channel. This

signal helps guide the model toward relevant code regions even before message passing begins.

4.3.1 Node Text Embedding. For each node 𝑣, we serialize its textual content into a single string and augment it with its file path as supplementary context. This yields a uniform textual representation across heterogeneous node types (e.g., files, classes, functions). We encode this string into a dense embedding h𝑣∈R4096 using the Qwen3-Embedding-8B model [58]. To improve efficiency at scale, we deploy the embedding model via the vLLM serving framework [19].

4.3.2 Query–Node Similarity. For each issue, we generate a small set of rewritten queries (default: 𝑚= 5) and embed them using the same encoder, yielding query embeddings h𝑞1, . . . , h𝑞𝑚∈R4096. The similarity between a node 𝑣and a query 𝑞is computed as the inner product: 

$$
\operatorname{sim}(v,q)=\mathbf h_v^\top\mathbf h_q\tag{2}
$$

This similarity score serves as a low-dimensional, transferable feature that provides an initial retrieval signal across repositories— prior to any graph propagation. Empirical validation of its effectiveness is provided in Appendix G.

4.3.3 Anchor Nodes. Full repository graphs at a given snapshot can be too large to fit in GPU memory. Moreover, they often contain many nodes that are irrelevant to the current issue; including all of them during GNN inference can dilute the signal and reduce the hit rate among top-ranked candidates. To address this, we restrict the input graph to the 𝑘-hop subgraph centered on a small set of anchor nodes. We use two complementary strategies to select anchor nodes:

- Semantic-based anchor nodes. Inspired by Code Graph Mod-els (CGM) [40], we use an LLM-based Rewriter that, given an issue report, generates up to five search-style queries along with

<!-- Source PDF page 6 -->
[Original page 6](assets/page-06.png)

![figure 05 — source page 6](assets/figure-05.png)

Figure 5: Task and label collection schematic. We link merged PRs to issues via closing-keyword patterns, use only the issue’s title/body as model input (excluding comments and PR text), and label each example with the set of modified nodes present in the graph snapshot at the PR base commit.

![figure 06 — source page 6](assets/figure-06.png)

Figure 6: Label Collection statistics. (a) Bug-report signal coverage in linked issues. (b) Number of linked issues per PR. (c) Number of changed .py files per PR. Even under leakage-safe inputs, a non-trivial fraction of linked issues contain strong localization cues. Meanwhile, both the number of issue links per PR and the number of changed Python files per PR are sharply skewed with long tails, precisely motivating repository-level structural reasoning.

structured code entities and keywords. These signals are used to retrieve candidate anchor nodes via lexical and semantic matching, providing high-quality entry points for downstream retrieval and graph reasoning. Full details of the method are in Appendix H; the exact prompt templates and output schemas for the Rewriter are in Appendix I (see Figure 15); and representative Rewriter outputs are shown in Appendix J (Figure 16).

- Temporal anchor nodes. Intuitively, recently modified mod-ules are more likely to be edited again, and code entities co-edited within a short time window often appear together in future fixes.

These patterns are captured in commit history rather than in the static code snapshot. We train a temporal retriever on the training set using only past commit history (i.e., no future leakage) to estimate a prior probability over nodes. At inference time, this retriever selects additional anchor candidates from the test repositories. We experimented with several representative temporal GNNs for this purpose; implementation details are in Appendix K.

## 5 Experiments

### 5.1 Experimental Settings

For each issue 𝑞, let G(𝑞) denote the ground-truth set of function and class nodes that must be modified to fix the bug, and let TopK(𝑞) be the top-𝐾nodes predicted by the model. We evaluate performance using mean query recall, defined as:

$$
\operatorname{Hit@K}(q)=\frac{|\mathcal G(q)\cap \operatorname{TopK}(q)|}{|\mathcal G(q)|}\tag{3}
$$

The score reported is the average of all test issues. We split the issues in each repository chronologically into train-ing (80%) and test (20%) sets based on issue creation time. Models are trained on the combined training sets from all 86 repositories. However, for evaluation, we report results only on the test sets of nine representative repositories: astropy, dvc, ipython, pylint, scipy, sphinx, streamlink, xarray, and geopandas. To assess generalization, we also evaluate in a 0-shot setting, where these 9 evaluation repositories are entirely excluded from training. All methods–both GNNs and baselines–use the same issue splits. Critically, Hit@K is computed against the full global ground-truth set G(𝑞) (as defined in Section 4.2). If any ground-truth node is missing from the extracted subgraph (e.g., due to anchor selection),

<!-- Source PDF page 7 -->
[Original page 7](assets/page-07.png)

Table 3: Comparison of LLM and GNN methods on the GREPO dataset. The highest value in each column is highlighted in orange. "Avg. Rank" denotes the average ranking of the method across all metrics based on average performance.

| Method | Avg. Rank | Metric | Average | astropy | dvc | ipython | pylint | scipy | sphinx | streamlink | xarray | geopandas |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CF-RAG | 9.75 | Hit@1 | 0.70 | 0.88 | 0.16 | 1.70 | 0.03 | 0.83 | 0.21 | 0.54 | 0.56 | 1.37 |
| CF-RAG | 9.75 | Hit@5 | 5.16 | 4.64 | 4.42 | 5.48 | 5.03 | 7.54 | 2.46 | 8.39 | 3.51 | 4.95 |
| CF-RAG | 9.75 | Hit@10 | 10.85 | 11.13 | 8.64 | 13.29 | 8.70 | 12.97 | 8.17 | 17.90 | 6.86 | 9.99 |
| CF-RAG | 9.75 | Hit@20 | 19.93 | 18.90 | 15.43 | 27.01 | 17.90 | 24.59 | 14.40 | 29.92 | 12.60 | 18.65 |
| LocAgent | 9.25 | Hit@1 | 5.04 | 5.09 | 0.16 | 1.02 | 3.76 | 5.23 | 0.39 | 3.42 | 10.55 | 3.85 |
| LocAgent | 9.25 | Hit@5 | 11.30 | 8.42 | 2.73 | 8.75 | 4.08 | 14.76 | 2.36 | 8.20 | 18.39 | 16.02 |
| LocAgent | 9.25 | Hit@10 | 12.01 | 9.15 | 3.16 | 8.84 | 4.08 | 16.88 | 2.36 | 8.57 | 18.48 | 16.44 |
| LocAgent | 9.25 | Hit@20 | 12.23 | 9.15 | 3.16 | 8.84 | 4.08 | 17.89 | 2.36 | 8.57 | 18.48 | 16.44 |
| Agentless | 8.00 | Hit@1 | 13.65 | 10.05 | 11.71 | 13.44 | 9.82 | 23.73 | 13.14 | 12.68 | 12.21 | 16.09 |
| Agentless | 8.00 | Hit@5 | 21.32 | 17.86 | 19.88 | 21.08 | 13.01 | 31.98 | 20.56 | 25.76 | 19.74 | 22.05 |
| Agentless | 8.00 | Hit@10 | 22.62 | 18.82 | 21.91 | 21.98 | 13.41 | 34.95 | 21.01 | 26.97 | 21.26 | 23.28 |
| Agentless | 8.00 | Hit@20 | 23.43 | 19.24 | 22.15 | 22.89 | 13.92 | 36.27 | 23.91 | 26.97 | 21.84 | 23.68 |
| GCN | 6.25 | Hit@1 | 13.74 | 12.32 | 8.91 | 22.00 | 11.92 | 13.81 | 17.00 | 19.00 | 6.77 | 11.90 |
| GCN | 6.25 | Hit@5 | 30.18 | 27.27 | 18.70 | 38.23 | 28.50 | 26.63 | 32.67 | 50.53 | 17.40 | 31.65 |
| GCN | 6.25 | Hit@10 | 35.52 | 30.64 | 23.81 | 43.56 | 32.54 | 30.94 | 37.18 | 62.07 | 22.64 | 36.30 |
| GCN | 6.25 | Hit@20 | 39.24 | 33.37 | 25.91 | 49.25 | 34.91 | 33.78 | 40.19 | 67.50 | 26.38 | 41.88 |
| SAGE | 4.75 | Hit@1 | 13.68 | 12.56 | 9.25 | 18.65 | 13.71 | 12.44 | 17.84 | 18.61 | 7.40 | 12.70 |
| SAGE | 4.75 | Hit@5 | 31.39 | 28.06 | 20.12 | 37.82 | 31.06 | 26.82 | 35.29 | 53.30 | 18.41 | 31.64 |
| SAGE | 4.75 | Hit@10 | 37.04 | 32.22 | 24.91 | 45.36 | 34.43 | 32.22 | 40.42 | 62.78 | 23.83 | 37.16 |
| SAGE | 4.75 | Hit@20 | 40.86 | 36.31 | 28.64 | 48.70 | 36.60 | 36.42 | 42.84 | 68.69 | 28.15 | 41.39 |
| GIN | 4.00 | Hit@1 | 14.26 | 12.25 | 9.16 | 22.12 | 12.78 | 12.75 | 17.63 | 20.47 | 8.27 | 12.89 |
| GIN | 4.00 | Hit@5 | 31.48 | 28.80 | 20.17 | 39.48 | 29.63 | 27.43 | 35.96 | 53.23 | 17.74 | 30.89 |
| GIN | 4.00 | Hit@10 | 36.99 | 32.38 | 25.31 | 45.10 | 34.08 | 31.93 | 40.53 | 62.95 | 23.21 | 37.41 |
| GIN | 4.00 | Hit@20 | 40.87 | 35.16 | 28.93 | 48.99 | 36.37 | 35.91 | 43.11 | 69.19 | 28.29 | 41.90 |
| GatedGCN | 4.00 | Hit@1 | 14.64 | 12.81 | 9.67 | 22.61 | 13.94 | 14.15 | 17.60 | 20.65 | 6.71 | 13.58 |
| GatedGCN | 4.00 | Hit@5 | 31.49 | 27.75 | 19.42 | 39.53 | 30.61 | 27.75 | 34.23 | 52.77 | 17.78 | 33.58 |
| GatedGCN | 4.00 | Hit@10 | 36.47 | 31.15 | 23.93 | 45.20 | 33.73 | 31.98 | 38.77 | 62.40 | 22.51 | 38.59 |
| GatedGCN | 4.00 | Hit@20 | 39.90 | 33.95 | 26.91 | 49.25 | 35.46 | 34.84 | 41.25 | 68.62 | 25.88 | 42.94 |
| GATv2 | 1.00 | Hit@1 | 14.84 | 13.46 | 9.21 | 21.09 | 13.06 | 15.18 | 19.36 | 20.47 | 7.88 | 13.81 |
| GATv2 | 1.00 | Hit@5 | 32.47 | 28.53 | 20.70 | 39.05 | 31.09 | 28.74 | 35.65 | 54.49 | 19.36 | 34.60 |
| GATv2 | 1.00 | Hit@10 | 37.68 | 33.22 | 26.11 | 45.20 | 34.97 | 32.68 | 40.87 | 63.15 | 24.50 | 38.44 |
| GATv2 | 1.00 | Hit@20 | 41.54 | 36.29 | 29.13 | 49.06 | 37.68 | 36.78 | 43.31 | 69.30 | 28.90 | 43.40 |
| GPS | 6.00 | Hit@1 | 14.32 | 12.80 | 9.54 | 20.36 | 14.00 | 12.84 | 18.23 | 21.44 | 7.12 | 12.54 |
| GPS | 6.00 | Hit@5 | 30.44 | 26.38 | 19.98 | 37.43 | 30.42 | 26.32 | 34.14 | 50.34 | 17.59 | 31.32 |
| GPS | 6.00 | Hit@10 | 35.30 | 30.51 | 24.01 | 42.56 | 34.01 | 30.32 | 37.55 | 60.99 | 22.38 | 35.33 |
| GPS | 6.00 | Hit@20 | 38.50 | 32.86 | 27.01 | 45.19 | 36.86 | 32.83 | 40.24 | 66.61 | 25.89 | 38.97 |
| GAT | 2.00 | Hit@1 | 14.80 | 13.82 | 8.97 | 19.22 | 14.36 | 14.29 | 19.37 | 20.87 | 7.91 | 14.42 |
| GAT | 2.00 | Hit@5 | 31.51 | 29.24 | 20.09 | 36.80 | 30.81 | 26.20 | 35.22 | 53.85 | 17.98 | 33.42 |
| GAT | 2.00 | Hit@10 | 37.40 | 32.91 | 25.80 | 44.27 | 35.30 | 31.48 | 39.66 | 64.34 | 24.33 | 38.54 |
| GAT | 2.00 | Hit@20 | 41.25 | 36.15 | 27.70 | 49.26 | 37.32 | 35.64 | 43.71 | 67.82 | 29.20 | 44.46 |

it cannot be recovered, and the corresponding hit score is zero. This ensures that our evaluation metric is fair to LLM-based baselines. Full experimental details are in Appendix L.

### 5.2 Benchmarking GNNs on GREPO

To comprehensively evaluate GNNs, we compare it against several representative information retrieval baselines:

(1) LocAgent [4], an agent-based method that leverages the

Qwen2.5-72B-Instruct model [47].

<!-- Source PDF page 8 -->
[Original page 8](assets/page-08.png)

Table 4: Ablation study on the feature, edge, and anchor node provided in GREPO dataset.

| Metric | Full GAT | woSim | woAnchor | woET | woContain | woCall | woInherit | woSemantic | woTemporal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hit@1 | 14.80 | 13.43 | 13.61 | 13.97 | 14.12 | 14.61 | 14.07 | 14.31 | 8.09 |
| Hit@5 | 31.51 | 30.16 | 30.49 | 31.21 | 30.56 | 32.01 | 30.32 | 31.47 | 19.13 |
| Hit@10 | 37.40 | 36.57 | 36.15 | 36.29 | 34.87 | 37.15 | 35.94 | 36.40 | 24.18 |
| Hit@20 | 41.25 | 40.67 | 40.35 | 40.04 | 37.47 | 40.80 | 40.30 | 38.85 | 28.78 |

![figure 07 — source page 8](assets/figure-07.png)

Figure 7: Scaling Law of GAT in GREPO. The training repositories for each scale are selected randomly.

(2) Agentless [43], which uses GPT-4o [14] for direct code re-

trieval without agent orchestration.

(3) CF-RAG, the retrieval-augmented generation system from

CodeFuse [40], which employs Qwen3-Embedding-8B [58] for semantic matching. Notably, CF-RAG also serves as the anchor node generator in our GNN pipeline. This design choice ensures a fair comparison: any performance gain from our GNN can be attributed to the graph learning component itself, rather than improvements in initial retrieval quality. All LLM baselines are evaluated without additional training, applied directly to the test sets of each repository using the same input constraints. For GNNs, we benchmark several established architectures: GCN [18], GIN [45], GraphSAGE [12], GAT [41], GATv2 [41], and the graph transformer GPS [34]. The results, shown in Table 3, reveal two key insights: (1) All GNN variants consistently outperform LLM-based baselines, demonstrating the effectiveness of graph-structured reasoning for bug localization.

(2) Architectural choices matter: GNNs with attention mechanisms– such as GAT, GATv2–generally achieve higher performance than simpler models like GCN, GIN, or GraphSAGE, highlighting the importance of expressive message-passing designs for this task.

### 5.3 Scaling Law

Given the unprecedented scale of GREPO, we investigate whether it can support the training of a bug localization foundation model. To this end, we study the scaling behavior of GAT under a zero-shot setting, where the training set excludes all test repositories.

As shown in Figure 7, the average Hit@K performance across the 9 held-out test repositories improves steadily as the number of training repositories increases. Notably, when trained on 77 repositories, GAT achieves performance comparable to that of fully supervised models on 86 training repositories (i.e., those trained on the same repositories as the test set). This demonstrates that GAT trained on GREPO reveals strong zero-shot generalization capability and suggests that GREPO is sufficiently large and diverse to support scalable, transferable bug localization models.

### 5.4 Ablation Study

To validate the contribution of our graph structure and node feature design, we conduct a comprehensive ablation study on GAT. In Table 4, "Full" denotes the complete GAT model with all proposed components. We evaluate the following ablations:

- Feature Ablations: woSim: removes the query–node similar-ity feature derived from text embeddings. woAnchor: disables anchor node labeling (i.e., treats all nodes in the subgraph equally). woET: removes edge type embeddings, treating all edge types identically during message passing.

- Edge Ablations: woContain, woCall, woInherit: remove edges of type Contain, Call, and Inherit, respectively, from the input graph.

- Anchor Ablations: woSemantic: excludes semantic anchor nodes. woTemporal: excludes temporal anchor nodes. All ablated variants result in performance degradation, confirming that each component–features, edge types, and anchor selection strategies–contributes meaningfully to the model’s effectiveness.

## 6 Conclusion

We present GREPO, the first benchmark designed to evaluate GNNs for repository-level bug localization. GREPO provides ready-touse heterogeneous, temporally indexed repository graphs, plus a scalable pipeline for incremental construction and retrieval-guided subgraph inference. Across 86 Python repositories and 47,294 real-world problems, diverse GNNs consistently outperform strong IR/LLM baselines, and ablations confirm the importance of relation types and temporal signals. We release the benchmark and tooling to accelerate reproducible progress on structure-aware debugging and future extensions to broader languages and analyzes.

## References

[1] Guillaume Alain and Yoshua Bengio. 2016. Understanding intermediate layers

using linear classifier probes. arXiv preprint arXiv:1610.01644 (2016).

[2] Marcel Böhme, Ezekiel O. Soremekun, Sudipta Chattopadhyay, Emamurho

Ugherughe, and Andreas Zeller. 2017. Where is the bug and how is it fixed?

<!-- Source PDF page 9 -->
[Original page 9](assets/page-09.png)

an experiment with practitioners. In Joint Meeting on Foundations of Software Engineering.

[3] Max Brunsfeld, Amaan Qureshi, Andrew Hlynskyi, Will Lillis, ObserverOfTime,

dundargoc, Phil Turnbull, Timothy Clem, Christian Clason, Douglas Creager, Andrew Helwer, Antonin Delpeuch, Daumantas Kavolis, Riley Bruins, Michael Davis, Ika, bfredl, Tuan-Anh Nguyen, Amin Ya, Stafford Brunk, skewb1k, Matt Massicotte, Niranjan Hasabnis, Rob Rix, James McCoy, Mingkai Dong, Samuel Moelius, Steven Kalt, and Josh Vera. 2026. tree-sitter/tree-sitter: v0.26.5.

[4] Zhaoling Chen, Xiangru Tang, Gangda Deng, Fang Wu, Jialong Wu, Zhiwei Jiang,

Viktor Prasanna, Arman Cohan, and Xingyao Wang. 2025. LocAgent: Graph- Guided LLM Agents for Code Localization. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1). 8697–8727.

[5] Zhangyin Feng, Daya Guo, Duyu Tang, Nan Duan, Xiaocheng Feng, Ming Gong,

Linjun Shou, Bing Qin, Ting Liu, Daxin Jiang, and Ming Zhou. 2020. CodeBERT: A Pre-Trained Model for Programming and Natural Languages. In EMNLP.

[6] Justin Gilmer, Samuel S Schoenholz, Patrick F Riley, Oriol Vinyals, and George E

Dahl. 2017. Neural message passing for quantum chemistry. In ICML.

[7] GitHub. 2024. GitHub REST API Documentation. https://docs.github.com/en/rest

[8] Michael Günther, Georgios Mastrapas, Bo Wang, Han Xiao, and Jonathan Geuter.

2023. Jina Embeddings: A Novel Set of High-Performance Sentence Embedding Models. In NLP-OSS. 8–18.

[9] Daya Guo, Shuai Lu, Nan Duan, Yanlin Wang, Ming Zhou, and Jian Yin. 2022.

Unixcoder: Unified cross-modal pre-training for code representation. arXiv preprint arXiv:2203.04018 (2022).

[10] Daya Guo, Shuo Ren, Shuai Lu, Zhangyin Feng, Duyu Tang, Shujie Liu, Long

Zhou, Nan Duan, Alexey Svyatkovskiy, Shengyu Fu, et al. 2021. Graphcodebert: Pre-training code representations with data flow. In International Conference on Learning Representations.

[11] David Halter and contributors. 2024. Jedi: An Awesome Python Autocompletion

and Static Analysis Library.

[12] William L Hamilton, Rex Ying, and Jure Leskovec. 2017. Inductive representation

learning on large graphs. NeurIPS (2017), 1025–1035.

[13] Xuan Huo, Ming Li, and Zhi-Hua Zhou. 2020. Control Flow Graph Embedding

Based on Multi-Instance Decomposition for Bug Localization. In Proceedings of the AAAI Conference on Artificial Intelligence.

[14] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh,

Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. 2024. Gpt-4o system card. arXiv preprint arXiv:2410.21276 (2024).

[15] Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir

Press, and Karthik Narasimhan. 2023. Swe-bench: Can language models resolve real-world github issues? arXiv preprint arXiv:2310.06770 (2023).

[16] Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press,

and Karthik R Narasimhan. 2024. SWE-bench: Can Language Models Resolve Real-world Github Issues?. In The Twelfth International Conference on Learning Representations.

[17] Jeff Johnson, Matthijs Douze, and Hervé Jégou. 2019. Billion-scale similarity

search with GPUs. IEEE Transactions on Big Data 7, 3 (2019), 535–547.

[18] Thomas N. Kipf and Max Welling. 2016. Semi-Supervised Classification with

Graph Convolutional Networks. CoRR abs/1609.02907 (2016).

[19] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody

Yu, Joey Gonzalez, Hao Zhang, and Ion Stoica. 2023. vllm: Easy, fast, and cheap llm serving with pagedattention. See https://vllm. ai/(accessed 9 August 2023) (2023).

[20] An Ngoc Lam, Anh Tuan Nguyen, Hoan Anh Nguyen, and Tien N Nguyen. 2015.

Combining deep learning with information retrieval to localize buggy files for bug reports. In Proceedings of the 2015 30th IEEE/ACM International Conference on Automated Software Engineering (ASE). IEEE, 476–481.

[21] An Ngoc Lam, Anh Tuan Nguyen, Hoan Anh Nguyen, and Tien N Nguyen. 2017.

Bug localization with combination of deep learning and information retrieval. In Proceedings of the 2017 IEEE/ACM 25th International Conference on Program Comprehension (ICPC). IEEE, 218–229.

[22] Jaekwon Lee, Dongsun Kim, Tegawendé F Bissyandé, Woosung Jung, and Yves

Le Traon. 2018. Bench4bl: reproducibility study on the performance of ir-based bug localization. In Proceedings of the 27th ACM SIGSOFT international symposium on software testing and analysis. 61–72.

[23] Zehan Li, Xin Zhang, Yanzhao Zhang, Dingkun Long, Pengjun Xie, and Meishan

Zhang. 2023. Towards general text embeddings with multi-stage contrastive learning. arXiv preprint arXiv:2308.03281 (2023).

[24] Hongliang Liang, Dengji Hang, and Xiangyu Li. 2022. Modeling function-level

interactions for file-level bug localization. Empirical Software Engineering 27, 7 (2022), 1–86.

[25] Tianyang Liu, Canwen Xu, and Julian McAuley. 2023. RepoBench: Benchmarking

Repository-Level Code Auto-Completion Systems. arXiv:2306.03091 [cs.CL] https://arxiv.org/abs/2306.03091

[26] Tianyang Liu, Canwen Xu, and Julian McAuley. 2023. Repobench: Benchmarking

repository-level code auto-completion systems. arXiv preprint arXiv:2306.03091 (2023).

[27] Xiangyan Liu, Bo Lan, Zhiyuan Hu, Yang Liu, Zhicheng Zhang, Fei Wang, Michael

Shieh, and Wenmeng Zhou. 2024. CodeXGraph: Bridging Large Language Models and Code Repositories via Code Graph Databases.

[28] Yi-Fan Ma and Ming Li. 2022. Learning from the Multi-Level Abstraction of

the Control Flow Graph via Alternating Propagation for Bug Localization. In Proceedings of the IEEE International Conference on Data Mining (ICDM).

[29] Rui Meng, Ye Liu, Shafiq Rayhan Jotya, Caiming Xiong, Yingbo Zhou, and Semih

Yavuz. 2024. SFR-Embedding-2: Advanced Text Embedding with Multi-stage Training. https://huggingface.co/Salesforce/SFR-Embedding-2_R

[30] Sandeep Muvva, A Eashaan Rao, and Sridhar Chimalakonda. 2020. BuGL–A

Cross-Language Dataset for Bug Localization. arXiv preprint arXiv:2004.08846 (2020).

[31] Feifei Niu, Chuanyi Li, Kui Liu, Xin Xia, and David Lo. 2024. When Deep Learning

Meets Information Retrieval-based Bug Localization: A Survey. Comput. Surveys (2024).

[32] Siru Ouyang, Wenhao Yu, Kaixin Ma, Zilin Xiao, Zhihan Zhang, Mengzhao

Jia, Jiawei Han, Hongming Zhang, and Dong Yu. 2025. RepoGraph: A Graph- Based Approach for Code Repository Understanding. International Conference on Learning Representations (ICLR) (2025).

[33] Binhang Qi, Hailong Sun, Wei Yuan, Hongyu Zhang, and Xiangxin Meng. 2021.

Dreamloc: A deep relevance matching-based framework for bug localization. IEEE Transactions on Reliability 71, 1 (2021), 235–249.

[34] Ladislav Rampásek, Michael Galkin, Vijay Prakash Dwivedi, Anh Tuan Luu, Guy

Wolf, and Dominique Beaini. 2022. Recipe for a General, Powerful, Scalable Graph Transformer. In NeurIPS.

[35] Muhammad Shihab Rashid, Christian Bock, Yuan Zhuang, Alexander Buch-

holz, Tim Esler, Simon Valentin, Luca Franceschi, Martin Wistuba, Prabhu Teja Sivaprasad, Woo Jung Kim, et al. 2025. SWE-PolyBench: A multi-language benchmark for repository level evaluation of coding agents. arXiv preprint arXiv:2504.08703 (2025).

[36] Muhammad Shihab Rashid, Christian Bock, Yuan Zhuang, Alexander Buch-

holz, Tim Esler, Simon Valentin, Luca Franceschi, Martin Wistuba, Prabhu Teja Sivaprasad, Woo Jung Kim, Anoop Deoras, Giovanni Zappella, and Laurent Callot. 2025. SWE-PolyBench: A multi-language benchmark for repository level evaluation of coding agents. arXiv:2504.08703 [cs.SE]

[37] Revanth Gangi Reddy, Tarun Suresh, JaeHyeok Doo, Ye Liu, Xuan Phi Nguyen,

Yingbo Zhou, Semih Yavuz, Caiming Xiong, Heng Ji, and Shafiq Joty. 2025. SweRank: Software Issue Localization with Code Ranking. arXiv preprint arXiv:2505.07849 (2025).

[38] Shubham Sangle, Sandeep Muvva, Sridhar Chimalakonda, Karthikeyan Pon-

nalagu, and Vijendran Gopalan Venkoparao. 2020. DRAST–A deep learning and AST based approach for bug localization. arXiv preprint arXiv:2011.03449 (2020).

[39] Tarun Suresh, Revanth Gangi Reddy, Yifei Xu, Zach Nussbaum, Andriy Mulyar,

Brandon Duderstadt, and Heng Ji. 2024. CoRNStack: High-Quality Contrastive Data for Better Code Ranking. arXiv preprint arXiv:2412.01007 (2024).

[40] Hongyuan Tao, Ying Zhang, Zhenhao Tang, Hongen Peng, Xukun Zhu,

Bingchang Liu, Yingguang Yang, Ziyin Zhang, Zhaogui Xu, Haipeng Zhang, et al. 2025. Code Graph Model (CGM): A Graph-Integrated Large Language Model for Repository-Level Software Engineering Tasks. arXiv preprint arXiv:2505.16901 (2025).

[41] Petar Velickovic, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro

Liò, and Yoshua Bengio. 2017. Graph Attention Networks. CoRR abs/1710.10903 (2017).

[42] Xingyao Wang, Boxuan Li, Yufan Song, Frank F. Xu, Xiangru Tang, Mingchen

Zhuge, Jiayi Pan, Yueqi Song, Bowen Li, Jaskirat Singh, Hoang H. Tran, Fuqiang Li, Ren Ma, Mingzhang Zheng, Bill Qian, Yanjun Shao, Niklas Muennighoff, Yizhe Zhang, Binyuan Hui, Junyang Lin, Robert Brennan, Hao Peng, Heng Ji, and Graham Neubig. 2024. OpenHands: An Open Platform for AI Software Developers as Generalist Agents. doi:10.48550/arXiv.2407.16741 arXiv:2407.16741 [cs].

[43] Chunqiu Steven Xia, Yinlin Deng, Soren Dunn, and Lingming Zhang. 2024. Agent-

less: Demystifying LLM-Based Software Engineering Agents.

[44] Yan Xiao, Jacky Keung, Qing Mi, and Kwabena E. Bennin. 2018. Bug localization

with semantic and structural features using convolutional neural network and cascade forest. In Proceedings of the 22nd International Conference on Evaluation and Assessment in Software Engineering (EASE). 101–111.

[45] Keyulu Xu, Weihua Hu, Jure Leskovec, and Stefanie Jegelka. 2019. How Powerful

are Graph Neural Networks?. In ICLR.

[46] Kai Xu, YiWei Mao, XinYi Guan, and ZiLong Feng. 2025. Web-Bench: A LLM Code

Benchmark Based on Web Standards and Frameworks. arXiv:2505.07473 [cs.AI] https://arxiv.org/abs/2505.07473

[47] An Yang, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoyan Huang,

Jiandong Jiang, Jianhong Tu, Jianwei Zhang, Jingren Zhou, et al. 2025. Qwen2. 5-1m technical report. arXiv preprint arXiv:2501.15383 (2025).

[48] John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao,

Karthik Narasimhan, and Ofir Press. 2024. SWE-agent: Agent-Computer In-terfaces Enable Automated Software Engineering. doi:10.48550/arXiv.2405.15793 GSCC: 0000056 arXiv:2405.15793.

<!-- Source PDF page 10 -->
[Original page 10](assets/page-10.png)

[49] John Yang, Carlos E Jimenez, Alex L Zhang, Kilian Lieret, Joyce Yang, Xindi

Wu, Ori Press, Niklas Muennighoff, Gabriel Synnaeve, Karthik R Narasimhan, et al. 2024. Swe-bench multimodal: Do ai systems generalize to visual software domains? arXiv preprint arXiv:2410.03859 (2024).

[50] John Yang, Carlos E Jimenez, Alex L Zhang, Kilian Lieret, Joyce Yang, Xindi

Wu, Ori Press, Niklas Muennighoff, Gabriel Synnaeve, Karthik R Narasimhan, Diyi Yang, Sida Wang, and Ofir Press. 2025. SWE-bench Multimodal: Do AI Systems Generalize to Visual Software Domains?. In The Thirteenth International Conference on Learning Representations. https://openreview.net/forum?id=riTi q3i21b

[51] Xin Ye, Razvan Bunescu, and Chang Liu. 2014. Learning to rank relevant files for

bug reports using domain knowledge. In Proceedings of the 22nd ACM SIGSOFT Symposium on Foundations of Software Engineering (FSE). 689–699.

[52] Zhongming Yu, Hejia Zhang, Yujie Zhao, Hanxian Huang, Matrix Yao, Ke Ding,

and Jishen Zhao. 2025. OrcaLoca: An LLM Agent Framework for Software Issue Localization.

[53] Daoguang Zan, Zhirong Huang, Wei Liu, Hanwu Chen, Linhao Zhang, Shulin

Xin, Lu Chen, Qi Liu, Xiaojian Zhong, Aoyan Li, et al. 2025. Multi-swe-bench: A multilingual benchmark for issue resolving. arXiv preprint arXiv:2504.02605 (2025).

[54] Daoguang Zan, Zhirong Huang, Wei Liu, Hanwu Chen, Linhao Zhang, Shulin

Xin, Lu Chen, Qi Liu, Xiaojian Zhong, Aoyan Li, Siyao Liu, Yongsheng Xiao, Liangqiang Chen, Yuyu Zhang, Jing Su, Tianyu Liu, Rui Long, Kai Shen, and Liang Xiang. 2025. Multi-SWE-bench: A Multilingual Benchmark for Issue Resolving. arXiv:2504.02605 [cs.SE] https://arxiv.org/abs/2504.02605

[55] Daoguang Zan, Zhirong Huang, Ailun Yu, Shaoxin Lin, Yifan Shi, Wei Liu, Dong

Chen, Zongshuai Qi, Hao Yu, Lei Yu, Dezhi Ran, Muhan Zeng, Bo Shen, Pan Bian, Guangtai Liang, Bei Guan, Pengjie Huang, Tao Xie, Yongji Wang, and Qianxiang Wang. 2024. SWE-bench-java: A GitHub Issue Resolving Benchmark for Java. arXiv:2408.14354 [cs.SE]

[56] Dejiao Zhang, Wasi Uddin Ahmad, Ming Tan, Hantian Ding, Ramesh Nallap-

ati, Dan Roth, Xiaofei Ma, and Bing Xiang. 2024. CODE REPRESENTATION LEARNING AT SCALE. In ICLR.

[57] Jing-Lin Zhang, Ru Xie, Weiquan Ye, Yi-Han Zhang, and Shun-Ke Zhang. 2020.

Exploiting code knowledge graph for bug localization via bi-directional attention. In Proceedings of the 28th International Conference on Program Comprehension. 219–229.

[58] Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang,

Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, et al. 2025. Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. arXiv preprint arXiv:2506.05176 (2025).

[59] Ziye Zhu, Yun Li, Hanghang Tong, and Yu Wang. 2020. Cooba: Cross-project bug

localization via adversarial transfer learning. In Proceedings of the International Joint Conference on Artificial Intelligence (IJCAI).

[60] Weiqin Zou, Enming Li, and Chunrong Fang. 2021. BLESER: Bug localization

based on enhanced semantic retrieval. arXiv preprint arXiv:2109.03555 (2021).

<!-- Source PDF page 11 -->
[Original page 11](assets/page-11.png)

Algorithm 1 AST–Jedi Join for Call and Superclass Edge Construction (Driver)

````text
Require: Python source files F under repository root R
Ensure: Definition nodes 𝑉and directed edges 𝐸call and 𝐸sup
    Data structures
 1: 𝑉←∅
 2: 𝐸call ←∅,  𝐸sup ←∅
 3: line2def ←empty map                                                                     ⊲(file, start_line) ↦→def node
 4: CallSites ←empty map                                                                        ⊲def node ↦→list of (ℓ,𝑐)
 5: SuperTokens ←empty map                                                                    ⊲class node ↦→list of (ℓ,𝑐)
 6: (𝑉, line2def, CallSites, SuperTokens) ←ExtractQueries(F )
 7: (𝐸call, 𝐸sup) ←InferAndJoin(F,𝑉, line2def, CallSites, SuperTokens)
 8: return (𝑉, 𝐸call, 𝐸sup)
````

## A Graph of One Commit (AST & Jedi Details)

This appendix provides implementation-level details for constructing the graph of one commit used in our method, with special emphasis on the exact input/output interface of (i) Tree-sitter AST parsing and (ii) Jedi static inference.

### A.1 Node schema and Edge schema (heterogeneous relations)

We construct a typed node set that jointly models filesystem structure and code-level definitions. Each node has:

- Node type in {directory, file, python_file, class_def, func_def}.

- Address by its path (repository-relative path) and optional name (qualified definition name).

- Text attribute attr[code] storing the raw source (full file for python_file, definition text for class_def/func_def).

- Temporal fields start_commit and end_commit, plus a previous list for version linking (§A.4).

Definition join key. Jedi does not know our graph node IDs; it only returns semantic targets as (module_path, line) pairs (plus metadata). Conversely, Tree-sitter emits graph nodes and their start localizations, but does not robustly resolve dynamic Python name binding. The join key provides a minimal, stable interface shared by both stages. Tree-sitter and Jedi produce complementary information: Tree-sitter reliably identifies where definitions/calls occur in source, while Jedi can often infer what symbol a given source position refers to. To connect Jedi-resolved targets back to our extracted definition nodes, we build an explicit join index (a lookup table) over definitions, using the key:

$$
(\operatorname{relpath}(\text{module\_path}),\text{definition.line})\mapsto\text{def\_node\_id}\tag{4}
$$

This join key is the core bridge between Tree-sitter and Jedi.

What the join key means.

- module_path is returned by Jedi for each inferred candidate and indicates the file where the candidate symbol is defined (an absolute path).

- relpath(module_path) converts that absolute path to a repository-relative path (the same convention used when indexing Tree-sitter-extracted definitions).

- definition.line is the line number (1-indexed) where Jedi believes the inferred definition starts (e.g., the class or def line).

- def_node_id is the unique node identifier assigned during Tree-sitter parsing when we created the corresponding class_def or func_def node. We define a two-stage process to construct the edges, and the detailed edge-construction procedure is shown in Algorithm 1, where the called ExtractQueries is presented as Algorithm 2, and the called InferAndJoin is presented as Algorithm 3.

Important corner cases (observable in our real dumps).

- Builtins / external libraries. Jedi may infer builtins (e.g., super, Exception) whose module_path points to a typeshed file, not the analyzed repository. These candidates cannot be joined to our repository definition nodes, so joined_targets is empty and no graph edge is added.

- Ambiguity. If Jedi returns multiple joinable candidates for a query point, we conservatively add edges to all joinable targets. For detailed information about the glossary of output fields, see table 5. For a single commit snapshot, we extract (directed) edges of four semantic families; each family is stored with both forward and reverse directions:

- Contain / ContainedIn (edge_attr 0 / 1): hierarchical containment from directory→file→class→function.

- Call / CalledBy (edge_attr 2 / 3): inter-procedural call dependencies between definition nodes.

- Superclass / Subclass (edge_attr 4 / 5): inheritance dependencies where a subclass node points to its superclass node.

<!-- Source PDF page 12 -->
[Original page 12](assets/page-12.png)

Algorithm 2 ExtractQueries: Tree-sitter Extraction of Definitions and Query Points

````text
Require: Files F
Ensure: 𝑉, line2def, CallSites, SuperTokens
 1: 𝑉←∅
 2: line2def ←empty map
 3: CallSites ←empty map
 4: SuperTokens ←empty map
 5: for all 𝑓∈F do
 6:    𝑇←TreeSitterParse(𝑓)
                                                                                                 ⊲Register definition nodes
 7:    for all 𝑑∈DefNodes(𝑇) do                                              ⊲class_definition or function_definition
 8:       𝑣←CreateDefNode(𝑑)
 9:       𝑉←𝑉∪{𝑣}
 10:        (ℓ𝑑,𝑐𝑑) ←StartPoint(𝑑)
 11:       line2def (NormPath(𝑓), ℓ𝑑)  ←𝑣
 12:       CallSites[𝑣] ←[ ]
 13:       if 𝑑is a class_definition then
 14:           SuperTokens[𝑣] ←[ ]
 15:           for all 𝑠∈SuperclassTokens(𝑑) do
 16:              (ℓ𝑠,𝑐𝑠) ←StartPoint(𝑠)
 17:              append (ℓ𝑠,𝑐𝑠) to SuperTokens[𝑣]
 18:           end for
 19:       end if
 20:    end for
                                                                                   ⊲Collect call sites per enclosing definition
 21:    for all 𝑐∈CallNodes(𝑇) do                                                                            ⊲call nodes
 22:       𝑑←EnclosingDef(𝑐)                                                     ⊲innermost enclosing class/func definition
 23:       if 𝑑≠∅then
 24:           (ℓ𝑐,𝑐𝑐) ←StartPoint(𝑐)
 25:           ℓ𝑑←StartPoint(𝑑).ℓ
 26:           𝑣←line2def (NormPath(𝑓), ℓ𝑑)
 27:           append (ℓ𝑐,𝑐𝑐) to CallSites[𝑣]
 28:       end if
 29:    end for
 30: end for
 31: return (𝑉, line2def, CallSites, SuperTokens)
````

- Previous / Next (edge_attr 6 / 7): temporal linkage between successive versions of the same entity across commits.

### A.2 Tree-sitter stage

To illustrate the above process more intuitively, we take a real code repository, poetry2, as an example. We analyze two compact files to demonstrate both (i) joinable inheritance and (ii) a joinable call.

````python
poetry/src/poetry/utils/env/exceptions.py
  class EnvError(Exception): ...
  class IncorrectEnvError(EnvError): ...
  class EnvCommandError(EnvError): ...
poetry/src/poetry/utils/threading.py
  class AtomicCachedProperty(functools.cached_property[T]): ...
  def atomic_cached_property(...):
      return AtomicCachedProperty(func)
````

2https://github.com/python-poetry/poetry

<!-- Source PDF page 13 -->
[Original page 13](assets/page-13.png)

Algorithm 3 InferAndJoin: Jedi Inference, Join, and Edge Materialization

````text
Require: Files F ; nodes 𝑉; maps line2def, CallSites, SuperTokens
Ensure: Edges 𝐸call, 𝐸sup
 1: 𝐸call ←∅,  𝐸sup ←∅
 2: for all 𝑓∈F do
 3:    script ←JediScript(path = 𝑓)
 4:    for all 𝑣∈𝑉such that FileOf(𝑣) = 𝑓do
                                                                                                           ⊲(a) Call edges
 5:       for all (ℓ,𝑐) ∈CallSites[𝑣] do
 6:           P ←Infer(script, ℓ,𝑐)
 7:           for all 𝑝∈P do
 8:              if ModulePath(𝑝) ≠∅and DefLine(𝑝) ≠∅then
 9:                 𝑘← NormPath(ModulePath(𝑝)), DefLine(𝑝)
 10:                 if 𝑘∈line2def then
 11:                    𝑢←line2def[𝑘]
 12:                    𝐸call ←𝐸call ∪{(𝑣,𝑢)}
 13:                 end if
 14:              end if
 15:           end for
 16:       end for
                                                                                ⊲(b) Superclass edges (subclass →superclass)
 17:       if 𝑣is a class_def node then
 18:           for all (ℓ,𝑐) ∈SuperTokens[𝑣] do
 19:              P ←Infer(script, ℓ,𝑐)
 20:              for all 𝑝∈P do
 21:                 if ModulePath(𝑝) ≠∅and DefLine(𝑝) ≠∅then
 22:                    𝑘← NormPath(ModulePath(𝑝)), DefLine(𝑝)
 23:                    if 𝑘∈line2def then
 24:                       𝑢←line2def[𝑘]
 25:                       𝐸sup ←𝐸sup ∪{(𝑣,𝑢)}
 26:                    end if
 27:                 end if
 28:              end for
 29:           end for
 30:       end if
 31:    end for
 32: end for
 33: return (𝐸call, 𝐸sup)
````

Input. Tree-sitter operates on each .py file (full source text) at a given commit. It produces an AST from which we identify:

- class_definition nodes ⇒create class_def graph nodes;

- function_definition nodes ⇒create func_def graph nodes;

- call nodes ⇒collect call-site spans under the enclosing definition node;

- superclasses field in a class definition ⇒collect the token spans of each base class expression.

Output contract for Jedi. Crucially, the Tree-sitter stage does not resolve targets. Instead, it emits source coordinates for later inference:

- Call sites: a list of (ℓ,𝑐) spans (start_point, end_point) for each call node.

- Superclass tokens: a list of (ℓ,𝑐) spans for each base class token in class Model(Base): .... All coordinates are 1-indexed, matching the expected API of jedi.Script.infer(line, column). The following excerpt shows the actual Tree-sitter extraction for Poetry and how (i) the superclass token span is recorded for local inheritance and (ii) the enclosing function contains the call-site span:

````json
{
  "type": "class_def",
  "path": ".../poetry/src/poetry/utils/env/exceptions.py",
  "qualname": ".IncorrectEnvError",
````

<!-- Source PDF page 14 -->
[Original page 14](assets/page-14.png)

Table 5: Output Fields of the AST Processing Pipeline

````text
Component        Field Name               Type/Format          Description
                   id                        Integer                Unique node identifier assigned incrementally during AST
                                                                    traversal.
                   type                      Enum                 Node type in the abstract syntax tree: {directory,
Tree-sitter Output                                                  python_file, class_def, func_def}
                   path                      String (absolute path)    Absolute filesystem path; later converted to repository-
                                                                    relative path in the dataset.
                   qualname                 String (dotted notation)  Qualified  name  constructed  during  traversal  (e.g.,
                                             or null                .IncorrectEnvError.__init__) for definition nodes;
                                                                    null otherwise.
                   start                     [𝑙𝑖𝑛𝑒,𝑐𝑜𝑙𝑢𝑚𝑛]          Start coordinates of the definition (class or def keyword).
                   code                      String                 Raw source code: full file for python_file; definition text
                                                                    for class_def/func_def.
                   superclasses             List of objects           For class_def nodes: base-class expressions with text,
                                                                    start, and end fields.
                   calls                     List of objects           For definition nodes: call expressions found within the
                                                                    definition. Each entry includes:
                                                                       – text: exact source substring of the call.
                                                                       – start/end: span coordinates; start used as Jedi
                                                                    query point.
                   repo_root                String                 Repository root path for computing relative paths.
                   files[*].file            String                 File being analyzed by Jedi (repository-relative).
                   files[*].defs[*].def     String                 Enclosing definition (caller/subclass) for which relations
                                                                    are inferred.
Jedi Output
                   def_start                 [𝑙𝑖𝑛𝑒,𝑐𝑜𝑙𝑢𝑚𝑛]          Start coordinates of the enclosing definition.
                   calls[*]                 List of objects           Results for each Tree-sitter call-site query:
                                                                       – call_text, call_start: call expression and query
                                                                    coordinates.
                                                                       – candidates: raw Jedi candidates (includes builtins),
                                                                    each with:
                                                                           • name, type, full_name, module_path, line.
                                                                       – joined_targets: subset of candidates matching
                                                                    line2defdict. Each includes:
                                                                           • join_key = (relpath(module_path), line)
                                                                           • target_node_id, target_qualname
                   superclasses[*]          List of objects           Similar structure to calls[*], for superclass token queries
                                                                    in class definitions.
````

````json
  "start": [16, 1],
  "superclasses": [
    { "text": "EnvError", "start": [16, 25], "end": [16, 33] }
  ]
},
{
  "id": 2,
  "type": "class_def",
  "path": ".../poetry/src/poetry/utils/threading.py",
  "qualname": ".AtomicCachedProperty",
  "start": [21, 1],
  "superclasses": [
    { "text": "functools.cached_property[T]", "start": [21, 28], "end": [21, 56] }
  ],
  "calls": []
},
````

<!-- Source PDF page 15 -->
[Original page 15](assets/page-15.png)

````json
{
  "id": 7,
  "type": "func_def",
  "path": ".../poetry/src/poetry/utils/threading.py",
  "qualname": ".atomic_cached_property",
  "start": [52, 1],
  "calls": [
    { "start": [69, 12], "end": [69, 38], "text": "AtomicCachedProperty(func)" }
  ]
}
````

### A.3 Jedi stage

Input. For each Python file, we instantiate a Jedi script object bound to that file: script ←jedi.Script(path=python_file_path). For each call-site start coordinate (ℓ,𝑐) collected by Tree-sitter, we query:definitions ←script.infer(ℓ,𝑐). Similarly, for each superclass token start coordinate, we query infer to resolve the base class definition.

Output. Jedi returns a list of candidate symbolic targets. We keep candidates only if module_path is not None (filters out builtins / unknown) and the candidate can be joined back to a known extracted definition via the join key (relpath(module_path), line). When multiple candidates match, we conservatively add edges to all joinable targets. The following excerpt shows the actual Jedi outputs and join-back targets in Poetry. Importantly, edges are created only from joined_targets:

````json
{
  "token_text": "EnvError",
  "token_start": [16, 25],
  "candidates": [
    {
      "name": "EnvError",
      "type": "class",
      "module_path": ".../poetry/src/poetry/utils/env/exceptions.py",
      "line": 12
    }
  ],
  "joined_targets": [
    {
      "join_key": ["src/poetry/utils/env/exceptions.py", 12],
      "target_qualname": ".EnvError"
    }
  ]
}
````

````json
{
  "call_text": "AtomicCachedProperty(func)",
  "call_start": [69, 12],
  "candidates": [
    {
      "name": "AtomicCachedProperty",
      "type": "class",
      "module_path": ".../poetry/src/poetry/utils/threading.py",
      "line": 21
    }
  ],
  "joined_targets": [
    {
      "join_key": ["src/poetry/utils/threading.py", 21],
      "target_qualname": ".AtomicCachedProperty"
    }
  ]
}
````

<!-- Source PDF page 16 -->
[Original page 16](assets/page-16.png)

### A.4 Temporal metadata and “graph of one commit”

The repository evolves across commits, and the graph must support selecting a commit-local view. Each node is therefore associated with a lifespan interval: 

$$
[\text{start\_commit},\text{end\_commit})\tag{5}
$$

where end_commit is none if the node remains alive at the end of the analyzed history. When a path or definition is re-introduced (same path and name), we link the new node to its prior version via a directed previous edge (and a reverse next edge).

Commit-local subgraph. For any target commit with topological timestamp 𝑡, the graph of one commit is obtained by selecting nodes with:

$$
\text{starttimestamp}\le t<\text{endtimestamp}\tag{6}
$$

and retaining edges whose endpoints are both alive at 𝑡. This yields a heterogeneous snapshot graph grounded in a single commit.

Timestamp propagation and call-closure. Two additional post-processing steps improve temporal consistency:

- Containment-consistent lifespans: end timestamps are propagated from containers to contained nodes so that a child cannot outlive its parent in the containment hierarchy.

- Call-closure across versions: if a caller calls an older version of a callee, and that callee has a next version, we add a call edge to the newer version when the lifespans overlap. This reduces false “stale-target” calls when code is updated across commits.

## B Additional Branchy Commit-DAG Examples

To further illustrate that our repositories exhibit genuine branching and merging (beyond a single chain), we provide additional branchy DAG visualizations extracted from real repositories in our dataset. In each panel, we use the same color convention as Figure 10b: blue for the global longest path, orange for the test-time prefix ending at a bug-associated commit (when available), red for the bug-associated commit, and gray for off-longest-path commits that realize branches and merges.

## C Incremental Building Details

### C.1 Definitions and measurement protocol

Commit path. For temporal indexing we use a single, consistent commit sequence per repository (the same path used during graph construction), i.e., the selected “longest path” extracted from the repository commit DAG. All per-commit statistics below are computed along this path.

Changed/Total ratio. For each commit on the path, we compute: (i) Total: the number of Python files in the repository at that commit (tree traversal); (ii) Changed: the number of distinct Python files that appear in the patch between the previous commit and the current commit (diff over a_path/b_path). The ratio is Changed/Total. This ratio directly proxies the fraction of the codebase that would require reparsing in an incremental pipeline, versus a full rebuild that reparses all files.

Node update magnitude. Using the temporal node semantics (start_commit, end_commit), we compute per-commit counts of: (i) nodes added at a commit (nodes whose start_commit equals that commit); (ii) nodes removed at a commit (nodes whose end_commit equals that commit). These counts are shown as smoothed time series for readability, while preserving overall trends.

Interpretation. If most commits have small Changed/Total, then an incremental builder avoids repeated full-graph reconstruction. If node update magnitudes remain bounded, then the temporal graph can be maintained with localized edits, which also benefits downstream pipelines (e.g., embeddings/feature updates) that can reuse untouched parts.

### C.2 Additional repositories

We provide additional per-repository diagnostic figures using the same plotting routine, to demonstrate that the observed incremental behavior is not specific to a single project. Figures are generated from real repositories and their corresponding graph construction outputs.

### C.3 Implementation notes

Patch to changed-file set. For each adjacent commit pair on the selected path, we collect the set of files affected by the diff, filtering to .py. This file set gates reparsing and local edge updates.

Temporal node semantics. Nodes are versioned by identity keys (path/name for definitions and paths), enabling reuse across commits and explicit closure when removed. When an entity reappears, a new node is created and linked to its prior version via a version edge (e.g., Previous/Next). This produces a compact temporal trace without duplicating the entire repository state at each commit.

Reverse edges. Edges that are straightforward inversions of forward relations (e.g., CalledBy from Call) are constructed in a post-processing pass. This keeps incremental updates focused on forward extraction while still providing a fully usable bidirectional graph for downstream consumption.

<!-- Source PDF page 17 -->
[Original page 17](assets/page-17.png)

Limitations of the plotted proxy. Changed/Total is a conservative file-level proxy: a changed file may only touch a small region, and some edits may not change the extracted entities. Nevertheless, it directly captures the dominant cost driver for AST-based extraction (parsing), and is therefore a faithful indicator of incremental savings at scale.

## D Temporal Relation Among Commits

We collect each repository’s full development history (commits, pull requests, and issues) and model the commit history as a directed acyclic graph (DAG), where edges encode parent-to-child commit ancestry induced by branching and merging. While the DAG represents the true history, it only defines a partial order: commits on different branches are often incomparable without additional assumptions, which makes it difficult to assign a single consistent temporal index required by most sequence-based temporal models and time-conditioned graph learning objectives. To obtain a total order that is both well-defined and reproducible, we linearize the commit DAG by extracting a longest path and using it as the canonical timeline for the repository. Concretely, we compute the longest path using dynamic programming on the commit DAG and use its topological order as the repository’s temporal axis. Training vs. testing. For training, we use the global longest path of the repository history to define a consistent time index shared across all training samples. For testing on a bug report, we restrict the timeline to the prefix of the longest path that terminates at the bug-associated commit (obtained via the linked PR/issue metadata), thereby preventing information leakage from future commits while preserving a total order within the accessible history. Empirical characteristics. Figure 10 summarizes the coverage distribution of longest-path linearization across our repositories and illustrates a concrete example3 how the bug commit and the selected paths are positioned within a branchy DAG. The distribution indicates that many repositories exhibit strong mainline dominance (high longest-path coverage), while some repositories are substantially more branch/merge heavy. Importantly, regardless of the exact coverage, longest-path linearization provides a principled and deterministic way to impose an ordering when cross-branch temporal comparison is otherwise ill-defined.

## E Task/Label Collection Details

### E.1 Issue–PR linking regex and keyword set.

We follow GitHub’s documented closing keywords and common variants. Let K be the keyword set:

````text
{close, closes, closed, fix, fixes, fixed, resolve, resolves, resolved,
close issue, closes issue, closed issue, fix issue, fixes issue, fixed issue,
resolve issue, resolves issue, resolved issue, close the issue, closes the issue,
closed the issue, fix the issue, fixes the issue, fixed the issue, resolve the issue,
resolves the issue, resolved the issue, solve, solves, solved, solve issue, solves issue,
solved issue, solve the issue, solves the issue, solved the issue}.
````

We match issue numbers with:

````text
(?i)(?:\b(?:KEYWORDS)\b\s*#(\d+))
````

where KEYWORDS is the |-joined set above. Before matching, we remove HTML comments with:

````text
(?s)<!–.*?–>.
````

We search over the concatenation of PR title, PR body, and all commit messages in the PR. We de-duplicate issue IDs and drop self-references where the extracted issue number equals the PR number.

Implementation note (dataset schema). In our crawler output, the issues field is a list of integers whose first element is a dummy sentinel -1; the remaining elements are linked issue numbers. For storage efficiency, the issues_info field is a single string formed by concatenating JSON-serialized issue dictionaries with the separator #@!@# .

### E.2 Exact regexes and text normalization.

We explicitly mirror GitHub’s closing-keyword convention.4 Our extraction proceeds in three steps: (i) build a search string by concatenating the PR title, PR body, and all commit messages in the PR; (ii) remove HTML comments; and (iii) match keyword–issue-number patterns case-insensitively.

3This schematic shows a local portion of the real commit DAG from the astropy repository: https://github.com/astropy/astropy. 4https://docs.github.com/en/issues/tracking-your-work-with-issues/linking-a-pull-request-to-an-issue

<!-- Source PDF page 18 -->
[Original page 18](assets/page-18.png)

````text
(HTML comment stripping)
(?s)<!–.*?–>
beginequation6pt] (Issue reference extraction)
(?i)(?:\b(?:KEYWORDS)\b\s*#(\d+))
````

Post-processing rules. We deduplicate extracted issue numbers, and remove self-references where an extracted number equals the PR number. If a PR references multiple issues (common in maintenance PRs), we keep all matched issue IDs; the downstream task can either treat them as separate examples or keep the unioned issue text depending on the experiment design. Our default dataset construction keeps all linked issues but enforces leakage-safe text usage (next subsection).

### E.3 Leakage control and input text construction.

The benchmark task is localization from a bug report. To preserve realism and avoid trivial shortcuts, we strictly control what textual fields are used as model input:

- Used as input: issue title and the issue’s initial description body (the first message written by the reporter).

- Excluded from input: issue comments (discussion thread), PR discussion/reviews, PR body (fix explanation), and code diffs/patches.

Rationale: issue comments and PR text frequently include the solution, a patch, or explicit file paths, which would leak labels and substantially inflate localization performance. We still retain these fields in the raw crawl output for auditing and analysis, but they are not fed to models during training/evaluation.

### E.4 Rule-based issue body parsing (template headings).

Many mature repositories use issue templates (e.g., GitHub forms or Markdown templates) that organize reports into heading-delimited sections. We exploit this structure to obtain cleaner, comparable fields across repos.

Heading segmentation. We split the issue body into sections using Markdown headings (two or more #) and capture each heading title with its following content:

````text
ˆ#2,\s*(.+?)\s*\n(.*?)(?=ˆ#2,\s|\Z)
````

We run this with re.MULTILINE | re.DOTALL. Any residual text not under a recognized heading is appended into an others field.

Slot mapping heuristics. We normalize headings to lowercase and map common headings to canonical slots: bug_desc, reproduce, expected_behavior, actual_behavior, version, require, solution, and others. We include both exact template matches (repo-specific phrasing) and robust fuzzy matching rules (e.g., headings containing “expected”, “actual”, “reproduce”, “version”). This design makes the parser resilient to minor template variations and partial/informal reports.

Additional signal extraction (code and tracebacks). Beyond headings, we explicitly extract three signals that are highly predictive for localization:

- Code blocks (verbatim content inside triple backticks), often containing minimal reproductions.

- Tracebacks (if present), which frequently reveal the failing call chain.

- Traceback frames (file paths, line numbers, function names), enabling fine-grained error localization analysis.

````text
(Code blocks)
“‘(.+?)“‘
beginequation4pt] (Traceback body)
Traceback \(most recent call last\):(.+?)(?=ˆ‘“|\Z)
beginequation4pt] (Traceback frames)
File "(.+?)", line (\d+), in (.+?)(?:\s*\n|$)
````

We store the full traceback text, the final non-empty error line (error_statement), and the last referenced file/function (when available).

### E.5 LLM segmentation prompt.

When LLM segmentation outputs are available, we use them as an optional, higher-recall alternative to rule-based parsing. Critically, the prompt instructs the model to preserve original wording and perform non-overlapping assignment (each span goes to exactly one slot), minimizing paraphrase-induced distribution shift. Bug-report segmentation (verbatim prompt excerpt):

<!-- Source PDF page 19 -->
[Original page 19](assets/page-19.png)

````text
Your task is to categorize the content of an bug report issue into the following sections. Use the exact original text from
the issue—do not modify or paraphrase anything. Assign each part to exactly one category. If a category has no relevant
content, leave it empty. Return a json format dictionary with the specified keys:
1. Bug Description
2. Reproduction
3. Expected Behavior
4. Actual Behavior
5. Environment
6. Other
Rules: preserve wording; do not omit/merge; empty slot →"".
<issues> {issue_str} </issues>
````

Feature-request segmentation (verbatim prompt excerpt):

````text
Your task is to categorize the content of an feature request issue into the following sections. Use the exact original
text—do not modify or paraphrase.
1. Feature Description
2. Proposed Solution
3. Other
````

Post-processing. We discard any intermediate “thoughts” field (if present) and keep only the segmented text spans for downstream use. This makes the segmentation output auditable and prevents hidden rationales from entering the dataset.

### E.6 Label extraction and graph mapping details.

We define ground truth using what the fixing PR actually changed:

- Source of truth: PR-level file list and patches from the GitHub API.

- Python-only filter: keep only files ending with .py.

- Snapshot alignment: associate the PR with its base_commit_sha; map file paths to nodes in the repository graph snapshot valid at that commit.

- Empty-label handling: if no changed Python file maps to a snapshot file node, the example is discarded.

This procedure yields objective, reproducible labels and ensures the supervision aligns with the exact node universe visible to the model at that time. At the same time, the detailed information about Quality Controls and edge cases is as follows:

- Patch availability: we skip PRs with missing file patches (rare API artifact) to avoid silently corrupting labels.

- Duplicate issue references: repeated issue numbers are removed to prevent overweighting a single issue.

- Multiple issues per PR: we retain all linked issues; downstream experiments can select the primary issue, concatenate multiple issue texts, or sample one issue per PR for evaluation stability.

- Non-templated issues: if no headings are present, the parser falls back to storing remaining text in others and still extracts code/traceback signals when possible.

## F Similarity Feature

Figure 11 summarizes the distribution of node text lengths across our nine repositories using the 50th/90th/99th percentiles (computed over sampled nodes per repository; lengths are measured in characters on the canonicalized node text). A consistent heavy-tailed pattern emerges: the median node text is relatively short, while the upper tail (p99) is orders of magnitude larger, reflecting that most nodes correspond to small code units (e.g., short functions or identifiers), whereas a small fraction corresponds to very large entities (e.g., large files or long definitions). This long-tail structure is important for feature construction because embedding computation must be robust to extreme-length inputs: without truncation and batching, a few very long nodes would dominate memory/latency and introduce instability. Accordingly, our implementation uses batched encoding with a fixed maximum token length, ensuring predictable computational cost while still capturing semantics for the majority of nodes; the remaining long-text nodes are represented by truncated embeddings, which our downstream results show are sufficient for stable similarity-based retrieval and learning. Finally, the fact that the quantile curves are broadly consistent across repositories suggests that the text/feature pipeline is not overfit to a single codebase and can be applied uniformly in a multi-repository setting. Similarity is computed by inner product between node embeddings and query embeddings, yielding a per-node similarity vector (one dimension per rewritten query). We validate similarity as a feature via a positives vs. negatives probe:

- Positives: nodes edited by the patch.

<!-- Source PDF page 20 -->
[Original page 20](assets/page-20.png)

| Repository | Type-5 | Test-Bin | Topdir |
| --- | --- | --- | --- |
| astropy | 0.85475 | 0.97975 | 0.98125 |
| dvc | 0.81475 | 0.98925 | 0.97150 |
| ipython | 0.82450 | 0.93950 | 0.94400 |
| pylint | 0.83250 | 0.87475 | 0.51375 |
| scipy | 0.87500 | 0.96675 | 0.90475 |
| sphinx | 0.83525 | 0.95300 | 0.93325 |
| streamlink | 0.75450 | 0.97700 | 0.94075 |
| xarray | 0.92950 | 0.91225 | 0.77400 |
| geopandas | 0.92350 | 0.98775 | 0.94750 |

Table 6: Linear probe test accuracy on frozen node embeddings across nine repositories. (each repo: sample_size=20,000; 80/20 train/test split; 10 epochs). Tasks: Type-5 = directory/file/python-file/class/function; Test-Bin = test-related path vs non-test; Topdir = top-level directory multi-class (top-K frequent + other).

- Hard negatives: class/function nodes in the same modified files but not edited (obtained from file node contain lists, excluding positives).

- Random negatives: randomly sampled class/function nodes outside the positive/hard-negative sets.

For each node, we score similarity as max𝑞sim(𝑣,𝑞) (maximum over rewritten queries). We report ROC-AUC using a tie-aware rank statistic (Mann–Whitney formulation), which directly measures the probability that a randomly drawn positive has a higher similarity score than a randomly drawn negative.

### F.1 Linear Probes on Frozen Embeddings

To further verify that embeddings preserve code-related semantics, we conduct linear-probe experiments: if a simple linear classifier can accurately predict labels from frozen embeddings, then the embeddings must encode linearly accessible semantic/structural information [1]. We evaluate 3 tasks:

(1) node_type_5way: directory / file / Python file / class def / func def.

(2) is_test_binary: test-like paths vs non-test (path contains test/tests/pytest or suffix _test.py).

(3) topdir_multi: top-level directory classification (top-𝐾most frequent, others →other).

We train a single linear layer with cross-entropy (AdamW) on an 80/20 train/test split of sampled nodes (sample_size=20,000 per repository; 10 epochs). Table 6 reports the final test accuracy.

### F.2 Similarity Case Studies

To complement our quantitative analyses, we provide qualitative similarity case studies. For each repository, we show (i) a real issue report and (ii) several top-ranked code snippets retrieved purely by our similarity feature. These examples serve two purposes: they make the retrieval signal interpretable to readers, and they verify that high similarity corresponds to semantically relevant code regions rather than accidental lexical overlap.

<!-- Source PDF page 21 -->
[Original page 21](assets/page-21.png)

![figure 12 p21 — source page 21](assets/figure-12-p21.png)

<!-- Source PDF page 22 -->
[Original page 22](assets/page-22.png)

![figure 12 p22 — source page 22](assets/figure-12-p22.png)

Astropy. Issue #5138 and its top-ranked retrieved snippets (sorted by similarity).

<!-- Source PDF page 23 -->
[Original page 23](assets/page-23.png)

![figure 12 p23 — source page 23](assets/figure-12-p23.png)

<!-- Source PDF page 24 -->
[Original page 24](assets/page-24.png)

![figure 12 p24 — source page 24](assets/figure-12-p24.png)

<!-- Source PDF page 25 -->
[Original page 25](assets/page-25.png)

![figure 12 p25 — source page 25](assets/figure-12-p25.png)

<!-- Source PDF page 26 -->
[Original page 26](assets/page-26.png)

![figure 12 p26 — source page 26](assets/figure-12-p26.png)

DVC. Issue #998 and its top-ranked retrieved snippets (sorted by similarity).

<!-- Source PDF page 27 -->
[Original page 27](assets/page-27.png)

![figure 12 p27 — source page 27](assets/figure-12-p27.png)

<!-- Source PDF page 28 -->
[Original page 28](assets/page-28.png)

![figure 12 p28 — source page 28](assets/figure-12-p28.png)

Pylint. Issue #1973 and its top-ranked retrieved snippets (sorted by similarity).

Figure 12: Qualitative similarity case studies across repositories. For each repository, we present a real issue report followed by several code snippets with high similarity to the issue-derived queries. This qualitative evidence complements the quantitative AUC results by illustrating what the similarity feature actually retrieves: top-ranked snippets are typically topically and semantically aligned with the bug report, providing an interpretable retrieval-oriented prior for downstream graph learning.

## G Feature Validation

We validate feature construction on 9 repositories: astropy, dvc, ipython, pylint, scipy, sphinx, streamlink, xarray, and geopandas. Figure 13 reports our main feature-validation results (aggregate across repositories, plus one representative per-issue example). We keep the detailed protocols and additional qualitative evidence in Appendix F–F.2.

What this validates. Similarity as a feature (Fig. 13a–b). We score each node by 𝑠(𝑣) = max𝑖h⊤ 𝑣h𝑞𝑖and evaluate whether similarity alone can rank patched (edited) code nodes above negatives. We quantify this with ROC-AUC on two pairings: positives vs. random negatives and positives vs. hard negatives, where hard negatives are unedited class/function nodes in the same modified file(s). As expected, similarity strongly separates positives from random negatives (high AUC), while separation against hard negatives is more challenging because those nodes share file-level topical context by construction. Embedding semantics (Fig. 13c). We additionally train linear probes (single-layer classifiers) on frozen node embeddings and obtain high test accuracy on multiple structural/semantic tasks (node kind, test vs. non-test, and top-level module), indicating that embeddings preserve meaningful signals beyond surface lexical overlap. The encoder outputs near unit-norm vectors, which keeps similarity scores numerically stable across repositories (Appendix Fig. 11).

## H Method details and diagnostics

The overarching goal of anchor node and query augmentation is to convert an unstructured issue report into graph-addressable signals: a compact set of candidate code nodes that can serve as a task-conditioned entry point for downstream components (retrieval, reranking, or query-aware graph learning). The specific methodology is largely inspired by Code Graph Models (CGM) [40]. Importantly, we treat the anchor node as a task-specific interface rather than a permanent graph rewrite: the repository graph remains unchanged, while per-issue connectivity is stored as artifacts that are easy to cache, inspect, and reproduce.

Rewriter outputs as structured retrieval cues. Given an issue report, the Rewriter produces two complementary structured views. The Extractor output lists concrete code entities (especially file paths) and a small set of meaningful keywords, encouraging precise lexical grounding when identifiers are explicitly mentioned. The Inferer output generates up to five search-style queries as complete sentences,

<!-- Source PDF page 29 -->
[Original page 29](assets/page-29.png)

encouraging semantic generalization when reports describe behavior without naming specific symbols. We enforce a delimiter-based output schema (Appendix I) so that outputs are machine-readable and robust to minor formatting drift.

Lexical anchors (Extractor channel). Entities and keywords are matched against node strings (node name and, for file/module nodes, node path) using RapidFuzz5. For each extracted item we keep the top-3 matches and take the union as 𝑃ext, stored as extractor_anchor_nodes. This channel is typically high-precision when the report contains explicit identifiers, but it can under-cover purely behavioral descriptions; this motivates adding a semantic channel.

Semantic anchors (Inferer channel). Rewritten queries are embedded by Qwen3-Embedding-8B served through vLLM [19] and cached in SafeTensors format for efficient reuse. We perform dense similarity search using FAISS [17]; for each query we retrieve top-𝑘nearest nodes and store them as inferer_anchor_nodes (a list of 𝑚top-𝑘lists). In our stored artifacts, inferer anchors are recorded as local indices within the time-sliced node list; for analysis, these indices are mapped back to global node ids so that set operations against ground-truth node ids are well-defined.

Time-consistent retrieval. Repository graphs are temporal: nodes may appear and disappear across commits. For each issue we compute an issue_time index and restrict retrieval to nodes whose lifespan covers that time. This time slicing enforces causality (no retrieving nodes that did not yet exist) and reduces the candidate pool, which improves both efficiency and interpretability of the retrieved anchors.

Unified anchor set and hit/recall metric. We define the final prediction set as 𝑃= 𝑃ext ∪𝑃inf, where 𝑃inf denotes the semantic anchors mapped to global ids. To quantify how well anchors cover the ground-truth region, we report per-issue hit/recall: hit = |𝑃∩𝐺|

|𝐺| , where 𝐺is either (i) modified file nodes or (ii) patched class/function nodes. We average the metric over issues with non-empty 𝐺. Figure 14 provides a compact diagnostic of anchor quality. Using all anchors achieves an issue-count weighted mean hit/recall of ≈0.467 on modified files and ≈0.380 on patched nodes, whereas Extractor-only anchors achieve ≈0.306 and ≈0.161, respectively. Beyond the numbers, the qualitative interpretation is consistent: the Extractor channel excels when the issue names identifiers, while the Inferer channel compensates when the report is descriptive and behavioral; their union improves robustness across repositories and writing styles.

## I Rewriter prompt templates

Following the Rewriter design in CGM [40], we use two prompts per issue: an Extractor prompt (entities + keywords) and an Inferer prompt (search queries). The Extractor prompt is optimized for precise grounding: it asks the model to identify concrete code entities—especially file paths—and to distill a few meaningful keywords. The Inferer prompt is optimized for semantic coverage: it asks the model to express the issue as up to five repository-scoped search queries written as complete sentences. Both prompts enforce explicit delimiter blocks so that a deterministic parser can reliably recover lists; this is crucial because the Retriever consumes these outputs directly (Appendix H). Figure 15 shows the full templates used in our implementation.

5https://github.com/rapidfuzz/RapidFuzz

<!-- Source PDF page 30 -->
[Original page 30](assets/page-30.png)

![figure 15 p30 — source page 30](assets/figure-15-p30.png)

Extractor prompt (entities + keywords).

<!-- Source PDF page 31 -->
[Original page 31](assets/page-31.png)

![figure 15 p31 — source page 31](assets/figure-15-p31.png)

<!-- Source PDF page 32 -->
[Original page 32](assets/page-32.png)

Inferer prompt (search queries)

Figure 15: Prompt templates used by the Rewriter. The Extractor prompt requests (i) a brief analysis and (ii) structured extraction of all mentioned code entities (especially file paths) and a small set of keywords, returned within explicit delimiter blocks. The Inferer prompt requests repository-scoped search queries (up to five) phrased as complete sentences, again within delimiter blocks. This strict output schema decouples the LLM’s free-form reasoning from the machine-readable signals required by the Retriever and makes the pipeline robust and reproducible.

By rewriting the original issue content, we reduce noise (long discussions, environment logs) and convert free-form descriptions into retrieval-friendly signals. To make the intermediate representation concrete, Figure 16 shows real rewriting outputs produced by the prompts above and illustrates what is fed into the Retriever in Appendix H.

## J Rewrite examples

We provide three representative cases (Astropy, DVC, and Pylint) to illustrate the structure and content of the rewritten outputs. Each example includes (i) extracted code entities/keywords that enable precise lexical grounding and (ii) search-style queries that enable semantic retrieval, bridging the gap between natural language issue reports and graph-addressable code nodes.

![figure 16 p32 — source page 32](assets/figure-16-p32.png)

Astropy-5639-Rewrite

<!-- Source PDF page 33 -->
[Original page 33](assets/page-33.png)

![figure 16 p33 — source page 33](assets/figure-16-p33.png)

<!-- Source PDF page 34 -->
[Original page 34](assets/page-34.png)

Dvc-1844-Rewrite

![figure 16 p34 — source page 34](assets/figure-16-p34.png)

Pylint-1973-Rewrite

Figure 16: Examples of Rewriter outputs (Extractor + Inferer) across repositories. For each issue, the Rewriter produces a concise, structured representation: a list of code entities (e.g., file paths and referenced symbols), a small set of keywords, and up to five search-style queries phrased as complete sentences. Entities/keywords are used for fuzzy lexical anchoring over node names and paths, while queries are embedded for semantic similarity search. These intermediate artifacts make the subsequent retrieval step interpretable and enable reproducible, task-conditioned graph access.

## K Temporal Anchors

Motivation. Repository-level bug fixing is often path-dependent: recently edited modules are more likely to be edited again, and entities co-touched in a short window frequently co-occur in subsequent fixes. These dynamics live in the commit history rather than in the static

<!-- Source PDF page 35 -->
[Original page 35](assets/page-35.png)

snapshot graph. A natural approach is to retrieve temporal candidates and inject them into the reranker subgraph, but injection is brittle under a fixed budget: larger candidate lists improve recall yet quickly introduce many irrelevant nodes and edges. More importantly, an “inject then rerank” pipeline can look like a candidate-source swap. We instead make temporal signals change the graph reasoning core.

Overview. We first train an issue-conditioned temporal retriever to output a node prior 𝜋𝑞(𝑣) under strict no-future history (Stage I). At inference, 𝜋𝑞guides where to expand the reranker subgraph (Stage II) and is also converted into residual edge gates that modulate GAT message passing (Stage IV), while keeping the evaluation protocol unchanged.

### K.1 Issue-Conditioned Temporal Prior (GET: Global Event Transformer Retriever)

Retrieval objective aligned to bug localization. Instead of training a temporal model for generic link prediction, we define an issue-conditioned retrieval task: (𝑡𝑏𝑢𝑔, A(𝑞), H≤𝑡𝑏𝑢𝑔) ⇒𝜋𝑞(𝑣) for nodes 𝑣∈𝑉(𝑡𝑏𝑢𝑔), (7)

$$
(t_{bug},\mathcal A(q),\mathcal H_{\le t_{bug}})\Rightarrow\pi_q(v)\quad\text{for nodes }v\in V(t_{bug})\tag{7}
$$

No-future candidate pool. Given anchors A(𝑞), we build a candidate pool C(𝑞) by sampling historical neighbors using only interactions 𝜏≤𝑡𝑏𝑢𝑔. To obtain a stable pool under truncation, we rank candidates by anchor support and recency:

$$
\operatorname{support}(v)=\sum_{a\in\mathcal A(q)}\mathbb I[v\in\mathcal N_{hist}(a,t_{bug})]\tag{8}
$$

$$
\operatorname{recency}(v)=\max_{a\in\mathcal A(q)}\max\{\tau\mid(a,v,\tau)\in\mathcal H_{\le t_{bug}}\}\tag{9}
$$

and keep top candidates sorted by (support, recency).

Temporal Transformer scoring and loss. For each anchor 𝑎∈A(𝑞) we sample a historical neighbor sequence {(𝑛𝑗,𝜏𝑗)}𝐿 𝑗=1 and encode each token with a trainable node embedding plus a time encoding over Δ𝑡= 𝑡𝑏𝑢𝑔−𝜏𝑗. A Transformer encoder yields anchor vectors; we average them to form an issue vector z𝑞and score a candidate node 𝑣by cosine similarity:

$$
s_q(v)=\cos(W_qz_q,W_vz_v)\tag{10}
$$

We optimize a pairwise ranking loss (implemented with softplus):

$$
\mathcal L_{retr}(q)=\frac{1}{|\mathcal P(q)|\,|\mathcal N(q)|}\sum_{g\in\mathcal P(q)}\sum_{n\in\mathcal N(q)}\operatorname{softplus}(s_q(n)-s_q(g)+m)\tag{11}
$$

where P(𝑞) = G(𝑞) ∩C(𝑞) are positives found in the pool and N (𝑞) are sampled negatives. At inference, the retriever outputs a sparse prior 𝜋𝑞(𝑣) for each issue.

### K.2 Prior-Guided Routing for Subgraph Construction

Routing under a fixed budget. Let 𝑉𝑏𝑎𝑠𝑒 𝑞 be the standard GREPO anchor subgraph. We use 𝜋𝑞to decide where to spend additional subgraph budget rather than unioning a long candidate list. Concretely, we take the top-𝑅prior nodes as seeds,

$$
S(q)=\operatorname{TopR}_{v\in V(t_{bug})}\pi_q(v)\tag{12}
$$

expand their neighborhoods on the snapshot graph with hop 𝐻and cap 𝐵𝑒𝑥𝑝,

$$
V_q^{exp}=\operatorname{Extract}(G(t_{bug}),S(q);H,B_{exp})\tag{13}
$$

and form the reranker node set

$$
V_q=(V_q^{base}\cup V_q^{exp})\cap V(t_{bug})\tag{14}
$$

In our strongest setting, we keep no-inject: the prior affects the reranker through routing/expansion and edge gating, without unioning the full Top-𝑁candidate list.

### K.3 Query-Aware GAT Reranker

Node features. The reranker operates on 𝐺𝑞= (𝑉𝑞, 𝐸𝑞) and predicts a relevance score 𝑟𝑞(𝑣) for each 𝑣∈𝑉𝑞. We concatenate query–node similarity, an anchor indicator, and the temporal prior score when available:

$$
\mathbf h_v^{(0)}=[\operatorname{Sim}(v,q);a_v;\sigma(\pi_q(v))]\tag{15}
$$

Optionally, we soften the anchor indicator with the prior (score_into_anchor): 𝑎𝑣←max(𝑎𝑣, 𝜎(𝜋𝑞(𝑣))).

Training objective. We train with the same ranking objective as GREPO: patched nodes in G(𝑞) are positives and other nodes in 𝑉𝑞are negatives. The reranker is trained on 86 repositories and evaluated on 9 held-out repositories under the same filtered issue splits.

<!-- Source PDF page 36 -->
[Original page 36](assets/page-36.png)

Algorithm 4 Core-changed inference for bug localization.

````text
Require: Issue 𝑞, bug time 𝑡𝑏𝑢𝑔, snapshot graph 𝐺(𝑡𝑏𝑢𝑔), anchors A(𝑞), dumped temporal prior 𝜋𝑞.
Require: Budgets: base extraction (𝑘, 𝐵), expansion (𝐻, 𝐵𝑒𝑥𝑝), seed size 𝑅.
 1: 𝑉𝑏𝑎𝑠𝑒 ←Extract(𝐺(𝑡𝑏𝑢𝑔), A(𝑞);𝑘, 𝐵)
    𝑞
 2: 𝑆(𝑞) ←TopR 𝜋𝑞(𝑣)
 3: 𝑉𝑒𝑥𝑝 ←Extract(𝐺(𝑡𝑏𝑢𝑔),𝑆(𝑞);𝐻, 𝐵𝑒𝑥𝑝)
    𝑞
 4: 𝑉𝑞←(𝑉𝑏𝑎𝑠𝑒 ∪𝑉𝑒𝑥𝑝 𝑞  ) ∩𝑉(𝑡𝑏𝑢𝑔)
          𝑞
 5: Build node features h(0) 𝑣  = [Sim(𝑣,𝑞);𝑎𝑣;𝜎(𝜋𝑞(𝑣))] for 𝑣∈𝑉𝑞
 6: Build residual edge gates 𝑔𝑞(𝑒) from endpoint priors (neutral when no temporal signal)
 7: Run query-aware GAT on 𝐺𝑞= (𝑉𝑞, 𝐸𝑞) with edge weights/bias 𝑔𝑞(𝑒)
 8: return TopK(𝑞) by reranker scores 𝑟𝑞(𝑣)
````

Table 7: Key hyperparameters for our best core-changed run (function-level).

````text
Component         Setting
Reranker backbone   GAT (4 layers, 4 heads, hidden dim 128)
Optimization        epochs=10, lr=10−4, weight decay=0
Subgraph extraction  𝑘=1 hop around anchors, max 𝐵=80k nodes
Temporal prior input dumped GETv2 candidates, add_topn=2000 (no-inject)
Routing / expansion  expand_hops=1, expand_topk=150, expand_max_size=80k
Residual edge gate   style=residual_sigmoid, 𝛼=1.0, 𝛾=2.0, 𝑏=0.0, mode=max
````

### K.4 Residual Edge Gating for Structure-Level Fusion

From node priors to edge gates. We convert the node prior into per-edge gates that modulate message passing. For an edge 𝑒= (𝑢, 𝑣) we aggregate endpoint priors by

$$
\eta_q(e)=\max\{\sigma(\pi_q(u)),\sigma(\pi_q(v))\}\tag{16}
$$

$$
g_q(e)=1+\alpha\cdot\left(\operatorname{sigmoid}(\gamma(\eta_q(e)-b))-\frac12\right)\cdot2\tag{17}
$$

where 𝛼controls the strength, 𝛾controls the slope, and 𝑏is a bias. To prevent global damping when the temporal prior has no overlap with the extracted subgraph, we enforce: if both endpoints have zero prior, then 𝑔𝑞(𝑒) = 1; if all nodes in 𝑉𝑞have zero prior, then 𝑔𝑞(𝑒) = 1 for all edges.

Gated message passing. We pass 𝑔𝑞(𝑒) as an edge weight (or attention bias) to the query-aware GAT so that messages on edges with higher temporal support are amplified. This changes the reranker’s message passing without altering the evaluation protocol.

### K.5 Optional: Query-Conditioned Virtual Edges

Compact connectivity augmentation. As an alternative to importing full neighborhoods, we can attach a small number of high-prior nodes as isolated candidates and connect them to anchors using a new edge type 𝑟𝑣𝑖𝑟𝑡:

$$
E_q^{virt}=\{(a,c,r_{virt})\mid a\in\widetilde{\mathcal A}(q),c\in\widetilde{\mathcal C}(q)\}\cup\text{reverse}\tag{18}
$$

where ˜C(𝑞) are the top-𝐾candidates by 𝜋𝑞(capped) and ˜ A(𝑞) are selected anchors. Virtual edges provide a low-noise ablation that still makes the reasoning graph issue-conditioned.

## L Experimental Details

All experiments are conducted on a Linux server equipped with one NVIDIA RTX 4090 GPU. We use PyTorch and PyTorch Geometric to implement the graph neural networks (GNNs). The large language model (LLM) baselines are implemented using their official codebases. We employ the AdamW optimizer with the following hyperparameters: batch size = 1, learning rate = 1e-4, weight decay = 0, number of training epochs = 10, and subgraph hop = 1.

## M The Repositories in GREPO

The full repository names of the GREPO benchmark are shown in Table 8.

<!-- Source PDF page 37 -->
[Original page 37](assets/page-37.png)

Table 8: The full repository names of the GREPO benchmark.

| Repository | Description | URL |
| --- | --- | --- |
| ntc-templates | Multi-vendor network parsing templates | https://github.com/networktocode/ntc-templates |
| wemake-python-styleguide | The strictest and most opinionated python linter | https://github.com/wemake-services/wemake- |
| cryptography | Cryptographic recipes and primitives for Python | https://github.com/pyca/cryptography |
| sphinx | Python documentation generator | https://github.com/sphinx-doc/sphinx |
| xarray | N-D labeled arrays and datasets | https://github.com/pydata/xarray |
| ipython | Interactive computing in Python | https://github.com/ipython/ipython |
| jupyter-ai | Generative AI extension for JupyterLab | https://github.com/jupyterlab/jupyter-ai |
| keras | Deep learning for humans | https://github.com/keras-team/keras |
| llama-stack | Composable building blocks for Llama models | https://github.com/meta-llama/llama-stack |
| pylint | Static code analysis for Python | https://github.com/pylint-dev/pylint |
| transformers | State-of-the-art Machine Learning for Pytorch/TF/JAX | https://github.com/huggingface/transformers |
| django | High-level Python Web framework | https://github.com/django/django |
| matplotlib | Plotting with Python | https://github.com/matplotlib/matplotlib |
| checkov | Infrastructure as Code (IaC) security scanner | https://github.com/bridgecrewio/checkov |
| tox | Command line driven CI frontend and test runner | https://github.com/tox-dev/tox |
| mypy | Optional static typing for Python | https://github.com/python/mypy |
| transitions | A lightweight, object-oriented state machine | https://github.com/pytransitions/transitions |
| yt-dlp | A command-line program to download videos | https://github.com/yt-dlp/yt-dlp |
| mesa | Agent-based modeling framework | https://github.com/projectmesa/mesa |
| conan | The open-source C/C++ package manager | https://github.com/conan-io/conan |
| twine | Utility for publishing packages on PyPI | https://github.com/pypa/twine |
| urllib3 | HTTP library with thread-safe connection pooling | https://github.com/urllib3/urllib3 |
| falcon | The no-nonsense web API framework | https://github.com/falconry/falcon |
| feature_engine | Feature engineering package with sklearn-like APIs | https://github.com/feature-engine/feature_engin |
| filesystem_spec | A specification for pythonic file-systems | https://github.com/fsspec/filesystem_spec |
| Flexget | The multi-purpose automation tool for content | https://github.com/Flexget/Flexget |
| geopandas | Python tools for geographic data | https://github.com/geopandas/geopandas |
| haystack | Orchestration framework for LLM applications | https://github.com/deepset-ai/haystack |
| instructlab | Taxonomy-driven model alignment and tuning | https://github.com/instructlab/instructlab |
| jax | Autograd and XLA for high-performance machine learning | https://github.com/google/jax |
| kedro | A framework for creating reproducible data pipelines | https://github.com/kedro-org/kedro |
| litellm | Call all LLM APIs using the OpenAI format | https://github.com/BerriAI/litellm |
| marshmallow | Simplified object serialization | https://github.com/marshmallow-code/marshma |
| conda | OS-agnostic package and environment manager | https://github.com/conda/conda |
| llama_deploy | Deployment tool for LlamaIndex agentic workflows | https://github.com/run-llama/llama_deploy |
| networkx | Network analysis in Python | https://github.com/networkx/networkx |
| aider | AI pair programming in your terminal | https://github.com/Aider-AI/aider |
| aiogram | Asynchronous framework for Telegram Bot API | https://github.com/aiogram/aiogram |
| ansible-lint | Linter for Ansible playbooks and roles | https://github.com/ansible/ansible-lint |
| arviz | Exploratory analysis of Bayesian models | https://github.com/arviz-devs/arviz |
| astroid | A common base representation of python source code | https://github.com/pylint-dev/astroid |
| astropy | Community Python library for Astronomy | https://github.com/astropy/astropy |
| attrs | Python classes without boilerplate | https://github.com/python-attrs/attrs |
| babel | Internationalization utilities | https://github.com/python-babel/babel |
| beancount | Double-entry bookkeeping computer language | https://github.com/beancount/beancount |
| beets | Music library management system | https://github.com/beetbox/beets |
| briefcase | Tools to package Python code as an app | https://github.com/beeware/briefcase |
| cfn-lint | CloudFormation Linter | https://github.com/aws-cloudformation/cfn-lint |
| Cirq | Library for creating and running quantum circuits | https://github.com/quantumlib/Cirq |
| crawlee-python | Reliable web scraping and browser automation | https://github.com/apify/crawlee-python |
| csvkit | A suite of utilities for converting/working with CSV | https://github.com/wireservice/csvkit |
| datasets | Access to audio, computer vision, and NLP datasets | https://github.com/huggingface/datasets |
| dspy | Framework for programming with language models | https://github.com/stanfordnlp/dspy |
| dvc | Data Version Control for ML projects | https://github.com/iterative/dvc |
| dynaconf | Configuration management for Python | https://github.com/dynaconf/dynaconf |
| faststream | Framework for asynchronous services (Kafka/RabbitMQ) | https://github.com/airtai/faststream |
| flask | A lightweight WSGI web application framework | https://github.com/pallets/flask |
| fonttools | Library for manipulating fonts | https://github.com/fonttools/fonttools |
| icloud_photos_downloader | Command-line tool to download iCloud Photos | https://github.com/icloud-photos-downloader/icl |
| openai-agents-python | Lightweight framework for multi-agent workflows | https://github.com/openai/openai-agents-python |
| patroni | Template for PostgreSQL High Availability | https://github.com/patroni/patroni |
| pipenv | Python Development Workflow for Humans | https://github.com/pypa/pipenv |
| poetry | Python dependency management and packaging | https://github.com/python-poetry/poetry |
| privacyidea | Open Source Two Factor Authentication | https://github.com/privacyidea/privacyidea |
| pvlib-python | Photovoltaic energy modeling | https://github.com/pvlib/pvlib-python |
| PyBaMM | Python Battery Mathematical Modelling | https://github.com/pybamm-team/PyBaMM |
| pydicom | Read, modify and write DICOM files | https://github.com/pydicom/pydicom |

Continued on next page

<!-- Source PDF page 38 -->
[Original page 38](assets/page-38.png)

Table 8 – continued from previous page

| Repository | Description | URL |
| --- | --- | --- |
| pyomo | Python Optimization Modeling Objects | https://github.com/Pyomo/pyomo |
| PyPSA | Python for Power System Analysis | https://github.com/PyPSA/PyPSA |
| python-control | Systems analysis and design | https://github.com/python-control/python-cont |
| python | The Python programming language (CPython) | https://github.com/python/cpython |
| python-telegram-bot | Wrapper for the Telegram Bot API | https://github.com/python-telegram-bot/python- |
| pyvista | 3D plotting and mesh analysis | https://github.com/pyvista/pyvista |
| qtile | A full-featured, hackable tiling window manager | https://github.com/qtile/qtile |
| Radicale | A simple CalDAV (calendar) and CardDAV (contact) server | https://github.com/Kozea/Radicale |
| scipy | Fundamental algorithms for scientific computing | https://github.com/scipy/scipy |
| scrapy-splash | Scrapy+Splash for JavaScript integration | https://github.com/scrapy-plugins/scrapy-splash |
| segmentation_models.pytorch | Semantic segmentation models with pre-trained backbones | https://github.com/qubvel/segmentation_models. |
| shapely | Manipulation and analysis of geometric objects | https://github.com/shapely/shapely |
| smolagents | Minimalist library for agents that think in code | https://github.com/huggingface/smolagents |
| Solaar | Linux device manager for Logitech devices | https://github.com/pwr-Solaar/Solaar |
| sqlfluff | A SQL linter and auto-formatter | https://github.com/sqlfluff/sqlfluff |
| streamlink | CLI utility to pipe streams to video players | https://github.com/streamlink/streamlink |
| tablib | Format-agnostic tabular dataset library | https://github.com/jazzband/tablib |
| torchtune | PyTorch native library for LLM fine-tuning | https://github.com/pytorch/torchtune |
| WeasyPrint | Converts HTML/CSS documents to PDF | https://github.com/Kozea/WeasyPrint |

Table 9: Overlap vs. lag ℓ(Top-𝐾=200). NZ is the percentage of non-empty intersections; Jacc is the mean Jaccard similarity. “GT” uses patch\_related\_node\_ids.

| Lag | CRAFT NZ | CRAFT Jacc | DyGFormer NZ | DyGFormer Jacc | GETv2 NZ | GETv2 Jacc | GT NZ | GT Jacc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 35.9% | 0.118 | 35.9% | 0.118 | 38.7% | 0.102 | 5.5% | 0.013 |
| 2 | 31.5% | 0.090 | 31.5% | 0.090 | 37.3% | 0.088 | 4.2% | 0.009 |
| 5 | 25.7% | 0.061 | 25.7% | 0.061 | 34.0% | 0.066 | 2.8% | 0.005 |
| 10 | 20.3% | 0.041 | 20.3% | 0.041 | 30.7% | 0.049 | 1.6% | 0.003 |
| Random | 3.1% | 0.006 | 2.9% | 0.005 | 5.7% | 0.005 | – | – |

## N Temporal Candidate Overlap Analysis

Why do we look at overlap? Temporal candidates are used as an issue-time-conditioned prior for bug localization, not as the final prediction. A basic sanity check is whether candidate sets are temporally smooth: issues that are close in time should share more candidates than issues that are far apart or randomly paired. Importantly, for bug localization in code repositories, ground-truth patch nodes (GT) are often sparse and diverse, so GT overlap between nearby issues can be low. Low GT overlap is therefore not necessarily a failure mode; it primarily indicates that consecutive changes may touch different concrete functions/files even within the same development window.

### N.1 Overlap Beyond Adjacent Issues (Larger Window)

We extend the overlap analysis from strictly adjacent issue pairs to a time-lag setting. For each repository, we sort issues by ts\_query and pair issue 𝑖with issue 𝑖+ ℓ(lag ℓin the sorted order). For each issue, we take Top-𝐾candidates (here 𝐾=200), deduplicate them into a set 𝐶, and compute:

$$
\operatorname{NZ}(\ell)=\Pr(|C_i\cap C_{i+\ell}|>0),\quad\operatorname{Jacc}(\ell)=\mathbb E\left[\frac{|C_i\cap C_{i+\ell}|}{|C_i\cup C_{i+\ell}|}\right]\tag{19}
$$

For reference, we compute the same statistics for GT sets (𝐺𝑖from patch\_related\_node\_ids). All numbers are MacroAvg over the 9 eval repositories (each repo has equal weight). Interpretation. (1) Candidate overlap decreases smoothly as ℓincreases, while remaining substantially above random baselines, supporting the existence of a temporal locality signal. (2) GT overlap is much lower and drops quickly with ℓ, which is expected in bug localization: consecutive PRs can be temporally close but touch different patch nodes.

### N.2 Is Candidate Overlap Simply Anchor/GT Overlap? (Control Statistics)

Candidate sets are conditioned on anchors, so a natural concern is that the overlap signal may be trivially explained by anchor overlap or GT overlap. To control for this, we compute overlap for (i) candidates, (ii) the anchors used by the dump, and (iii) GT patch nodes, all

<!-- Source PDF page 39 -->
[Original page 39](assets/page-39.png)

Table 10: Control statistics for adjacent issue pairs (Top-𝐾=200). NZ is the non-empty intersection rate; Jacc is mean/median Jaccard. “GT” uses patch\_related\_node\_ids. Numbers are MacroAvg over the 9 eval repositories.

| Source | Candidate NZ | Candidate Jacc | Anchor NZ | Anchor Jacc | GT NZ | GT Jacc | Case% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CRAFT (FULL86) | 35.9% | 0.118/0.006 | 28.2% | 0.040/0.000 | 5.5% | 0.013/0.000 | 0.93% |
| DyGFormer (FULL86) | 35.9% | 0.118/0.006 | 28.2% | 0.040/0.000 | 5.5% | 0.013/0.000 | 0.93% |
| GETv2 (FULL86) | 38.7% | 0.102/0.019 | 26.2% | 0.037/0.000 | 5.3% | 0.013/0.000 | 1.27% |

under the same adjacent-pair protocol. In addition, we report a small but diagnostic case rate:

$$
\operatorname{Case\%}=\Pr(|G_A\cap G_B|>0\land|C_A\cap C_B|>0\land|A_A\cap A_B|=0)\tag{20}
$$

where 𝐴denotes the anchors used for candidate generation. A non-zero Case% means that candidate overlap cannot be fully attributed to identical (or overlapping) anchor inputs. In short, GT overlap is low, anchor overlap is moderate, while candidate overlap is substantially higher. The non-zero Case% indicates that temporal candidate smoothness is not purely an artifact of overlapping anchors.

### N.3 Concrete Examples

Example 1: Co-change candidates (CRAFT), disjoint anchors but shared GT is retrieved. Repo: dvc. We consider two temporally adjacent issues with Δ𝑡≈3 (in ts\_query units). The anchor sets used by the candidate dump are disjoint (anchor overlap = 0), while the candidate sets still have a non-trivial overlap (|𝐶𝐴∩𝐶𝐵|=23, Jaccard = 0.264). Crucially, the two issues have a large GT intersection (|𝐺𝐴∩𝐺𝐵|=12), and all 12 shared GT nodes appear in both issues’ Top-𝐾candidate lists (with 𝐾=200).

- Issue A: issue\_id=569 (PR #1661), “remote local: add dir state update after processing the files”. Key files: dvc/remote/local.py, tests/test\_add.py. Key diff context includes def \_save\_dir(...).

- Issue B: issue\_id=570 (PR #1662), “stage: check if local path contains symlink ...”. Key files: dvc/stage.py, dvc/utils/fs.py, tests/test\_add.py. Key diff contexts include def \_stage\_fname(...) and def get\_mtime\_and\_size(...). Shared GT nodes and their ranks in the candidate list. The shared GT nodes 𝐺𝐴∩𝐺𝐵and their ranks in each issue’s candidate list are shown below. Unlike the previous example, these shared GT nodes are retrieved in both issues:

| Shared GT node (orig\_node\_id) | Rank in Issue A | Rank in Issue B |
| --- | --- | --- |
| 47451 | 13 | 8 |
| 47453 | 19 | 10 |
| 47455 | 24 | 12 |
| 47457 | 14 | 19 |
| 47459 | 5 | 14 |
| 47461 | 3 | 13 |
| 47463 | 4 | 15 |
| 47465 | 21 | 27 |
| 47467 | 17 | 23 |
| 47469 | 2 | 1 |
| 47471 | 8 | 4 |
| 47473 | 7 | 3 |

Shared top candidates and human-readable evidence. Table 11 lists several shared top candidates (by minimum rank across the two issues), together with an evidence PR where the node appears in GT and the corresponding patch context. This illustrates that co-change temporal candidates can capture a stable “active area” over time in DVC (local remote/state caching and project-level add), even when issue anchors are not identical. In this pair, the temporal continuity is also reflected by the large shared GT set and its strong coverage in both candidate lists.

Example 2: Co-change candidates (DyGFormer), disjoint anchors but shared GT is retrieved. Repo: xarray. We consider two temporally nearby issues with Δ𝑡≈26 (in ts\_query units; lag= 10 in the time-sorted sequence). The anchors used for candidate generation are disjoint (anchor overlap = 0), while the candidate sets still have a strong overlap (|𝐶𝐴∩𝐶𝐵|=32, Jaccard = 0.552). The two issues also have a relatively large shared patch set (|𝐺𝐴∩𝐺𝐵|=37), among which 18 shared GT nodes are retrieved in both issues’ Top-𝐾candidate lists (𝐾=200).

<!-- Source PDF page 40 -->
[Original page 40](assets/page-40.png)

Table 11: Example 1 (dvc): shared top candidates (CRAFT) with evidence. The evidence PR is obtained by back-looking up the candidate node in patch\_related\_node\_ids and then reading the corresponding PR patch.

````text
orig\_node\_id  Rank A  Rank B  Evidence Issue  PR #  Key file(s)              Patch context (subset)
          50171        0        0            567  1647  dvc/remote/local.py  def changed\_cache(self, md5):
          47469        2        1            555  1583  dvc/project.py        def add(self, fname, recursive=False):
          50178        6        2            567  1647  dvc/state.py          def changed\_cache(self, md5):
          47461        3       13            555  1583  tests/test\_add.py   def add(self, fname, recursive=False):
````

- Issue A: issue\_id=3256 (PR #8780), introduce .vindex property for Explicitly Indexed Arrays. Key files include xarray/core/indexing.py and xarray/core/variable.py, with contexts such as def transpose(self, order): and def \_oindex\_get(self, key):.

- Issue B: issue\_id=3281 (PR #8857), increase typing annotations coverage in xarray/core/indexing.py. Key files include xarray/core/indexing.py, xarray/namedarray/core.py, and xarray/tests/test\_indexing.py, with contexts such as def map\_index\_queries(...): and class ExplicitIndexer:. Shared GT nodes and ranks. The shared GT nodes that are retrieved in both issues (under DyGFormer candidates) are listed below, together with their ranks in each candidate list (0-based):

| Shared GT node (orig\_node\_id) | Rank in Issue A | Rank in Issue B |
| --- | --- | --- |
| 796935 | 4 | 3 |
| 796941 | 7 | 7 |
| 796946 | 9 | 9 |
| 796956 | 13 | 12 |
| 796964 | 15 | 15 |
| 796871 | 19 | 19 |
| 796875 | 20 | 22 |
| 796876 | 21 | 23 |
| 796877 | 22 | 24 |
| 796882 | 24 | 26 |
| 796883 | 25 | 27 |
| 796884 | 26 | 28 |
| 796892 | 29 | 48 |
| 796901 | 31 | 34 |
| 796902 | 32 | 35 |
| 796908 | 35 | 37 |
| 796910 | 36 | 39 |
| 796911 | 37 | 40 |

This pair is a concrete example where candidate overlap and shared GT hits persist even when the anchors used for candidate generation are disjoint, supporting the interpretation that temporal candidates encode a stable “active region” prior beyond trivial anchor overlap.

Example 3: Issue-conditioned candidates (GETv2), high overlap and perfect GT coverage. Repo: astropy. We consider two temporally adjacent issues with Δ𝑡≈7. GETv2 produces candidate sets with strong overlap (|𝐶𝐴∩𝐶𝐵|=75, Jaccard = 0.424), and both issues’ GT nodes are fully covered by Top-𝐾candidates (GT coverage = 1.0 for both issues under 𝐾=200).

- Issue A: issue\_id=4147 (PR #10814), “Simplify prepare\_earth\_position\_vel ...”. Key file: astropy/coordinates/builtin\_frames/ut

- Issue B: issue\_id=4169 (PR #10881), “fix division by zero warnings for values near sun”. Key file: astropy/coordinates/builtin\_fram with contexts including def aticq(...) and def atciqz(...). GT nodes and their ranks.

| Issue | GT node(s) (orig\_node\_id) | Rank(s) in Top-𝐾candidates |
| --- | --- | --- |
| issue\_id=4147 | 910572 | 1 |
| issue\_id=4169 | 910571, 910570 | 3, 26 |

Shared candidates with evidence (subset). Table 12 shows a subset of shared candidates together with representative evidence PRs and contexts from the coordinates stack. Overall, GETv2 retrieves a coherent neighborhood of temporally related code entities in the coordinates subsystem, which provides a useful prior for downstream bug localization.

<!-- Source PDF page 41 -->
[Original page 41](assets/page-41.png)

Table 12: Example 2 (astropy): shared candidates (GETv2) with evidence.

````text
orig\_node\_id  Rank A  Rank B  Evidence Issue  PR #   Key file(s)                               Patch context (subset)
       910572      1      1         4147  10814  astropy/coordinates/builtin\_frames/utils.py  prepare\_earth\_position\_vel; epv00
       923708      2      6         4004  10475  astropy/coordinates/attributes.py           def transform\_to(...); def gcrs\_to\_gcrs(...)
       910615     53      2         4003  10474  astropy/coordinates/...                   coordinates (remote_data cleanup; related tests)
````

Table 13: Dynamic temporal GNN baselines without temporal-candidates injection (eval9). We evaluate each model as a single temporal graph model on the commit co-change interaction graph. Hit@K is mean over issues of |GT ∩TopK|/|GT| (empty GT →0). CandCov. is the fraction of issues whose ground truth intersects the candidate list.

| Model | Setting | Hit@1 | Hit@5 | Hit@10 | Hit@20 | CandCov. |
| --- | --- | --- | --- | --- | --- | --- |
| DyGFormer | 1-hop | 5.69% | 21.65% | 27.99% | 31.06% | 62.8% |
| GraphMixer | 1-hop | 6.61% | 25.32% | 32.05% | 34.35% | 62.8% |
| TGAT | 1-hop | 6.73% | 25.39% | 32.13% | 34.49% | 62.8% |
| TGN | 1-hop | 5.97% | 22.59% | 28.85% | 31.92% | 62.8% |
| DyRep | 1-hop | 5.78% | 22.01% | 28.46% | 31.62% | 62.8% |
| CAWN | 1-hop | 5.72% | 21.74% | 27.94% | 31.06% | 62.8% |
| TCL | 1-hop | 6.67% | 25.10% | 31.79% | 34.18% | 62.8% |

To isolate the effect of our temporal-candidates module and GNN reranking, we also include a broad set of single-model temporal GNN baselines that operate directly on the commit co-change interaction stream. These baselines do not inject temporal candidates nor use our reranker, and thus serve as a reference point for the temporal backbone capacity under the same eval9 protocol.

Received 20 February 2007; revised 12 March 2009; accepted 5 June 2009

<!-- Source PDF page 42 -->
[Original page 42](assets/page-42.png)

![figure 08 — source page 42](assets/figure-08.png)

Figure 8: Five additional branchy commit-DAG visualizations from real repositories in our dataset (top to bottom: (a)–(e)).

<!-- Source PDF page 43 -->
[Original page 43](assets/page-43.png)

![figure 09 — source page 43](assets/figure-09.png)

Figure 9: Incremental construction diagnostics on four real repositories. Each panel contains two subplots: (left) per-commit changed .py files with incremental node updates (added/removed), and (right) a direct cost comparison between incremental updates and full rebuilds (sum of per-commit alive nodes). From left to right, top to bottom: Conda, Django, IPython, and Matplotlib.

<!-- Source PDF page 44 -->
[Original page 44](assets/page-44.png)

![figure 10 — source page 44](assets/figure-10.png)

(a) Longest-path coverage across repositories. Histogram of the fraction of commits that lie on the selected longest path, with an overlaid cumulative fraction curve. The inset shows repository size (total commits, log scale) versus longest-path coverage, illustrating how branch/merge intensity varies with repository scale.

(b) Example branchy commit DAG with highlighted linearization. Each node is a commit and each directed edge indicates parent→child ancestry. Blue nodes/edges denote the selected global longest path (the canonical timeline). Orange nodes/edges denote the test path, i.e., the longest-path prefix that ends at the bug-associated commit. The bug-associated commit is emphasized in red. Gray nodes are real off-longest-path commits included to visualize branching/merging around the selected region.

Figure 10: Temporal linearization of commit histories via longest-path extraction.

<!-- Source PDF page 45 -->
[Original page 45](assets/page-45.png)

![figure 11 — source page 45](assets/figure-11.png)

Figure 11: Node text-length quantiles across nine repositories (log-scale). We report p50/p90/p99 of canonicalized node text length (characters). All repositories exhibit a heavy-tailed distribution: most nodes are short, while a small fraction are extremely long, motivating truncation and batched embedding computation for stable and efficient feature construction.

![figure 13 — source page 45](assets/figure-13.png)

Figure 13: Feature validation for similarity and embedding semantics. (a) Per-issue example (astropy): similarity distributions for positive (edited) nodes, hard negatives (same-file but unedited), and random negatives, with AUC inset. (b) Aggregate similarity-only ranking (9 repos): AUC for separating positives from random negatives vs. hard negatives using similarity scores alone. (c) Linear probe on frozen embeddings (9 repos): test accuracy (mean±std over repos, dots are per-repo) on three representative semantic/structural tasks (node kind, test vs. non-test, and top-level module ).

<!-- Source PDF page 46 -->
[Original page 46](assets/page-46.png)

![figure 14 — source page 46](assets/figure-14.png)

Figure 14: Anchor-set hit/recall and output sizes across nine repositories. (a) Hit/recall of anchor sets. For each issue we compute hit = |𝑃∩𝐺|/|𝐺| and report the mean over issues with non-empty 𝐺. Solid bars use the full anchor set 𝑃= 𝑃ext ∪𝑃inf, while hatched bars use Extractor-only anchors 𝑃= 𝑃ext. Colors indicate the ground-truth set 𝐺: modified file nodes (blue) and patched class/function nodes (orange). (b) Output sizes. Boxplots show the distribution of extracted code entities (Rewriter/Extractor output) and the resulting number of lexical anchor nodes after fuzzy matching. Together, the panels quantify both effectiveness (coverage via recall) and practicality (compact interface size) of anchor node augmentation.
