Slide 1: Cover

Good evening professor and everyyone. Today, our group will present our project on drug–target interaction prediction using a knowledge graph enhanced neural factorization machine framework.

The main goal of this work is to improve DTI prediction by combining two complementary sources of information: first, the structural and biochemical descriptors of drugs and proteins; and second, the relational context captured from a biomedical knowledge graph.



Slide 2: Work Distribution

Before going into the technical content, I would like to briefly introduce how the work was distributed among our team members.

Our project was coordinated across several parts, including problem formulation, literature review, data preparation, methodology design, experimental analysis, and final presentation.

Trinh Luong Viet was responsible for the DTI problem formulation, the introduction, benchmark motivation, and report coordination.

Nguyen Ngoc Minh Hieu focused on the related work, especially descriptor-based DTI methods, knowledge graph embedding models, and citation organization.

Luong Ngoc Vu Long handled dataset preprocessing, data analysis, feature preparation, and visualization.

Cao Van Dong worked on the methodology, including DistMult, CompGCN message passing, NFM architecture, and framework figures.

Pham Thanh Phong was responsible for the experimental setup, baseline comparison, result analysis, ablation discussion, and presentation slides.





Slide 3: Introduction

Now we move to the first chapter: introduction.

In this section, we explain the drug–target interaction prediction problem, why it is important, and what challenges make this task difficult.

Slide 4: Introduction: Mathematical Formulation and Challenges

Drug–target interaction prediction aims to estimate whether a given drug can interact with a given target protein.

Mathematically, we are given a drug set D and a target set T. The known interactions are represented by an interaction matrix Y, where each element y_ij is either 1 or 0. A value of 1 means that drug d_i is known to interact with target t_j.

The objective is to learn a function f that maps a drug–target pair to a probability score between 0 and 1. In other words, for each candidate pair, the model estimates the probability that an interaction exists.

There are three main challenges.

First, the interaction matrix is extremely sparse. In our dataset, the observed positive density is only about 0.65 percent. This means that only a very small fraction of all possible drug–target pairs are known positive interactions.

Second, the supervision is incomplete. An unobserved pair does not necessarily mean a confirmed negative interaction. It may simply be unknown or not yet experimentally verified.

Third, the data is heterogeneous. Drug–target interaction prediction needs to combine different types of information: drug features, protein features, and relational context from biological networks. Therefore, a strong model should be able to fuse both intrinsic descriptors and knowledge graph embeddings.





Slide 5: Background and Related Work

Next, we move to the background and related work.

Here, we discuss existing DTI prediction methods and explain why our proposed method combines descriptor-based learning with knowledge graph representation learning.

Slide 6: Existing DTI Prediction Approaches

Existing DTI prediction methods can be roughly divided into several categories.

The first category is descriptor-based methods. These methods use intrinsic features of drugs and proteins. For example, drugs can be represented using molecular fingerprints, while proteins can be represented using sequence-based descriptors. The model then learns a function from these two feature vectors to the interaction label.

The advantage is that these methods capture local chemical and biological properties. However, they ignore global network topology. They do not know whether a drug or protein is connected to diseases, pathways, side effects, or other biological entities.


The second category is network-based or knowledge graph-based methods. These methods represent entities through their positions in a biomedical knowledge graph. Each entity is embedded into a vector space, and the prediction model uses these embeddings for downstream prediction.

The advantage is that they capture multi-scale relational context. However, knowledge graphs can also be sparse and incomplete.

Therefore, our proposal is KGE-NFM. The main idea is to combine relational graph context with structural descriptors. Knowledge graph embeddings provide global relational information, while molecular and protein descriptors provide intrinsic biological information. The Neural Factorization Machine is then used to model nonlinear and high-order interactions between these feature groups.







Slide 7: Biomedical Knowledge Graph Representation

In this slide, we introduce the knowledge graph representation.

A biomedical knowledge graph can be represented as G equals E, R, and T, where E is the entity set, R is the relation set, and T is the set of triples.

Each triple has the form h, r, t. Here, h is the head entity, r is the relation, and t is the tail entity. For example, a drug may be connected to a disease, a protein may participate in a pathway, or a drug may target a protein.

The goal of knowledge graph embedding is to map these discrete entities and relations into a continuous vector space. A scoring function f(h, r, t) is used to measure how plausible a triple is.

During training, the model is given positive triples from the graph. Negative triples are generated by corrupting either the head or tail entity. For example, from a true triple h, r, t, we can create a corrupted triple h-prime, r, t or h, r, t-prime.

The model is trained using a margin-based ranking loss. The idea is simple: true triples should receive higher scores than corrupted triples by at least a margin gamma.

After training, each entity has a dense vector representation z_e. These embeddings summarize the entity’s graph context and can be used as input features for downstream DTI prediction.





Slide 8: Graph Convolutional Networks: Multi-Relational Graphs

Now we discuss why normal graph convolutional networks are not enough for biomedical knowledge graphs.

In a standard GCN, edges are usually treated as the same type. However, biomedical knowledge graphs are multi-relational. Each edge has a specific semantic type and direction. For example, “drug treats disease” is very different from “protein participates in pathway.”

A multi-relational GCN updates a node representation by aggregating information from its neighbors. For each relation type r, the model can use a relation-specific transformation matrix W_r.

However, this creates an important limitation. If we have many relation types, then we need many relation-specific matrices. The number of parameters grows with the number of relations, which can lead to overfitting, especially when some relations have limited training examples.

Several architectures try to address this issue.

Directed-GCN introduces inverse edges and direction-aware parameter sharing.

R-GCN uses basis decomposition or block-diagonal decomposition to reduce the number of relation parameters.

CompGCN goes further by jointly composing entity and relation embeddings during message passing. This makes it more scalable and better suited for multi-relational knowledge graphs.








Slide 9: Data Analysis

Now we move to the data analysis section.

This part introduces the benchmark dataset, the feature types, and the imbalance problem in the drug–target interaction network.

Slide 10: Data Analysis and Benchmark

We use the Yamanishi08 DTI benchmark under a warm-start protocol. In the warm-start setting, the drugs and proteins are already observed during training, but the test set contains new drug–target combinations.

For input features, drugs are represented using 1024-dimensional Morgan fingerprints. These fingerprints encode molecular substructures. Proteins are represented using 147-dimensional CTD descriptors, which describe protein sequence properties.

The dataset contains 5127 known positive interactions, 791 drugs, and 989 target proteins. Therefore, the total number of possible drug–target pairs is 782,299.

However, only 5127 pairs are observed positives. This gives a positive density of only 0.6554 percent. This confirms that the DTI matrix is extremely sparse.

On average, each drug has about 6.48 known targets, and each target has about 5.18 known drugs. We also use an auxiliary knowledge graph with 95,579 triples, 25,487 entities, and 48 relation types.

This auxiliary graph provides additional relational context beyond the direct drug–target matrix.

Slide 11: Degree Distribution and Imbalance

This slide shows the degree distribution of drugs and target proteins.

The key observation is that the network is highly skewed. The median degree is only 2 for both drugs and targets, while the maximum degree reaches 132 for drugs and 61 for targets.

This means that most entities have very few known interactions, while a small number of entities have many interactions.

The imbalance is also clear from the concentration statistics. The top 10 percent of drugs hold more than 57 percent of all observed interactions.

This creates a major learning challenge. Low-degree entities dominate the network, but they provide very limited direct interaction history. Therefore, a model that only uses the interaction matrix may struggle. This motivates the use of auxiliary graph information and descriptor-based features.







Slide 12: Methodology

Now we move to the methodology section.

In this part, we explain our proposed KGE-NFM framework, including the knowledge graph embedding stage, the feature construction process, and the Neural Factorization Machine classifier.

Slide 13: Framework Overview

This slide gives the overall architecture of our proposed framework.

The framework has two main stages.

In stage 1, we train a knowledge graph encoder on the multi-relational biomedical graph. The encoder can be either DistMult or CompGCN. The output is a knowledge graph embedding matrix, where each entity has a dense vector representation.

Next, we perform feature fusion. For each candidate drug–target pair, we concatenate the learned knowledge graph embeddings with static physicochemical features. This gives a unified input vector containing both relational context and intrinsic structural information.

In stage 2, this fused representation is passed into a Neural Factorization Machine. NFM is useful because it explicitly models pairwise feature interactions through bi-interaction pooling, and then captures higher-order nonlinear patterns through deep neural layers.

Finally, the model outputs a probability score between 0 and 1, representing the predicted likelihood of interaction.









Slide 14: DistMult Encoder

The first knowledge graph encoder we use is DistMult.

DistMult assigns a k-dimensional embedding vector to each entity and each relation. These embeddings are learned directly through an embedding table lookup.

Given a triple h, r, t, DistMult computes its plausibility score using a diagonal bilinear scoring function.

The score is h transpose times diag(r) times t. Equivalently, it is the summation of h_i times r_i times t_i over all embedding dimensions.

The intuition is that each relation vector controls which dimensions of the head and tail embeddings should interact.

For training, DistMult uses the same knowledge graph ranking idea. Positive triples should receive higher scores than negative corrupted triples. In our implementation, the model is optimized using negative sampling and margin-based ranking loss.

Slide 15: DistMult: Extraction and Limitations

After DistMult is trained, we extract the embeddings of the drug and protein entities from the learned entity embedding table.

For a drug d, we get z_d from the entity embedding matrix. For a protein p, we get z_p in the same way. These embeddings are then fed into the NFM layer together with the static descriptors.

However, DistMult has two important limitations.



First, it has a symmetry constraint. Because the scoring function is based on a diagonal bilinear product, the score of h, r, t is equal to the score of t, r, h. This means DistMult has difficulty modeling asymmetric and directional relations.

Second, DistMult scores triples independently. It does not explicitly aggregate multi-hop neighborhood information.

These limitations motivate the use of CompGCN, which can handle relation direction and aggregate relational neighborhood evidence through message passing.

Slide 16: CompGCN Encoder: Augmentation and Composition

CompGCN is designed for multi-relational graph representation learning.

First, the graph is augmented with inverse relations and self-loops. For every original relation u, r, v, we add an inverse relation v, r-inverse, u. We also add a self-loop relation for every entity.

This allows the model to distinguish incoming messages, outgoing messages, and self-information.

The key idea of CompGCN is entity–relation composition. Before a neighbor sends a message to the target node, the neighbor entity embedding is composed with the embedding of the connecting relation.

In our setting, we use element-wise multiplication as the composition operator. This can be interpreted as relation-dependent feature gating. In other words, the relation decides which dimensions of the neighbor representation should be emphasized or suppressed before aggregation.

Slide 17: CompGCN Encoder: Relation-Aware Message Passing

This slide shows the message-passing update rule of CompGCN.

For each node v, CompGCN aggregates messages from its neighbors. Each message is created by composing the neighbor entity representation h_u with the relation representation h_r.

Then, instead of using a separate transformation matrix for every relation type, CompGCN uses direction-specific matrices. The function lambda r selects whether the edge is original, inverse, or self-loop.

This is more parameter-efficient than assigning a completely separate matrix to every relation. It also preserves directional information.

Relation embeddings are also updated alongside entity embeddings using a relation transformation matrix. This keeps entities and relations aligned in the same vector space.

The figure illustrates this idea: messages are passed through relation-aware composition, aggregated at the target node, and then transformed into updated node representations.

Slide 18: Drug–Target Feature Construction

After obtaining graph embeddings, we construct the final feature representation for each drug–target pair.

For each pair, we use four feature fields.

The first two are relational context features: the drug knowledge graph embedding z_d and the protein knowledge graph embedding z_p.

The next two are intrinsic structural features: the drug descriptor s_d and the protein descriptor s_p.

The full feature set is therefore z_d, z_p, s_d, and s_p.

These features are concatenated into one unified vector x_dp. This vector contains both global network information and local biochemical information.

For the descriptor dimensions, drug features use 1024-dimensional Morgan fingerprints, and protein features use CTD descriptors.

This hybrid representation is important because graph embeddings and descriptors provide complementary signals.

Slide 19: Neural Factorization Machine: Interaction and Projection

Now we explain how the Neural Factorization Machine processes the fused features.

First, each feature field is projected into a shared latent space. This is done using a field-specific projection matrix P_m and bias b_m.

This step is necessary because different feature fields may have different dimensions. For example, drug fingerprints and protein descriptors do not naturally lie in the same space as knowledge graph embeddings.

After projection, NFM applies bi-interaction pooling. This operation captures pairwise interactions between feature fields.

Instead of simply concatenating features and feeding them to an MLP, bi-interaction pooling explicitly models cross-field interactions, such as the interaction between a drug’s graph context and a protein’s sequence descriptor.

This is useful for DTI prediction because an interaction may depend on combinations of heterogeneous features, not just individual features independently.






Slide 20: Neural Factorization Machine: Deep Prediction Layers

The output of bi-interaction pooling is then passed through deep hidden layers.

Each hidden layer applies a linear transformation followed by a ReLU activation. This allows the model to learn high-order nonlinear patterns beyond simple pairwise interactions.

The final prediction score combines two parts.

The first part is the linear field contribution, which captures the direct effect of each feature field.

The second part is the MLP output, which captures nonlinear interactions from the bi-interaction vector.

The output logit is then passed through a sigmoid function to produce the final probability of interaction.

The model is trained using binary cross-entropy loss. This loss compares the predicted probability with the true interaction label and updates the model to reduce classification error.

Slide 21: Experimental Setup and Results

Now we move to the experimental setup and results.

In this section, we discuss the evaluation protocol, compared baselines, performance metrics, main results, hyperparameter tuning, and ablation study.















Slide 22: Experimental Configuration

We evaluate the models on the Yamanishi08 benchmark under two data settings.

The first is the 1:1 balanced setting, where the number of negative samples is equal to the number of positive samples.

The second is the 1:10 imbalanced setting, where there are ten negative samples for each positive sample. This setting is closer to the real-world DTI scenario, because true interactions are much rarer than non-interactions or unknown pairs.

We use 10-fold cross-validation under the warm-start scenario. This means that all entities are seen during training, but the model must predict new drug–target combinations.

For preprocessing, protein CTD descriptors are reduced to 100 PCA components to reduce dimensionality. To prevent data leakage, PCA and scaling are fitted only on training folds and then applied to test folds.

For the CompGCN stage, we use 200-dimensional embeddings, 3 message-passing layers, and 5 negative samples per positive triple.

For the NFM classifier, we use 2 hidden layers with 128 units each, ReLU activation, and early stopping.








Slide 23: Compared Baselines and Metrics

This slide summarizes the compared methods and evaluation metrics.

We compare two groups of models.

The first group is descriptor-only baselines. These models use only molecular fingerprints and protein sequence descriptors. Logistic Regression is used as a linear baseline, while Random Forest and XGBoost are used as stronger nonlinear baselines.

The second group is KG-enhanced models. DistMult-NFM uses a bilinear knowledge graph encoder followed by the NFM classifier. CompGCN-NFM is our main proposed model, which uses relation-aware message passing before feature fusion and prediction.

For evaluation, we use ROC-AUC and PR-AUC.

ROC-AUC measures the general ranking ability of the model. It can be interpreted as the probability that a randomly selected positive drug–target pair receives a higher score than a randomly selected negative pair.

PR-AUC summarizes the precision–recall curve. This metric is especially important in the 1:10 imbalanced setting because it focuses on the positive class. A high PR-AUC means that the model’s top predicted interactions are reliable and contain fewer false positives.

Therefore, ROC-AUC tells us the overall separation ability, while PR-AUC gives a stricter evaluation of positive prediction quality under imbalance.













Slide 24: Main Results: DTI Prediction Performance

This slide presents the main performance comparison.

The evaluation uses 10-fold cross-validation under the warm-start setting. The goal is to compare descriptor-only baselines with KG-enhanced NFM variants under both balanced and imbalanced settings.

From the result table, we can observe that KG-enhanced models generally outperform descriptor-only baselines. This shows that relational information from the biomedical knowledge graph provides useful additional signals for DTI prediction.

Among the KG-enhanced models, CompGCN-NFM achieves the strongest performance, especially in the imbalanced 1:10 setting.

This result suggests that relation-aware message passing is more effective than simply using static knowledge graph embeddings. CompGCN can aggregate information from neighboring entities while considering relation type and direction, which helps the downstream NFM classifier make better predictions.












Slide 25: CompGCN Hyperparameter Tuning

This slide shows the hyperparameter tuning results for CompGCN.

The tuning was performed on the Yamanishi 1:10 imbalanced setting because this is the more challenging and realistic scenario.

We explored different embedding dimensions, different numbers of negative samples, and different numbers of GCN message-passing layers.

The purpose of this tuning is to find a good balance between representation capacity and overfitting risk.

If the embedding dimension is too small, the model may not capture enough relational information. If it is too large, the model may overfit.

Similarly, more message-passing layers can capture broader neighborhood information, but too many layers may introduce noise or oversmoothing.

Based on the tuning results, we select the configuration that gives the best validation performance for the final comparison.













Slide 26: Ablation Study: Component Contribution

This slide presents the ablation study.

The objective is to understand how much each component contributes to the final performance.

We compare different variants, such as using only knowledge graph scoring, using only descriptor-based prediction, and using multimodal fusion.

The key finding is that standalone graph completion is not sufficient by itself. Although knowledge graph embeddings provide useful relational context, they do not fully capture chemical and sequence-level details.

Descriptor-based features are also useful, but they miss global relational information.

The best performance comes from combining both sources of information. This confirms the main motivation of our framework: relational graph context and intrinsic biological descriptors are complementary.

The Neural Factorization Machine is important because it can model interactions between these heterogeneous feature fields instead of treating them independently.














Slide 27: Conclusion and Future Work

Now we move to the final section: conclusion and future work.

Here, we summarize the main contributions and discuss possible improvements.

Slide 28: Conclusion and Future Work

In conclusion, we developed a KGE-NFM framework for drug–target interaction prediction.

The framework successfully integrates knowledge graph context with biochemical descriptors. The knowledge graph encoder learns relational representations for drugs and proteins, while the NFM classifier models nonlinear interactions between graph embeddings and structural features.

In terms of performance, CompGCN-NFM achieves the best result in the 1:10 imbalanced setting, with strong ROC-AUC and PR-AUC values. This shows that the proposed method is effective under realistic class imbalance.

The key finding is that relational and structural information are complementary. Knowledge graph embeddings summarize global evidence such as pathways, diseases, functions, and other biomedical relations. Meanwhile, molecular fingerprints and protein descriptors provide local biological and chemical information.

For future work, we plan to evaluate the model under a cold-start setting, where drugs or proteins are completely unseen during training. This is more difficult but more realistic for discovering interactions involving new compounds or targets.

We also plan to enrich the representations by integrating molecular graph neural networks and protein language models.

Finally, we can expand the encoder comparison by testing other knowledge graph embedding models such as ComplEx, RotatE, and TransE under the same experimental protocol.

Slide 29: Thank You

That concludes our presentation.

Thank you for listening. We are happy to answer any questions.