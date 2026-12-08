# Awesome To-Search-or-Not-to-Search

Companion paper list for *To Search or Not to Search: A Survey and Unified Benchmark of Retrieval and Tool-Call Calibration, from Adaptive RAG to Agentic Search Agents*.

_179 papers; generated 2026-12-08 by `survey/tools/make_awesome_list.py` -- do not edit by hand, edit the corpus CSV instead._

**Taxonomy codes.** Axis A granularity: A1 whether, A2 when, A3 how much/stop, A4 which-or-none. Axis B signal: B1 classifier, B2 internal uncertainty, B3 verbalized self-knowledge, B4 hidden-state probe, B5 evidence sufficiency, B6 learned RL policy. Axis C learning: C1 training-free, C2 SFT, C3 preference optimization, C4 RL. Axis D objective: D1 accuracy, D2 +cost, D3 +abstention, D4 budget-conditioned.

## Contents

- [T1: Query-level adaptive retrieval](#t1-query-level-adaptive-retrieval) (30)
- [T2: Step-level / dynamic RAG](#t2-step-level--dynamic-rag) (24)
- [T3: RL-trained search agents](#t3-rl-trained-search-agents) (36)
- [T4: Tool-call necessity](#t4-tool-call-necessity) (29)
- [T5: Knowledge boundary & abstention](#t5-knowledge-boundary--abstention) (20)
- [T6: Benchmarks & analyses](#t6-benchmarks--analyses) (27)
- [T7: Surveys (background)](#t7-surveys-background) (13)

## T1: Query-level adaptive retrieval

| Paper | Venue | Year | Signal (B) | Learning (C) | Objective (D) | Also | Artifacts | Note |
|---|---|---|---|---|---|---|---|---|
| [AB-RAG: Adaptive Budgeted Retrieval-Augmented Generation for Reliable Question Answering](https://arxiv.org/abs/2606.29090) | arXiv | 2026 |  |  |  |  |  | AB-RAG: adaptive per-question retrieval budget with reliability signal |
| [Decide Then Retrieve: A Training-Free Framework with Uncertainty-Guided Triggering and Dual-Path Retrieval](https://arxiv.org/abs/2601.03908) | arXiv | 2026 |  |  |  |  |  | Decide Then Retrieve: uncertainty-guided triggering + dual-path retrieval, training-free |
| [L-RAG: Balancing Context and Retrieval with Entropy-Based Lazy Loading](https://arxiv.org/abs/2601.06551) | arXiv | 2026 |  |  |  |  |  | L-RAG: entropy-based lazy loading of retrieval vs retrieve-always |
| [Predicting the Benefit of Retrieval Augmentation in Open-Domain Question Answering](https://arxiv.org/abs/2604.07985) | arXiv | 2026 |  |  |  |  |  | Predicts per-question benefit of retrieval augmentation in open-domain QA |
| [When Should LLMs Search? Counterfactual Supervision for Search Routing](https://arxiv.org/abs/2607.05752) | arXiv | 2026 |  |  |  |  |  | Search routing via counterfactual supervision (answer/search/clarify/abstain) |
| [CCSK:Cognitive Convection of Self-Knowledge Based Retrieval Augmentation for Large Language Models](https://arxiv.org/abs/2504.10498) | arXiv | 2025 |  |  |  |  |  | CCSK: dynamic self-knowledge-based retrieval decision instead of fixed thresholds |
| [ConfRAG: Confidence-Guided Retrieval-Augmenting Generation](https://arxiv.org/abs/2506.07309) | arXiv | 2025 |  |  |  |  |  | ConfQA/ConfRAG: confidence-calibrated fine-tuning; trigger RAG only when unconfident (cuts retrieval cost) |
| [Fast or Better? Balancing Accuracy and Cost in Retrieval-Augmented Generation with Flexible User Control](https://arxiv.org/abs/2502.12145) | arXiv | 2025 |  |  |  |  |  | Flare-Aug: user-controllable accuracy-cost tradeoff for adaptive retrieval |
| [LLM-Independent Adaptive RAG: Let the Question Speak for Itself](https://arxiv.org/abs/2505.04253) | arXiv | 2025 |  |  |  |  |  | LLM-independent adaptive RAG using external question features (popularity, type) to gate retrieval |
| [PAIRS: Parametric-Verified Adaptive Information Retrieval and Selection for Efficient RAG](https://arxiv.org/abs/2508.04057) | arXiv | 2025 |  |  |  |  |  | PAIRS: parametric answer verified; retrieve only when parametric and draft disagree |
| [Rethinking LLM Parametric Knowledge as Post-retrieval Confidence for Dynamic Retrieval and Reranking](https://arxiv.org/abs/2509.06472) | arXiv | 2025 |  |  |  |  |  | Parametric knowledge as post-retrieval confidence for dynamic retrieval and reranking |
| [Retrieval as a Decision: Training-Free Adaptive Gating for Efficient RAG](https://arxiv.org/abs/2511.09803) | arXiv | 2025 |  |  |  |  |  | TARG: training-free gate from short no-context draft (entropy/margin) decides retrieval |
| [SUGAR: Leveraging Contextual Confidence for Smarter Retrieval](https://arxiv.org/abs/2501.04899) | arXiv | 2025 |  |  |  |  |  | SUGAR: semantic-uncertainty-guided decision to retrieve (single/multi/none) |
| [Self-Routing RAG: Binding Selective Retrieval with Knowledge Verbalization](https://arxiv.org/abs/2504.01018) | arXiv | 2025 |  |  |  |  |  | Self-Routing RAG: route between knowledge verbalization and external sources |
| [To Retrieve or Not to Retrieve? Uncertainty Detection for Dynamic Retrieval Augmented Generation](https://arxiv.org/abs/2501.09292) | arXiv | 2025 |  |  |  |  |  | Compares uncertainty detectors as retrieval triggers for dynamic RAG |
| [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://arxiv.org/abs/2403.14403) | NAACL 2024 | 2024 |  |  |  |  | [code](https://github.com/starsuzi/Adaptive-RAG) | Adaptive-RAG: query-complexity classifier routes no/single/multi-step retrieval |
| [CtrlA: Adaptive Retrieval-Augmented Generation via Inherent Control](https://arxiv.org/abs/2405.18727) | arXiv | 2024 |  |  |  |  |  | CtrlA: representation-based honesty/confidence probes control when to retrieve |
| [KBM: Delineating Knowledge Boundary for Adaptive Retrieval in Large Language Models](https://arxiv.org/abs/2411.06207) | arXiv | 2024 |  |  |  |  |  | KBM: knowledge boundary model delineates known/unknown to trigger retrieval |
| [Let your LLM generate a few tokens and you will reduce the need for retrieval](https://arxiv.org/abs/2412.11536) | arXiv | 2024 |  |  |  |  |  | Generate a few tokens first; uncertainty of short draft reduces need for retrieval |
| [MBA-RAG: a Bandit Approach for Adaptive Retrieval-Augmented Generation through Question Complexity](https://arxiv.org/abs/2412.01572) | arXiv | 2024 |  |  |  |  |  | MBA-RAG: multi-armed bandit selects retrieval strategy by question complexity with cost penalty |
| [Probing-RAG: Self-Probing to Guide Language Models in Selective Document Retrieval](https://arxiv.org/abs/2410.13339) | arXiv | 2024 |  |  |  |  |  | Probing-RAG: hidden-state prober decides whether to retrieve |
| [Rowen: Adaptive Retrieval-Augmented Generation for Hallucination Mitigation in LLMs](https://arxiv.org/abs/2402.10612) | arXiv | 2024 |  |  |  |  |  | Rowen: retrieve only when cross-lingual/cross-model inconsistency signals hallucination |
| [Self-DC: When to Reason and When to Act? Self Divide-and-Conquer for Compositional Unknown Questions](https://arxiv.org/abs/2402.13514) | arXiv | 2024 |  |  |  |  |  | Self-DC: confidence-based divide-and-conquer between reasoning and retrieval for compositional unknown questions |
| [Small Models, Big Insights: Leveraging Slim Proxy Models To Decide When and What to Retrieve for LLMs](https://arxiv.org/abs/2402.12052) | ACL 2024 | 2024 |  |  |  |  |  | SlimPLM: small proxy model decides when and what to retrieve for a large LLM |
| [Unified Active Retrieval for Retrieval Augmented Generation](https://arxiv.org/abs/2406.12534) | EMNLP 2024 Findings | 2024 |  |  |  |  |  | UAR: unified active retrieval with multiple classifiers for intent/knowledge/time-sensitivity |
| [When Do LLMs Need Retrieval Augmentation? Mitigating LLMs' Overconfidence Helps Retrieval Augmentation](https://arxiv.org/abs/2402.11457) | arXiv | 2024 |  |  |  |  |  | Links LLM overconfidence to poor retrieval-need judgement; calibration-improved triggers |
| [When to Retrieve: Teaching LLMs to Utilize Information Retrieval Effectively](https://arxiv.org/abs/2404.19705) | arXiv | 2024 |  |  |  |  |  | Adapt-LLM: trains LLM to emit special token requesting retrieval when it does not know |
| [Self-Knowledge Guided Retrieval Augmentation for Large Language Models](https://arxiv.org/abs/2310.05002) | EMNLP 2023 Findings | 2023 |  |  |  |  |  | SKR: elicit self-knowledge to decide retrieve vs answer from parametric memory |
| [Thrust: Adaptively Propels Large Language Models with External Knowledge](https://arxiv.org/abs/2307.10442) | arXiv | 2023 |  |  |  |  |  | Thrust: instance-level knowledgeability score decides when to add external knowledge |
| [When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories](https://arxiv.org/abs/2212.10511) | ACL 2023 | 2022 |  |  |  |  |  | PopQA; adaptive retrieval only for low-popularity entities; shows retrieval can hurt on popular facts |

## T2: Step-level / dynamic RAG

| Paper | Venue | Year | Signal (B) | Learning (C) | Objective (D) | Also | Artifacts | Note |
|---|---|---|---|---|---|---|---|---|
| [HALT: Verification-Aware Stopping for Retrieval-Augmented Search Agents](https://arxiv.org/abs/2608.02009) | arXiv | 2026 |  |  |  |  |  | HALT: verification-aware stopping for search agents |
| [Knowing When the Evidence Is Enough: Requirement-Directed Search with Horn-Closure Certificates](https://arxiv.org/abs/2610.34684) | arXiv | 2026 |  |  |  |  |  | Requirement-directed search; certificate decides answer/search/abstain |
| [Only Ask What You Don't Know: Grounded Delta Planning for Efficient Multi-step RAG](https://arxiv.org/abs/2606.22681) | arXiv | 2026 |  |  |  |  |  | GDP-RAG: only retrieve for knowledge gaps (delta planning) to cut steps |
| [Retrieval as Generation: A Unified Framework with Self-Triggered Information Planning](https://arxiv.org/abs/2604.11407) | arXiv | 2026 |  |  |  |  |  | Retrieval decisions expressed as tokens in decoding (self-triggered information planning) |
| [TASR: Training-Free Adaptive Stopping for Iterative Retrieval](https://arxiv.org/abs/2606.13814) | arXiv | 2026 |  |  |  |  |  | TASR: training-free adaptive stopping when answer/evidence converge |
| [When Should Multi-Round RAG Stop? Structured Stopping Judgments and Retrieval Reduction in Search-R1](https://arxiv.org/abs/2608.13237) | arXiv | 2026 |  |  |  |  |  | Structured stopping judgments reduce retrieval rounds in Search-R1 |
| [When to Retrieve During Reasoning: Adaptive Retrieval for Large Reasoning Models](https://arxiv.org/abs/2604.26649) | arXiv | 2026 |  |  |  |  |  | Adaptive retrieval timing inside long chains of large reasoning models |
| [Chain-of-Retrieval Augmented Generation](https://arxiv.org/abs/2501.14342) | arXiv | 2025 |  |  |  |  |  | CoRAG: chain-of-retrieval with test-time scaling of retrieval chain length |
| [DeepRAG: Thinking to Retrieve Step by Step for Large Language Models](https://arxiv.org/abs/2502.01142) | arXiv | 2025 |  |  |  |  |  | DeepRAG: MDP over atomic decisions to retrieve or use parametric knowledge per subquery |
| [Knowing You Don't Know: Learning When to Continue Search in Multi-round RAG through Self-Practicing](https://arxiv.org/abs/2505.02811) | arXiv | 2025 |  |  |  |  |  | Learning when to continue search in multi-round RAG via self-practicing |
| [Modeling Uncertainty Trends for Timely Retrieval in Dynamic RAG](https://arxiv.org/abs/2511.09980) | arXiv | 2025 |  |  |  |  |  | Models uncertainty trends to time retrieval in dynamic RAG |
| [QuCo-RAG: Quantifying Uncertainty from the Pre-training Corpus for Dynamic Retrieval-Augmented Generation](https://arxiv.org/abs/2512.19134) | arXiv | 2025 |  |  |  |  |  | QuCo-RAG: pre-training-corpus statistics (entity frequency/co-occurrence) as retrieval trigger |
| [Search-o1: Agentic Search-Enhanced Large Reasoning Models](https://arxiv.org/abs/2501.05366) | arXiv | 2025 |  |  |  |  | [code](https://github.com/sunnynexus/Search-o1) | Search-o1: LRM triggers agentic search when uncertain mid-reasoning |
| [Stop-RAG: Value-Based Retrieval Control for Iterative RAG](https://arxiv.org/abs/2510.14337) | arXiv | 2025 |  |  |  |  |  | Stop-RAG: value-based (Q-learning) stopping controller for iterative RAG |
| [WebThinker: Empowering Large Reasoning Models with Deep Research Capability](https://arxiv.org/abs/2504.21776) | arXiv | 2025 |  |  |  |  |  | WebThinker: LRM autonomously searches/navigates web during reasoning |
| [Auto-RAG: Autonomous Retrieval-Augmented Generation for Large Language Models](https://arxiv.org/abs/2411.19443) | arXiv | 2024 |  |  |  |  |  | Auto-RAG: autonomous multi-turn retrieval; number of iterations adapts to question difficulty |
| [DRAGIN: Dynamic Retrieval Augmented Generation based on the Information Needs of Large Language Models](https://arxiv.org/abs/2403.10081) | ACL 2024 | 2024 |  |  |  |  | [code](https://github.com/oneal2000/DRAGIN) | DRAGIN: real-time information-need detection (RIND) decides when/what to retrieve |
| [Metacognitive Retrieval-Augmented Large Language Models](https://arxiv.org/abs/2402.11626) | arXiv | 2024 |  |  |  |  |  | MetaRAG: metacognitive monitoring decides when to re-retrieve |
| [SeaKR: Self-aware Knowledge Retrieval for Adaptive Retrieval Augmented Generation](https://arxiv.org/abs/2406.19215) | ACL 2025 | 2024 |  |  |  |  |  | SeaKR: self-aware uncertainty from internal states triggers retrieval and reranks |
| [Active Retrieval Augmented Generation](https://arxiv.org/abs/2305.06983) | EMNLP 2023 | 2023 |  |  |  |  | [code](https://github.com/jzbjyb/FLARE) | FLARE: forward-looking active retrieval triggered by low-confidence tokens |
| [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511) | ICLR 2024 | 2023 |  |  |  |  | [code](https://github.com/AkariAsai/self-rag) [ckpt](https://huggingface.co/selfrag/selfrag_llama2_7b) | Self-RAG: reflection tokens decide on-demand retrieval per segment and critique |
| [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](https://arxiv.org/abs/2212.10509) | ACL 2023 | 2022 |  |  |  |  | [code](https://github.com/StonyBrookNLP/ircot) | IRCoT: interleaves retrieval with each CoT step for multi-hop QA |
| [Measuring and Narrowing the Compositionality Gap in Language Models](https://arxiv.org/abs/2210.03350) | EMNLP 2023 Findings | 2022 |  |  |  |  |  | Self-Ask: model asks follow-up sub-questions answered by search |
| [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) | ICLR 2023 | 2022 |  |  |  |  |  | ReAct: interleaved reasoning and search actions; foundational agent loop |

## T3: RL-trained search agents

| Paper | Venue | Year | Signal (B) | Learning (C) | Objective (D) | Also | Artifacts | Note |
|---|---|---|---|---|---|---|---|---|
| [AutoSearch: Adaptive Search Depth for Efficient Agentic RAG via Reinforcement Learning](https://arxiv.org/abs/2604.17337) | arXiv | 2026 |  |  |  |  |  | AutoSearch: RL learns adaptive search depth, cutting redundant steps |
| [CRISP: Critical Step Perception for Training Efficient Deep Search Agents](https://arxiv.org/abs/2608.01867) | arXiv | 2026 |  |  |  |  |  | CRISP: critical-step perception to prune redundant queries in deep search agents |
| [Efficient Agentic Reinforcement Learning with On-Policy Intrinsic Knowledge Boundary Enhancement](https://arxiv.org/abs/2605.26952) | arXiv | 2026 |  |  |  |  |  | Shows agentic RL inflates redundant tool calls; on-policy knowledge-boundary enhancement |
| [HyperEyes: Dual-Grained Efficiency-Aware Reinforcement Learning for Parallel Multimodal Search Agents](https://arxiv.org/abs/2605.07177) | arXiv | 2026 |  |  |  |  |  | HyperEyes: efficiency-aware RL for parallel multimodal search (fewer rounds) |
| [IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning](https://arxiv.org/abs/2604.15148) | arXiv | 2026 |  |  |  |  |  | IG-Search: step-level information-gain rewards distinguish useful vs redundant queries |
| [Inference-Time Budget Control for LLM Search Agents](https://arxiv.org/abs/2605.05701) | arXiv | 2026 |  |  |  |  |  | Inference-time control under dual budgets (tool calls and tokens) for search agents |
| [MetaRAG: Belief-Action Aligned Policy Optimization for Agentic RAG](https://arxiv.org/abs/2608.24214) | arXiv | 2026 |  |  |  |  |  | MetaRAG (2026): aligns belief about evidence sufficiency with continue/answer action |
| [One Policy, Any Budget: Internalizing Budget-Aware Search via Reinforcement Learning](https://arxiv.org/abs/2609.00813) | arXiv | 2026 |  |  |  |  |  | AnySearch: single policy conditioned on arbitrary search budget |
| [Rewards for Budget-Aware Multi-Turn Agents That Adapt to Arbitrary Test-Time Constraints](https://arxiv.org/abs/2610.28409) | arXiv | 2026 |  |  |  |  |  | Rewards for budget-aware multi-turn agents adapting to arbitrary test-time budgets |
| [SAAS: Self-Aware Reinforcement Learning for Over-Search Mitigation in Agentic Search](https://arxiv.org/abs/2605.29796) | arXiv | 2026 |  |  |  |  |  | SAAS: self-aware RL targeting over-search (unneeded search and failure to stop) |
| [Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization](https://arxiv.org/abs/2602.22675) | arXiv | 2026 |  |  |  |  |  | SMTL: search more, think less for efficient long-horizon agentic search |
| [Search When Needed, Proceed When Reliable: Metacognitive Reliability Supervision for Efficient Agentic Search](https://arxiv.org/abs/2610.41738) | arXiv | 2026 |  |  |  |  |  | Metacognitive reliability supervision: search when needed, proceed when reliable |
| [SlimSearcher: Training Efficiency-Aware Web Agents via Adaptive Reward Gating](https://arxiv.org/abs/2606.07074) | arXiv | 2026 |  |  |  |  |  | SlimSearcher: adaptive reward gating for efficiency-aware web agents |
| [To Search or Not to Search: Aligning the Decision Boundary of Deep Search Agents via Causal Intervention](https://arxiv.org/abs/2602.03304) | arXiv | 2026 |  |  |  |  |  | Causal intervention aligns search/answer decision boundary of deep search agents |
| [AI-SearchPlanner: Modular Agentic Search via Pareto-Optimal Multi-Objective Reinforcement Learning](https://arxiv.org/abs/2508.20368) | arXiv | 2025 |  |  |  |  |  | AI-SearchPlanner: Pareto multi-objective RL trading utility vs search cost |
| [AdaSearch: Balancing Parametric Knowledge and Search in Large Language Models via Reinforcement Learning](https://arxiv.org/abs/2512.16883) | arXiv | 2025 |  |  |  |  |  | AdaSearch: balance parametric knowledge vs search; explicit decision step |
| [Beyond Outcome Reward: Decoupling Search and Answering Improves LLM Agents](https://arxiv.org/abs/2510.04695) | arXiv | 2025 |  |  |  |  |  | DeSA: decouples search-skill and answer rewards for search agents |
| [Beyond Ten Turns: Unlocking Long-Horizon Agentic Search with Large-Scale Asynchronous RL](https://arxiv.org/abs/2508.07976) | NeurIPS 2025 | 2025 |  |  |  |  | [code](https://github.com/inclusionAI/ASearcher) [ckpt](https://huggingface.co/inclusionAI/ASearcher-Local-7B) | ASearcher: long-horizon async RL; counterpoint on under-search / too-few turns |
| [Budget-Aware Tool Use Enables Effective Agent Scaling](https://arxiv.org/abs/2511.17006) | arXiv | 2025 |  |  |  |  |  | BATS: budget-aware tool use for browsing agents; more budget alone does not help |
| [Curriculum Guided Reinforcement Learning for Efficient Multi Hop Retrieval Augmented Generation](https://arxiv.org/abs/2505.17391) | arXiv | 2025 |  |  |  |  |  | EVO-RAG: curriculum RL with step rewards penalizing redundant subqueries |
| [HiPRAG: Hierarchical Process Rewards for Efficient Agentic Retrieval Augmented Generation](https://arxiv.org/abs/2510.07794) | ICLR 2026 | 2025 |  |  |  |  | [code](https://github.com/qualidea1217/HiPRAG) [ckpt](https://huggingface.co/collections/qualidea1217/hiprag-...) | HiPRAG: hierarchical process reward penalizing over-/under-search steps |
| [LightSearcher: Efficient DeepSearch via Experiential Memory](https://arxiv.org/abs/2512.06653) | arXiv | 2025 |  |  |  |  |  | LightSearcher: experiential memory to reduce search calls in DeepSearch |
| [MMSearch-R1: Incentivizing LMMs to Search](https://arxiv.org/abs/2506.20670) | arXiv | 2025 |  |  |  |  |  | MMSearch-R1: on-demand multimodal search with search-penalty reward |
| [ParallelSearch: Train your LLMs to Decompose Query and Search Sub-queries in Parallel with Reinforcement Learning](https://arxiv.org/abs/2508.09303) | arXiv | 2025 |  |  |  |  |  | ParallelSearch: decompose into parallel sub-queries; fewer sequential LLM calls |
| [R1-Searcher++: Incentivizing the Dynamic Knowledge Acquisition of LLMs via Reinforcement Learning](https://arxiv.org/abs/2505.17005) | arXiv | 2025 |  |  |  |  | [code](https://github.com/RUCAIBox/R1-Searcher-plus) | R1-Searcher++: dynamic internal/external knowledge use with memory; fewer retrievals |
| [R1-Searcher: Incentivizing the Search Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2503.05592) | arXiv | 2025 |  |  |  |  | [code](https://github.com/RUCAIBox/R1-Searcher) [ckpt](https://huggingface.co/XXsongLALA/Qwen-2.5-7B-base-RAG-RL) | R1-Searcher: two-stage outcome RL for autonomous search invocation |
| [ReSearch: Learning to Reason with Search for LLMs via Reinforcement Learning](https://arxiv.org/abs/2503.19470) | arXiv | 2025 |  |  |  |  | [code](https://github.com/Agent-RL/ReSearch) [ckpt](https://huggingface.co/agentrl/ReSearch-Qwen-7B-Instruct) | ReSearch: search as part of reasoning chain trained with GRPO |
| [Reinforced Internal-External Knowledge Synergistic Reasoning for Efficient Adaptive Search Agent](https://arxiv.org/abs/2505.07596) | arXiv | 2025 |  |  |  |  |  | IKEA: knowledge-boundary-aware reward; search only when parametric knowledge insufficient |
| [SEM: Reinforcement Learning for Search-Efficient Large Language Models](https://arxiv.org/abs/2505.07903) | arXiv | 2025 |  |  |  |  |  | SEM: reward shaping teaches when to search vs use internal knowledge; reduces redundant search |
| [SSRL: Self-Search Reinforcement Learning](https://arxiv.org/abs/2508.10874) | arXiv | 2025 |  |  |  |  |  | SSRL: self-search RL using parametric knowledge as simulated search |
| [Search Wisely: Mitigating Sub-optimal Agentic Searches By Reducing Uncertainty](https://arxiv.org/abs/2505.17281) | EMNLP 2025 | 2025 |  |  |  |  |  | beta-GRPO: defines/quantifies over-search and under-search; confidence-threshold reward |
| [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516) | COLM 2025 | 2025 |  |  |  |  | [code](https://github.com/PeterJinGo/Search-R1) [ckpt](https://huggingface.co/collections/PeterJinGo/search-r1-v03) | Search-R1: outcome-reward RL to interleave reasoning and search; base for many efficiency variants |
| [StepSearch: Igniting LLMs Search Ability via Step-Wise Proximal Policy Optimization](https://arxiv.org/abs/2505.15107) | EMNLP 2025 | 2025 |  |  |  |  | [code](https://github.com/Zillwang/StepSearch) [ckpt](https://huggingface.co/Zill1/StepSearch-7B-Instruct) | StepSearch: step-wise PPO with information-gain and redundancy penalty per search step |
| [TeaRAG: A Token-Efficient Agentic Retrieval-Augmented Generation Framework](https://arxiv.org/abs/2511.05385) | arXiv | 2025 |  |  |  |  |  | TeaRAG: token-efficient agentic RAG; reduces retrieved content and reasoning steps |
| [ZeroSearch: Incentivize the Search Capability of LLMs without Searching](https://arxiv.org/abs/2505.04588) | arXiv | 2025 |  |  |  |  | [code](https://github.com/Alibaba-NLP/ZeroSearch) [ckpt](https://huggingface.co/Alibaba-NLP/ZeroSearch_google_V2_Qwen2.5_7B_Instruct) | ZeroSearch: simulated search engine with curriculum; reduces API cost of RL training |
| [s3: You Don't Need That Much Data to Train a Search Agent via RL](https://arxiv.org/abs/2505.14146) | arXiv | 2025 |  |  |  |  | [code](https://github.com/pat-jj/s3) | s3: decoupled searcher trained with gain-beyond-RAG reward; data-efficient |

## T4: Tool-call necessity

| Paper | Venue | Year | Signal (B) | Learning (C) | Objective (D) | Also | Artifacts | Note |
|---|---|---|---|---|---|---|---|---|
| [A Few Neurons Reveal When LLMs Misuse Tools: Sparse Detection and Selective Steering for Reliable Tool Use](https://arxiv.org/abs/2608.00218) | arXiv | 2026 |  |  |  |  |  | Sparse neurons detect over-calling/missing calls; selective steering |
| [Act Wisely: Cultivating Meta-Cognitive Tool Use in Agentic Multimodal Models](https://arxiv.org/abs/2604.08545) | arXiv | 2026 |  |  |  |  |  | Meta-cognitive tool use for multimodal agents (internal vs tool) |
| [AdaTIR: Adaptive Tool-Integrated Reasoning via Difficulty-Aware Policy Optimization](https://arxiv.org/abs/2601.14696) | arXiv | 2026 |  |  |  |  |  | AdaTIR: difficulty-aware policy optimization against cognitive offloading |
| [CARE-PO: Controllable Tool-Call Efficiency for LLM Agents](https://arxiv.org/abs/2611.12125) | arXiv | 2026 |  |  |  |  |  | CARE-PO: controllable tool-call efficiency via policy optimization (GAIA diagnosis) |
| [CoBRA: Learning Tool-Use Boundaries via Counterfactual Margins](https://arxiv.org/abs/2609.00967) | arXiv | 2026 |  |  |  |  |  | CoBRA: tool-use boundaries via counterfactual margins |
| [Controlling Tool Use with Heading-Specific Activation Steering](https://arxiv.org/abs/2607.05790) | arXiv | 2026 |  |  |  |  |  | Activation steering of tool-use decisions to curb unnecessary calls |
| [Do LLMs Know Tool Irrelevance? Demystifying Structural Alignment Bias in Tool Invocations](https://arxiv.org/abs/2604.11322) | arXiv | 2026 |  |  |  |  |  | Tool irrelevance: structural alignment bias drives calls to irrelevant tools |
| [Exploring Agentic Tool-Calling Decisions via Uncertainty-Aligned Reinforcement Learning](https://arxiv.org/abs/2606.06976) | arXiv | 2026 |  |  |  |  |  | Uncertainty-aligned RL for tool-calling decisions |
| [JET: Just-Enough Exploration Tuning for Efficient Tool-Calling Agents in Repository-Level Question Answering](https://arxiv.org/abs/2611.22539) | arXiv | 2026 |  |  |  |  |  | JET: just-enough exploration; stop tool calls once enough info gathered |
| [LLM Agents Already Know When to Call Tools -- Even Without Reasoning](https://arxiv.org/abs/2605.09252) | arXiv | 2026 |  |  |  |  |  | Hidden states predict tool necessity even without reasoning; benchmark of needed calls |
| [Learning When Not to Act: Mitigating Tool Abuse in Agentic Reinforcement Learning](https://arxiv.org/abs/2606.02132) | arXiv | 2026 |  |  |  |  |  | Tool abuse from agentic RL; learning when not to act |
| [Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use](https://arxiv.org/abs/2605.14038) | arXiv | 2026 |  |  |  |  |  | Model-adaptive tool necessity; knowing-doing gap in tool use |
| [PruneTIR: Inference-Time Tool Call Pruning for Effective yet Efficient Tool-Integrated Reasoning](https://arxiv.org/abs/2605.09931) | arXiv | 2026 |  |  |  |  |  | PruneTIR: inference-time pruning of tool calls in TIR |
| [The Tool-Overuse Illusion: Why Does LLM Prefer External Tools over Internal Knowledge?](https://arxiv.org/abs/2604.19749) | arXiv | 2026 |  |  |  |  |  | Tool-overuse illusion: why LLMs prefer tools over internal knowledge |
| [To Call or Not to Call: A Framework to Assess and Optimize LLM Tool Calling](https://arxiv.org/abs/2605.00737) | arXiv | 2026 |  |  |  |  |  | Framework to assess/optimize whether to call tools (utility vs cost) |
| [ToolGate: Token-Efficient Pre-Call Control for Tool-Augmented Vision-Language Agents](https://arxiv.org/abs/2606.03054) | arXiv | 2026 |  |  |  |  |  | ToolGate: pre-call control for VLM agents to skip unnecessary tool calls |
| [Tunable Tool-Call Rates in LLM Agents via Representation Steering](https://arxiv.org/abs/2608.25198) | arXiv | 2026 |  |  |  |  |  | Representation steering yields tunable tool-call rates |
| [When Tools Get in the Way: The Effect of Unnecessary Tool Availability on LLM Answering](https://arxiv.org/abs/2609.14157) | arXiv | 2026 |  |  |  |  |  | Mere availability of unnecessary tools changes/hurts answering |
| [Acting Less is Reasoning More! Teaching Model to Act Efficiently](https://arxiv.org/abs/2504.14870) | NeurIPS 2025 | 2025 |  |  |  |  |  | OTC: optimal tool calls via RL; reward on tool productivity; cuts calls up to ~70% |
| [Adaptive Tool Use in Large Language Models with Meta-Cognition Trigger](https://arxiv.org/abs/2502.12961) | arXiv | 2025 |  |  |  |  |  | MeCo: meta-cognition probe triggers tool use adaptively |
| [Alignment for Efficient Tool Calling of Large Language Models](https://arxiv.org/abs/2503.06708) | arXiv | 2025 |  |  |  |  |  | Alignment for efficient tool calling using knowledge boundaries |
| [AutoTIR: Autonomous Tools Integrated Reasoning via Reinforcement Learning](https://arxiv.org/abs/2507.21836) | arXiv | 2025 |  |  |  |  |  | AutoTIR: RL lets LRM decide autonomously whether/which tools to use |
| [Position: Agent Should Invoke External Tools ONLY When Epistemically Necessary](https://arxiv.org/abs/2506.00886) | arXiv | 2025 |  |  |  |  |  | Position: invoke tools only when epistemically necessary |
| [SMART: Self-Aware Agent for Tool Overuse Mitigation](https://arxiv.org/abs/2502.11435) | ACL 2025 Findings | 2025 |  |  |  |  |  | SMART: self-aware agent mitigating tool overuse (calibrated tool vs parametric) |
| [When2Call: When (not) to Call Tools](https://arxiv.org/abs/2504.18851) | NAACL 2025 | 2025 |  |  |  |  | [code](https://github.com/NVIDIA/When2Call) | When2Call: when (not) to call tools benchmark |
| [Reducing Tool Hallucination via Reliability Alignment](https://arxiv.org/abs/2412.04141) | arXiv | 2024 |  |  |  |  |  | Relign: tool hallucination incl. unnecessary calls; reliability alignment with abstain options |
| [WTU-EVAL: A Whether-or-Not Tool Usage Evaluation Benchmark for Large Language Models](https://arxiv.org/abs/2407.12823) | arXiv | 2024 |  |  |  |  |  | WTU-Eval: whether-or-not tool usage benchmark |
| [MetaTool Benchmark for Large Language Models: Deciding Whether to Use Tools and Which to Use](https://arxiv.org/abs/2310.03128) | ICLR 2024 | 2023 |  |  |  |  | [code](https://github.com/HowieHwong/MetaTool) | MetaTool benchmark: deciding whether to use tools and which |
| [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761) | NeurIPS 2023 | 2023 |  |  |  |  |  | Toolformer: self-supervised learning of when/where to call APIs |

## T5: Knowledge boundary & abstention

Knowledge boundaries and abstention in retrieval-augmented LLMs.

| Paper | Venue | Year | Signal (B) | Learning (C) | Objective (D) | Also | Artifacts | Note |
|---|---|---|---|---|---|---|---|---|
| [Abstain-R1: Calibrated Abstention and Post-Refusal Clarification via Verifiable RL](https://arxiv.org/abs/2604.17073) | arXiv | 2026 |  |  |  |  |  | Abstain-R1: calibrated abstention via verifiable RL |
| [Agentic Abstention: Do Agents Know When to Stop Instead of Act?](https://arxiv.org/abs/2606.28733) | arXiv | 2026 |  |  |  |  |  | Agentic abstention: do agents stop instead of act on unachievable goals |
| [BAPO: Boundary-Aware Policy Optimization for Reliable Agentic Search](https://arxiv.org/abs/2601.11037) | arXiv | 2026 |  |  |  |  |  | BAPO: boundary-aware RL so search agents say IDK beyond reach |
| [CalibraRL: Confidence-Calibrated Reinforcement Learning for Mitigating Hallucinations in RAG](https://arxiv.org/abs/2610.35142) | arXiv | 2026 |  |  |  |  |  | CalibraRL: confidence-calibrated RL with abstention for RAG |
| [ERA: Evidence-based Reliability Alignment for Honest Retrieval-Augmented Generation](https://arxiv.org/abs/2604.20854) | arXiv | 2026 |  |  |  |  |  | ERA: evidence-based reliability alignment for honest RAG |
| [GRACE: Reinforcement Learning for Grounded Response and Abstention under Contextual Evidence](https://arxiv.org/abs/2601.04525) | arXiv | 2026 |  |  |  |  |  | GRACE: RL for grounded response and abstention under contextual evidence |
| [KARL: Mitigating Hallucinations in LLMs via Knowledge-Boundary-Aware Reinforcement Learning](https://arxiv.org/abs/2604.22779) | arXiv | 2026 |  |  |  |  |  | KARL: knowledge-boundary-aware RL for abstention |
| [To Answer or to Abstain: Mitigating Search-Agent Hallucinations via Abstention-Aware Reinforcement Learning](https://arxiv.org/abs/2607.10738) | arXiv | 2026 |  |  |  |  |  | Abstention-aware RL to curb search-agent hallucination |
| [Trust or Abstain? A Self-Aware RAG Approach](https://arxiv.org/abs/2605.18792) | arXiv | 2026 |  |  |  |  |  | Trust or abstain: self-aware RAG under context/parametric conflict |
| [Deliberative Searcher: Improving LLM Reliability via Reinforcement Learning with constraints](https://arxiv.org/abs/2507.16727) | arXiv | 2025 |  |  |  |  |  | Deliberative Searcher: certainty calibration + search with reliability constraints |
| [Divide-Then-Align: Honest Alignment based on the Knowledge Boundary of RAG](https://arxiv.org/abs/2505.20871) | arXiv | 2025 |  |  |  |  |  | Divide-Then-Align: honesty alignment on RAG knowledge-boundary quadrants |
| [Do Retrieval Augmented Language Models Know When They Don't Know?](https://arxiv.org/abs/2509.01476) | arXiv | 2025 |  |  |  |  |  | Do RALMs know when they do not know; refusal calibration analysis |
| [Honesty over Accuracy: Trustworthy Language Models through Reinforced Hesitation](https://arxiv.org/abs/2511.11500) | arXiv | 2025 |  |  |  |  |  | Reinforced hesitation: honesty over accuracy with abstention reward |
| [MASH: Modeling Abstention via Selective Help-Seeking](https://arxiv.org/abs/2510.01152) | arXiv | 2025 |  |  |  |  |  | MASH: abstention via selective help-seeking (search) with penalized RL |
| [Retrieval Augmented Question Answering: When Should LLMs Admit Ignorance?](https://arxiv.org/abs/2512.23836) | arXiv | 2025 |  |  |  |  |  | When should LLMs admit ignorance in retrieval-augmented QA |
| [Measuring and Enhancing Trustworthiness of LLMs in RAG through Grounded Attributions and Learning to Refuse](https://arxiv.org/abs/2409.11242) | ICLR 2025 | 2024 |  |  |  |  |  | Trust-Align: grounded attributions and learning to refuse in RAG |
| [Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://arxiv.org/abs/2411.06037) | ICLR 2025 | 2024 |  |  |  |  |  | Sufficient context: abstain/answer by whether retrieved context suffices |
| [Trustworthy Alignment of Retrieval-Augmented Large Language Models via Reinforcement Learning](https://arxiv.org/abs/2410.16843) | arXiv | 2024 |  |  |  |  |  | Trustworthy alignment of RALMs via RL (rely on context vs parametric) |
| [Investigating the Factual Knowledge Boundary of Large Language Models with Retrieval Augmentation](https://arxiv.org/abs/2307.11019) | arXiv | 2023 |  |  |  |  |  | Factual knowledge boundary of LLMs with retrieval augmentation; RA improves boundary perception |
| [R-Tuning: Instructing Large Language Models to Say `I Don't Know'](https://arxiv.org/abs/2311.09677) | NAACL 2024 | 2023 |  |  |  |  |  | R-Tuning: refusal-aware instruction tuning to say I do not know |

## T6: Benchmarks & analyses

Benchmarks, datasets and empirical analyses of retrieval/tool necessity.

| Paper | Venue | Year | Signal (B) | Learning (C) | Objective (D) | Also | Artifacts | Note |
|---|---|---|---|---|---|---|---|---|
| [Adaptive Retrieval helps Reasoning in LLMs -- but mostly if it's not used](https://arxiv.org/abs/2602.07213) | arXiv | 2026 |  |  |  |  |  | Adaptive retrieval helps reasoning mostly when it is not used |
| [BAGEN: Are LLM Agents Budget-Aware?](https://arxiv.org/abs/2606.00198) | arXiv | 2026 |  |  |  |  |  | BAGEN: are LLM agents budget-aware |
| [Confidence-Based Adaptive Retrieval Fails Where It Matters Most: A Paradox in Biomedical Question Answering](https://arxiv.org/abs/2611.33210) | arXiv | 2026 |  |  |  |  |  | Confidence-based adaptive retrieval fails on hard biomedical cases (paradox) |
| [Confident Fools or Careful Searchers? A Behavioural Study of When LLMs Search Beyond Their Static Internal Memory](https://arxiv.org/abs/2610.41124) | arXiv | 2026 |  |  |  |  |  | Behavioural audit of when LLMs search beyond static knowledge |
| [DeclineCraft: A RAG Abstention Benchmark for Jointly Measuring Combined Retrieval and Parametric Knowledge](https://arxiv.org/abs/2610.28340) | arXiv | 2026 |  |  |  |  |  | DeclineCraft: RAG abstention benchmark over retrieval+parametric knowledge |
| [Diagnosing Search Behavior and Failure Modes in Long-Horizon Search Agents](https://arxiv.org/abs/2608.01913) | arXiv | 2026 |  |  |  |  |  | Trajectory diagnosis: does more search effort help long-horizon agents |
| [Eta Given Delta: Defining LLM Tool Efficiency With Marginal Tool Utility](https://arxiv.org/abs/2607.14108) | arXiv | 2026 |  |  |  |  |  | Tool efficiency metric via marginal tool utility |
| [From Knowing to Acting: Benchmarking Self-Awareness Capability of LLM Agents](https://arxiv.org/abs/2606.20661) | arXiv | 2026 |  |  |  |  |  | Benchmark of agent self-awareness: need external tools or not |
| [HopRefusalBench: Diagnosing Refusal Failures in Search-Augmented Agents for Multi-Hop Reasoning](https://arxiv.org/abs/2608.01358) | arXiv | 2026 |  |  |  |  |  | HopRefusalBench: refusal failures of search agents on unanswerable multi-hop |
| [Is Agentic RAG worth it? An experimental comparison of RAG approaches](https://arxiv.org/abs/2601.07711) | arXiv | 2026 |  |  |  |  |  | Is agentic RAG worth it? cost-accuracy comparison of RAG approaches |
| [Judged Useless, Queried Anyway: Tool-Using Agents Rarely Turn Their Own Evidence Judgments into Stopping Decisions](https://arxiv.org/abs/2610.06191) | arXiv | 2026 |  |  |  |  |  | Agents rarely turn their own uselessness judgements into stopping |
| [Know Before You Fetch: When Does Confidence-Based Retrieval-Budget Allocation Pay Off?](https://arxiv.org/abs/2606.29959) | arXiv | 2026 |  |  |  |  |  | When confidence-based retrieval-budget allocation pays off vs simple policies |
| [Over-Searching in Search-Augmented Large Language Models](https://arxiv.org/abs/2601.05503) | arXiv | 2026 |  |  |  |  |  | Systematic study of over-searching; defines metrics e.g. tokens per correctness |
| [Quantifying the Accuracy and Cost Impact of Design Decisions in Budget-Constrained Agentic LLM Search](https://arxiv.org/abs/2603.08877) | arXiv | 2026 |  |  |  |  |  | Accuracy/cost impact of search depth etc. in budget-constrained agentic search |
| [Rethinking the Necessity of Adaptive Retrieval-Augmented Generation through the Lens of Adaptive Listwise Ranking](https://arxiv.org/abs/2604.15621) | arXiv | 2026 |  |  |  |  |  | Re-evaluates necessity of adaptive RAG as models get noise-robust |
| [Search Engines Never Say No: How Frozen Agents React When the Retrieval Tool Refuses](https://arxiv.org/abs/2610.05348) | arXiv | 2026 |  |  |  |  |  | What frozen search agents do when retrieval returns no answer (index holes) |
| [When Is Additional Retrieval Worthwhile? A Cost-Aware Study of Evidence Gain and Answer Reliability in RAG](https://arxiv.org/abs/2610.37358) | arXiv | 2026 |  |  |  |  |  | Cost-aware study of when additional retrieval is worthwhile |
| [When Is Enough Not Enough? Illusory Completion in Search Agents](https://arxiv.org/abs/2602.07549) | arXiv | 2026 |  |  |  |  |  | Illusory completion: search agents stop before constraints are verified (under-search) |
| [When Should Active RAG Retrieve? A Budget-Aware Evaluation of Utility, Calibration, and Cost](https://arxiv.org/abs/2607.24010) | arXiv | 2026 |  |  |  |  |  | Budget-aware evaluation of active RAG: utility, calibration, cost at matched usage |
| [Adaptive Retrieval Without Self-Knowledge? Bringing Uncertainty Back Home](https://arxiv.org/abs/2501.12835) | arXiv | 2025 |  |  |  |  |  | Large comparison of uncertainty estimators vs adaptive retrieval methods incl. efficiency |
| [An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents](https://arxiv.org/abs/2505.15117) | arXiv | 2025 |  |  |  |  |  | Empirical study of RL for reasoning-search interleaved agents (reward, LLM, search engine) |
| [CostBench: Evaluating Multi-Turn Cost-Optimal Planning and Adaptation in Dynamic Environments for LLM Tool-Use Agents](https://arxiv.org/abs/2511.02734) | arXiv | 2025 |  |  |  |  |  | CostBench: cost-optimal planning for tool agents |
| [Efficient Agents: Building Effective Agents While Reducing Cost](https://arxiv.org/abs/2508.02694) | arXiv | 2025 |  |  |  |  |  | Efficient Agents: cost-of-pass analysis for agent frameworks |
| [Look It Up: Analysing Internal Web Search Capabilities of Modern LLMs](https://arxiv.org/abs/2511.18931) | arXiv | 2025 |  |  |  |  |  | Look It Up: analyses built-in web search decisions of modern LLMs |
| [Retrieval Helps or Hurts? A Deeper Dive into the Efficacy of Retrieval Augmentation to Language Models](https://arxiv.org/abs/2402.13492) | arXiv | 2024 |  |  |  |  |  | Retrieval helps or hurts; analysis by entity popularity/relation |
| [RetrievalQA: Assessing Adaptive Retrieval-Augmented Generation for Short-form Open-Domain Question Answering](https://arxiv.org/abs/2402.16457) | ACL 2024 Findings | 2024 |  |  |  |  |  | RetrievalQA: benchmark of questions that do/do not need retrieval for adaptive RAG |
| [Unanswerability Evaluation for Retrieval Augmented Generation](https://arxiv.org/abs/2412.12300) | arXiv | 2024 |  |  |  |  |  | UAEval4RAG: unanswerability evaluation for RAG |

## T7: Surveys (background)

Related surveys (background).

| Paper | Venue | Year | Signal (B) | Learning (C) | Objective (D) | Also | Artifacts | Note |
|---|---|---|---|---|---|---|---|---|
| [Retrieval-Augmented Generation in the Agentic Era: Tradition, Present, and Prospect](https://arxiv.org/abs/2611.30181) | arXiv | 2026 |  |  |  |  |  | RAG in the agentic era survey |
| [SoK: Agentic Retrieval-Augmented Generation (RAG): Taxonomy, Architectures, Evaluation, and Research Directions](https://arxiv.org/abs/2603.07379) | arXiv | 2026 |  |  |  |  |  | SoK agentic RAG taxonomy and evaluation |
| [The Evolution of Tool Use in LLM Agents: From Single-Tool Call to Multi-Tool Orchestration](https://arxiv.org/abs/2603.22862) | arXiv | 2026 |  |  |  |  |  | Survey: evolution of tool use from single call to multi-tool orchestration |
| [Toward Efficient Agents: Memory, Tool learning, and Planning](https://arxiv.org/abs/2601.14192) | arXiv | 2026 |  |  |  |  |  | Toward efficient agents: memory, tool learning, planning survey |
| [A Comprehensive Survey on Reinforcement Learning-based Agentic Search: Foundations, Roles, Optimizations, Evaluations, and Applications](https://arxiv.org/abs/2510.16724) | arXiv | 2025 |  |  |  |  |  | Survey on RL-based agentic search |
| [A Survey of LLM-based Deep Search Agents: Paradigm, Optimization, Evaluation, and Challenges](https://arxiv.org/abs/2508.05668) | arXiv | 2025 |  |  |  |  |  | Survey of LLM-based deep search agents |
| [Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG](https://arxiv.org/abs/2501.09136) | arXiv | 2025 |  |  |  |  |  | Survey on agentic RAG |
| [Reinforcement Learning Foundations for Deep Research Systems: A Survey](https://arxiv.org/abs/2509.06733) | arXiv | 2025 |  |  |  |  |  | RL foundations for deep research systems survey |
| [Towards Agentic RAG with Deep Reasoning: A Survey of RAG-Reasoning Systems in LLMs](https://arxiv.org/abs/2507.09477) | arXiv | 2025 |  |  |  |  |  | Survey of RAG-reasoning systems toward agentic RAG with deep reasoning |
| [Know Your Limits: A Survey of Abstention in Large Language Models](https://arxiv.org/abs/2407.18418) | TACL 2025 | 2024 |  |  |  |  |  | Survey of abstention in LLMs |
| [Knowledge Boundary of Large Language Models: A Survey](https://arxiv.org/abs/2412.12472) | arXiv | 2024 |  |  |  |  |  | Knowledge boundary of LLMs survey |
| [Tool Learning with Large Language Models: A Survey](https://arxiv.org/abs/2405.17935) | arXiv | 2024 |  |  |  |  |  | Tool learning with LLMs survey |
| [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997) | arXiv | 2023 |  |  |  |  |  | RAG for LLMs survey (incl. adaptive retrieval section) |

## Contributing

Open an issue or PR adding a row to `survey/corpus/corpus_extracted.csv` (fields: `survey/corpus/extraction_schema.yaml`). Inclusion criteria: `survey/protocol/PROTOCOL.md`.
