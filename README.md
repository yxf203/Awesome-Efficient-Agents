<h1 align="center">Awesome Efficient Agents: A Survey of Memory, Tool Use, and Planning</h1>
<div align="center">
  <a href="https://arxiv.org/abs/2601.14192"><img src="https://img.shields.io/badge/arXiv-2601.14192-b31b1b.svg?logo=arxiv" alt="arXiv"></a>
  <a href="https://efficient-agents.github.io/"><img src="https://img.shields.io/badge/Project%20Page-efficient--agents.github.io-1E88E5.svg?logo=googlehome&logoColor=1E88E5" alt="Project Page"></a>
    <a href="https://huggingface.co/papers/2601.14192"><img src="https://img.shields.io/badge/Hugging%20Face-Paper-ffcc4d.svg?logo=huggingface" alt="Hugging Face Paper"></a>
</div>
🤝 **Contributions welcome!** This repository is actively maintained and continuously updated. Feel free to open an issue or submit a pull request to add papers, fix links, or improve categorization.

## ⚡Introduction

Recent years have seen growing interest in extending large language models into agentic systems. While agent capabilities have advanced rapidly, efficiency has received comparatively less attention despite being crucial for real-world deployment. This repository studies efficiency-guided agent design from three core components: memory, tool use, and planning.

We provide a curated paper list to help readers quickly locate representative work, along with lightweight notes on how each topic connects to efficiency.

- **Efficient Memory.** We organize memory-related papers into three processes: construction, management, and access.
- **Efficient Tool Use.** We group papers into tool selection, tool calling, and tool-integrated reasoning.
- **Efficient Planning.** We collect work on planning that improves overall agent efficiency by reducing unnecessary actions and shortening trajectories.

![introduction-picture](assets/introduction-picture.png)

## 🧾Paper List

<details open>
  <summary>📂 Table of Contents<em>(click to expand/collapse)</em></summary>
  <ul>
    <li><a href="#memory">🧠Memory</a>
      <ul>
        <li><a href="#latent-and-parametric-memory">Latent and Parametric Memory</a>
          <ul>
            <li><a href="#latent-memory">Latent Memory</a></li>
            <li><a href="#parametric-memory">Parametric Memory</a></li>
          </ul>
        </li>
        <li><a href="#textual-memory">Textual Memory</a>
          <ul>
            <li><a href="#prompt-resident-memory">Prompt-resident Memory</a></li>
            <li><a href="#item-based-memory">Item-based Memory</a></li>
            <li><a href="#graph-based-memory">Graph-based Memory</a></li>
            <li><a href="#hierarchical-memory">Hierarchical Memory</a></li>
          </ul>
        </li>
        <li><a href="#skills">Procedural Reuse via Skills</a>
        <li><a href="#multi-agent-memory">Multi-Agent Memory</a>
          <ul>
            <li><a href="#shared-memory">Shared Memory</a></li>
            <li><a href="#local-memory">Local Memory</a></li>
            <li><a href="#mixed-memory">Mixed Memory</a></li>
          </ul>
        </li>
      </ul>
    </li>
    <li><a href="#tool-use">🛠️Tool Use</a>
      <ul>
        <li><a href="#tool-selection">Tool Selection</a>
          <ul>
            <li><a href="#external-retriever">External Retriever</a></li>
            <li><a href="#multi-label-classification-mlc">Multi-Label Classification (MLC)</a></li>
            <li><a href="#vocabulary-based-retrieval">Vocabulary-based Retrieval</a></li>
          </ul>
        </li>
        <li><a href="#tool-calling">Tool Calling</a>
          <ul>
            <li><a href="#in-place-parameter-filling">In-Place Parameter Filling</a></li>
            <li><a href="#parallel-tool-calling">Parallel Tool Calling</a></li>
            <li><a href="#cost-aware-tool-calling">Cost-Aware Tool Calling</a></li>
            <li><a href="#efficient-test-time-scaling">Efficient Test-Time Scaling</a></li>
            <li><a href="#efficient-tool-calling-with-post-training">Efficient Tool Calling with Post-training</a></li>
          </ul>
        </li>
        <li><a href="#tool-integrated-reasoning-tir">Tool-Integrated Reasoning (TIR)</a>
          <ul>
            <li><a href="#selective-invocation">Selective Invocation</a></li>
            <li><a href="#cost-aware-policy-optimization">Cost-Aware Policy Optimization</a></li>
          </ul>
        </li>
      </ul>
    </li>
    <li><a href="#planning">🧩Planning</a>
      <ul>
        <li><a href="#single-agent-planning-efficiency">Single-Agent Planning Efficiency</a>
          <ul>
            <li><a href="#adaptive-budgeting-and-control">Adaptive Budgeting and Control</a></li>
            <li><a href="#structured-search-strategies">Structured Search</a></li>
            <li><a href="#task-decomposition-and-routing">Task Decomposition</a></li>
            <li><a href="#policy-optimization">Policy Optimization</a></li>
            <li><a href="#architectural-synergy-with-memory-and-tools">Memory and Skill Acquisition</a></li>
          </ul>
        </li>
        <li><a href="#multi-agent-collaborative-efficiency">Multi-Agent Collaborative Efficiency</a>
          <ul>
            <li><a href="#topological-efficiency">Topological Efficiency and Sparsification</a></li>
            <li><a href="#protocol-and-context-optimization">Protocol and Context Optimization</a></li>
            <li><a href="#model-allocation-and-routing">Model Allocation and Routing</a></li>
            <li><a href="#distilling-coordination-into-planning">Distilling Coordination into Planning</a></li>
          </ul>
        </li>
      </ul>
    </li>
    <li><a href="#related-survey">📑Related Surveys</a>
      <ul>
        <li><a href="#memory-survey">Memory Survey</a></li>
        <li><a href="#tool-use-survey">Tool Use Survey</a></li>
        <li><a href="#planning-survey">Planning and Reasoning Survey</a></li>
      </ul>
    </li>
  </ul>
</details>


<a name="memory"></a>

### 🧠Memory

![paper-memory-picture](assets/paper-memory-picture.png)

In the paper, we organize memory into construction, management, and access. Since many papers overlap across these stages, this README is primarily organized around memory construction to avoid redundancy.

<a name="latent-and-parametric-memory"></a>

#### Latent and Parametric Memory

<a name="latent-memory"></a>

#####  Latent Memory

* (2026-09) [ActKV: Efficient LLM Agents through Action-Guided KV Cache Management](https://arxiv.org/abs/2609.31395)
* (2026-01) [FlashMem: Distilling Intrinsic Latent Memory via Computation Reuse](https://arxiv.org/abs/2601.05505) 
* (2025-09) [MemGen: Weaving Generative Latent Memory for Self-Evolving Agents](https://arxiv.org/abs/2509.24704) [![Star](https://img.shields.io/github/stars/KANABOON1/MemGen.svg?style=social&label=Star)](https://github.com/KANABOON1/MemGen)
* (2024-09) [MemoRAG: Boosting Long Context Processing with Global Memory-Enhanced Retrieval Augmentation](https://arxiv.org/abs/2409.05591) [![TheWebConf 2025](https://img.shields.io/badge/TheWebConf%202025-blue)](https://dl.acm.org/doi/abs/10.1145/3696410.3714805) [![Star](https://img.shields.io/github/stars/qhjqhj00/MemoRAG.svg?style=social&label=Star)](https://github.com/qhjqhj00/MemoRAG)
* (2024-07) [$\text{Memory}^3$: Language Modeling with Explicit Memory](https://arxiv.org/abs/2407.01178)
* (2024-01) [Long Context Compression with Activation Beacon](https://arxiv.org/abs/2401.03462) [![ICLR 2025](https://img.shields.io/badge/ICLR%202025-blue)](https://openreview.net/forum?id=1eQT9OzfNQ) [![Star](https://img.shields.io/github/stars/FlagOpen/FlagEmbedding.svg?style=social&label=Star)](https://github.com/FlagOpen/FlagEmbedding)

<a name="parametric-memory"></a>

#####  Parametric Memory

* (2026-09) [RPMem: Learning Long-Term Recurrent Parametric Memory Across Sessions for LLM Agents](https://arxiv.org/abs/2609.23466)
* (2025-02) [M+: Extending MemoryLLM with Scalable Long-Term Memory](https://arxiv.org/abs/2502.00592) [![ICML 2025](https://img.shields.io/badge/ICML%202025-blue)](https://openreview.net/forum?id=OcqbkROe8J) [![Star](https://img.shields.io/github/stars/wangyu-ustc/MemoryLLM.svg?style=social&label=Star)](https://github.com/wangyu-ustc/MemoryLLM)
* (2025-01) [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)
* (2024-02) [MEMORYLLM: Towards Self-Updatable Large Language Models](https://arxiv.org/abs/2402.04624) [![ICML 2024](https://img.shields.io/badge/ICML%202024-blue)](https://proceedings.mlr.press/v235/wang24s.html) [![Star](https://img.shields.io/github/stars/wangyu-ustc/MemoryLLM.svg?style=social&label=Star)](https://github.com/wangyu-ustc/MemoryLLM)

<a name="textual-memory"></a>

#### Textual Memory

<a name="prompt-resident-memory"></a>

#####  Prompt-resident Memory

* (2026-09) [LAM: Efficient Lossy Agent Memory Framework With A Retrieval-Score Error Bound](https://arxiv.org/abs/2609.32256)
* (2026-09) [FOCUS: Training-Free Decision-Preserving Context Compression for LLM Agents](https://arxiv.org/abs/2609.37590)
* (2026-09) [CliffCompaction: Cost-Efficient Compaction for Long-Horizon Coding Agents](https://arxiv.org/abs/2609.26779)
* (2026-09) [When Can Agents Forget Their Reasoning? ICLR for Long-Horizon Agent Context Compression](https://arxiv.org/abs/2609.29875)
* (2026-09) [Stable Geometry with Divergent Task Evidence for Efficient Long-Horizon Agent Compression](https://arxiv.org/abs/2609.27332)
* (2026-09) [MEMO: Multimodal Evidence Memory Organization for Long-Horizon LLM Agents](https://arxiv.org/abs/2609.07471) ![Multimodal](https://img.shields.io/badge/Multimodal-9B8CFF?style=flat)
* (2026-07) [ACM: Agentic Context Management for Long Horizon Tasks](https://arxiv.org/abs/2607.23809) [![Star](https://img.shields.io/github/stars/lixiaochuan2020/agentic-context-management.svg?style=social&label=Star)](https://github.com/lixiaochuan2020/agentic-context-management)
* (2026-06) [Self-Compacting Language Model Agents](https://arxiv.org/abs/2606.23525) [![Star](https://img.shields.io/github/stars/tianjianl/selfcompact.svg?style=social&label=Star)](https://github.com/tianjianl/selfcompact)
* (2026-06) [TokenPilot: Cache-Efficient Context Management for LLM Agents](https://arxiv.org/abs/2606.17016) ![EMNLP 2026](https://img.shields.io/badge/EMNLP%202026-blue) [![Star](https://img.shields.io/github/stars/zjunlp/LightRSI.svg?style=social&label=Star)](https://github.com/zjunlp/LightRSI)
* (2025-10) [AgentFold: Long-Horizon Web Agents with Proactive Context Management](https://arxiv.org/abs/2510.24699) [![Star](https://img.shields.io/github/stars/Alibaba-NLP/DeepResearch.svg?style=social&label=Star)](https://github.com/Alibaba-NLP/DeepResearch)
* (2025-07) [MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent](https://arxiv.org/abs/2507.02259) [![Website](https://img.shields.io/badge/Website-Project-green)](https://memagent-sialab.github.io/) [![Star](https://img.shields.io/github/stars/BytedTsinghua-SIA/MemAgent.svg?style=social&label=Star)](https://github.com/BytedTsinghua-SIA/MemAgent)
* (2025-06) [MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents](https://arxiv.org/abs/2506.15841) ![NeurIPS WS 2025](https://img.shields.io/badge/NeurIPS%20WS%202025-blue) ![COLM WS 2025](https://img.shields.io/badge/COLM%20WS%202025-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://mit-mi.github.io/mem1-site/) [![Star](https://img.shields.io/github/stars/MIT-MI/MEM1.svg?style=social&label=Star)](https://github.com/MIT-MI/MEM1)
* (2025-04) [Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory](https://arxiv.org/abs/2504.07952) [![Star](https://img.shields.io/github/stars/suzgunmirac/dynamic-cheatsheet.svg?style=social&label=Star)](https://github.com/suzgunmirac/dynamic-cheatsheet)
* (2024-02) [Compress to Impress: Unleashing the Potential of Compressive Memory in Real-World Long-Term Conversations](https://arxiv.org/abs/2402.11975)  ![COLING 2025](https://img.shields.io/badge/COLING%202025-blue) [![Star](https://img.shields.io/github/stars/nuochenpku/COMEDY.svg?style=social&label=Star)](https://github.com/nuochenpku/COMEDY)

<a name="item-based-memory"></a>

#####  Item-based Memory

* (2026-10) [MemPilot: Orchestrating On-Demand Multimodal Memory Curation for LLM Agents](https://arxiv.org/abs/2610.06830) ![Multimodal](https://img.shields.io/badge/Multimodal-9B8CFF?style=flat) [![Star](https://img.shields.io/github/stars/ViktorAxelsen/MemPilot.svg?style=social&label=Star)](https://github.com/ViktorAxelsen/MemPilot)
* (2026-09) [JustMem: Just-Enough Memory Access for Long-Term Conversations](https://arxiv.org/abs/2609.19877)
* (2026-08) [LycheeMemory V2: Efficient Long-Term Memory for LLM Agents via Semantic Segment-Level Consolidation](https://arxiv.org/abs/2608.12990)
* (2026-08) [LeanMem: Simple and Efficient Long-Term Memory for LLM Agents](https://arxiv.org/abs/2608.03463)
* (2026-06) [MemRefine: LLM-Guided Compression for Long-Term Agent Memory](https://arxiv.org/abs/2606.13177)
* (2026-03) [Evoking User Memory: Personalizing LLM via Recollection-Familiarity Adaptive Retrieval](https://arxiv.org/abs/2603.09250) ![ICLR](https://img.shields.io/badge/ICLR%202026-blue) [![Star](https://img.shields.io/github/stars/Zhang-Yingyi/ICLR2026_RF-Mem.svg?style=social&label=Star)](https://github.com/Zhang-Yingyi/ICLR2026_RF-Mem)
* (2026-01) [SimpleMem: Efficient Lifelong Memory for LLM Agents](https://arxiv.org/abs/2601.02553) [![Star](https://img.shields.io/github/stars/aiming-lab/SimpleMem.svg?style=social&label=Star)](https://github.com/aiming-lab/SimpleMem)
* (2026-01) [MemRL: Self-Evolving Agents via Runtime Reinforcement Learning on Episodic Memory](https://arxiv.org/abs/2601.03192)  [![Star](https://img.shields.io/github/stars/MemTensor/MemRL.svg?style=social&label=Star)](https://github.com/MemTensor/MemRL) 
* (2025-10) [Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models](https://arxiv.org/abs/2510.04618) [![Star](https://img.shields.io/github/stars/ace-agent/ace.svg?style=social&label=Star)](https://github.com/ace-agent/ace) 
* (2025-09) [ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory](https://arxiv.org/abs/2509.25140) 
* (2025-08) [Memory-R1: Enhancing Large Language Model Agents to Manage and Utilize Memories via Reinforcement Learning](https://arxiv.org/abs/2508.19828) 
* (2025-08) [Memento: Fine-tuning LLM Agents without Fine-tuning LLMs](https://arxiv.org/abs/2508.16153) [![Star](https://img.shields.io/github/stars/Agent-on-the-Fly/Memento.svg?style=social&label=Star)](https://github.com/Agent-on-the-Fly/Memento)
* (2025-07) [Agent KB: Leveraging Cross-Domain Experience for Agentic Problem Solving](https://arxiv.org/abs/2507.06229) ![ICML 2025 Workshop](https://img.shields.io/badge/ICML%202025%20Workshop-blue) [![Star](https://img.shields.io/github/stars/OPPO-PersonalAI/Agent-KB.svg?style=social&label=Star)](https://github.com/OPPO-PersonalAI/Agent-KB)
* (2025-06) [Cost-Efficient Serving of LLM Agents via Test-Time Plan Caching(Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents)](https://arxiv.org/abs/2506.14852) ![NeurIPS](https://img.shields.io/badge/NeurIPS%202025-blue) 
* (2025-05) [From Single to Multi-Granularity: Toward Long-Term Memory Association and Selection of Conversational Agents](https://arxiv.org/abs/2505.19549) ![ICLR](https://img.shields.io/badge/ICLR%202026-blue) [![Star](https://img.shields.io/github/stars/quqxui/MemGAS.svg?style=social&label=Star)](https://github.com/quqxui/MemGAS)
* (2025-04) [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413) [![Star](https://img.shields.io/github/stars/mem0ai/mem0.svg?style=social&label=Star)](https://github.com/mem0ai/mem0)
* (2025-03) [MemInsight: Autonomous Memory Augmentation for LLM Agents](https://arxiv.org/abs/2503.21760) ![EMNLP](https://img.shields.io/badge/EMNLP%202025-blue) [![Star](https://img.shields.io/github/stars/amazon-science/MemInsight.svg?style=social&label=Star)](https://github.com/amazon-science/MemInsight)
* (2025-03) [In Prospect and Retrospect: Reflective Memory Management for Long-term Personalized Dialogue Agents](https://arxiv.org/abs/2503.08026) ![ACL](https://img.shields.io/badge/ACL%202025-blue)
* (2025-02) [A-MEM: Agentic Memory for LLM Agents](https://arxiv.org/abs/2502.12110) ![NeurIPS](https://img.shields.io/badge/NeurIPS%202025-blue) [![Star](https://img.shields.io/github/stars/agiresearch/A-mem.svg?style=social&label=Star)](https://github.com/agiresearch/A-mem)
* (2025-02) [On Memory Construction and Retrieval for Personalized Conversational Agents](https://arxiv.org/abs/2502.05589) ![ICLR](https://img.shields.io/badge/ICLR%202025-blue)  [![Website](https://img.shields.io/badge/Website-Project-green)](https://llmlingua.com/secom.html) [![Star](https://img.shields.io/github/stars/microsoft/SeCom.svg?style=social&label=Star)](https://github.com/microsoft/SeCom)
* (2024-06) [Hello Again! LLM-powered Personalized Agent for Long-term Dialogue](https://arxiv.org/abs/2406.05925)  ![NAACL 2025](https://img.shields.io/badge/NAACL%202025-blue) [![Star](https://img.shields.io/github/stars/leolee99/LD-Agent.svg?style=social&label=Star)](https://github.com/leolee99/LD-Agent)
* (2024-04) ["My agent understands me better": Integrating Dynamic Human-like Memory Recall and Consolidation in LLM-Based Agents](https://arxiv.org/abs/2404.00573) ![CHI EA 2024](https://img.shields.io/badge/CHI%20EA%202024-blue)
* (2023-10) [RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation](https://arxiv.org/abs/2310.04408) ![ICLR 2024](https://img.shields.io/badge/ICLR%202024-blue)  [![Star](https://img.shields.io/github/stars/carriex/recomp.svg?style=social&label=Star)](https://github.com/carriex/recomp)
* (2023-08) [ExpeL: LLM Agents Are Experiential Learners](https://arxiv.org/abs/2308.10144) ![AAAI](https://img.shields.io/badge/AAAI%202024-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://andrewzh112.github.io/expel/) [![Star](https://img.shields.io/github/stars/LeapLabTHU/ExpeL.svg?style=social&label=Star)](https://github.com/LeapLabTHU/ExpeL)
* (2023-08) [MemoChat: Tuning LLMs to Use Memos for Consistent Long-Range Open-Domain Conversation](https://arxiv.org/abs/2308.08239) [![Star](https://img.shields.io/github/stars/LuJunru/MemoChat.svg?style=social&label=Star)](https://github.com/LuJunru/MemoChat)
* (2023-05) [MemoryBank: Enhancing Large Language Models with Long-Term Memory](https://arxiv.org/abs/2305.10250)  ![AAAI](https://img.shields.io/badge/AAAI%202024-blue) [![Star](https://img.shields.io/github/stars/zhongwanjun/MemoryBank-SiliconFriend.svg?style=social&label=Star)](https://github.com/zhongwanjun/MemoryBank-SiliconFriend)
  <a name="graph-based-memory"></a>

#####  Graph-based Memory

* (2026-09) [EdgeMem: LLM-Free Agent Memory Construction and Retrieval via Evidence-Preserving Multi-Anchor Hypergraph](https://arxiv.org/abs/2609.05553) [![Star](https://img.shields.io/github/stars/Soullesskid/edgemem.svg?style=social&label=Star)](https://github.com/Soullesskid/edgemem)
* (2026-09) [Jev-Mem: System-One-Controlled Agentic Memory for Efficient AI Agents](https://arxiv.org/abs/2609.23986)
* (2026-09) [Learning from Failures: Heterogeneous Graph Memory for Small Language Model Tool-Using Agents](https://arxiv.org/abs/2609.28003)
* (2026-07) [Zero-Mem: Zero-Token Memory Operations for LLM Agents](https://arxiv.org/abs/2607.29377) [![Star](https://img.shields.io/github/stars/Zero-Mem/Zero-mem.svg?style=social&label=Star)](https://github.com/Zero-Mem/Zero-mem)
* (2026-01) [MAGMA: A Multi-Graph based Agentic Memory Architecture for AI Agents](https://arxiv.org/abs/2601.03236) [![Star](https://img.shields.io/github/stars/FredJiang0324/MAMGA.svg?style=social&label=Star)](https://github.com/FredJiang0324/MAMGA)
* (2025-10) [D-SMART: Enhancing LLM Dialogue Consistency via Dynamic Structured Memory And Reasoning Tree](https://arxiv.org/abs/2510.13363) 
* (2025-04) [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413) [![Star](https://img.shields.io/github/stars/mem0ai/mem0.svg?style=social&label=Star)](https://github.com/mem0ai/mem0)
* (2025-01) [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956) [![Star](https://img.shields.io/github/stars/getzep/zep.svg?style=social&label=Star)](https://github.com/getzep/zep) 
* (2024-07) [AriGraph: Learning Knowledge Graph World Models with Episodic Memory for LLM Agents](https://arxiv.org/abs/2407.04363)  ![IJCAI 2025](https://img.shields.io/badge/IJCAI%202025-blue) [![Star](https://img.shields.io/github/stars/AIRI-Institute/AriGraph.svg?style=social&label=Star)](https://github.com/AIRI-Institute/AriGraph) 
* (2024-06) [GraphReader: Building Graph-based Agent to Enhance Long-Context Abilities of Large Language Models](https://arxiv.org/abs/2406.14550) ![EMNLP 2024 Findings](https://img.shields.io/badge/EMNLP%202024%20Findings-blue) 
* (2024-02) [KG-Agent: An Efficient Autonomous Agent Framework for Complex Reasoning over Knowledge Graph](https://arxiv.org/abs/2402.11163) ![ACL](https://img.shields.io/badge/ACL%202025-blue) 

<a name="hierarchical-memory"></a>
#####  Hierarchical Memory

* (2026-10) [OneStreamer: Unifying Perception, Memory, and Proactive Response in Streaming Video Interaction](https://arxiv.org/abs/2610.01762) [![Star](https://img.shields.io/github/stars/MCG-NJU/OneStreamer.svg?style=social&label=Star)](https://github.com/MCG-NJU/OneStreamer) ![Multimodal](https://img.shields.io/badge/Multimodal-9B8CFF?style=flat)

* (2026-08) [Weighted Memory Tree: Remembering What Matters for Long-Horizon LLM Agents](https://arxiv.org/abs/2608.20631)
* (2026-04) [StructMem: Structured Memory for Long-Horizon Behavior in LLMs](https://arxiv.org/abs/2604.21748) ![ACL 2026](https://img.shields.io/badge/ACL%202026-blue) [![Star](https://img.shields.io/github/stars/zjunlp/LightMem.svg?style=social&label=Star)](https://github.com/zjunlp/LightMem)
* (2026-02) [Beyond RAG for Agent Memory: Retrieval by Decoupling and Aggregation](https://arxiv.org/abs/2602.02007)  [![Website](https://img.shields.io/badge/Website-Project-green)](https://zhanghao-xmemory.github.io/Academic-project-page-template/) [![Star](https://img.shields.io/github/stars/HU-xiaobai/xMemory.svg?style=social&label=Star)](https://github.com/HU-xiaobai/xMemory)
* (2026-02) [HyMem: Hybrid Memory Architecture with Dynamic Retrieval Scheduling](https://arxiv.org/abs/2602.13933)  [![Star](https://img.shields.io/github/stars/xiaochenzhao-svg/HyMem.svg?style=social&label=Star)](https://github.com/xiaochenzhao-svg/HyMem)
* (2025-10) [Beyond a Million Tokens: Benchmarking and Enhancing Long-Term Memory in LLMs](https://arxiv.org/abs/2510.27246) ![ICLR](https://img.shields.io/badge/ICLR%202026-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://mohammadtavakoli78.github.io/beam-light) [![Star](https://img.shields.io/github/stars/zjunlp/LightMem.svg?style=social&label=Star)](https://github.com/mohammadtavakoli78/BEAM)
* (2025-10) [LightMem: Lightweight and Efficient Memory-Augmented Generation](https://www.arxiv.org/abs/2510.18866) [![Star](https://img.shields.io/github/stars/zjunlp/LightMem.svg?style=social&label=Star)](https://github.com/zjunlp/LightMem)
* (2025-07) [Hierarchical Memory for High-Efficiency Long-Term Reasoning in LLM Agents](https://arxiv.org/abs/2507.22925)
* (2025-07) [MemOS: A Memory OS for AI System](https://arxiv.org/abs/2507.03724) [![Star](https://img.shields.io/github/stars/MemTensor/MemOS.svg?style=social&label=Star)](https://github.com/MemTensor/MemOS)
* (2025-06) [Memory OS of AI Agent](https://arxiv.org/abs/2506.06326) ![EMNLP 2025](https://img.shields.io/badge/EMNLP%202025-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://baijia.online/memoryos/) [![Star](https://img.shields.io/github/stars/BAI-LAB/MemoryOS.svg?style=social&label=Star)](https://github.com/BAI-LAB/MemoryOS)
* (2024-08) [HiAgent: Hierarchical Working Memory Management for Solving Long-Horizon Agent Tasks with Large Language Model](https://arxiv.org/abs/2408.09559) ![ACL](https://img.shields.io/badge/ACL%202025-blue) [![Star](https://img.shields.io/github/stars/HiAgent2024/HiAgent.svg?style=social&label=Star)](https://github.com/HiAgent2024/HiAgent)
* (2024-02) [A Human-Inspired Reading Agent with Gist Memory of Very Long Contexts](https://arxiv.org/abs/2402.09727) ![ICML 2024](https://img.shields.io/badge/ICML%202024-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://read-agent.github.io/) [![Star](https://img.shields.io/github/stars/read-agent/read-agent.github.io.svg?style=social&label=Star)](https://github.com/read-agent/read-agent.github.io/blob/main/assets/read_agent_demo.ipynb)
* (2023-10) [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)  [![Star](https://img.shields.io/github/stars/letta-ai/letta.svg?style=social&label=Star)](https://github.com/letta-ai/letta) 

<a name="skills"></a>

#### Procedural Reuse via Skills

* (2026-09) [Subagents vs Agent Skills: Executing Reusable Knowledge for Long-Horizon Agentic Tasks](https://arxiv.org/abs/2609.09233)
* (2026-09) [SkillGLoW: Procedural-Family Skill Consolidation for Self-Improving Agents on Long-Horizon Task Streams](https://arxiv.org/abs/2609.02217)
* (2026-09) [MASkills: Continual Skills Optimization for Multi-Agent LLM Systems](https://arxiv.org/abs/2609.02094) ![EMNLP 2026 Findings](https://img.shields.io/badge/EMNLP%202026%20Findings-blue) [![Star](https://img.shields.io/github/stars/DaRL-GenAI/MASkills.svg?style=social&label=Star)](https://github.com/DaRL-GenAI/MASkills)
* (2026-09) [CoSkill: Joint Reinforcement Learning of Reasoning and Meta-Skill Agents for Hierarchical Skill Evolution](https://arxiv.org/abs/2609.04865) [![Star](https://img.shields.io/github/stars/jinyuan-cookie/CoSkill.svg?style=social&label=Star)](https://github.com/jinyuan-cookie/CoSkill)
* (2026-08) [When Not to Imitate: Boundary-Aware Skill Memory for Reliable Tool-Use LLM Agents](https://arxiv.org/abs/2608.22339)
* (2026-08) [KV-Skill: Forging Expertise in the Model's Native Language](https://arxiv.org/abs/2608.05475) [![Star](https://img.shields.io/github/stars/shawnzhg/KV-Skill.svg?style=social&label=Star)](https://github.com/shawnzhg/KV-Skill)
* (2026-07) [SKILL-KD: Contrastive Skill Distillation for LLM Agents](https://arxiv.org/abs/2607.28048)
* (2026-05) [SkillLens: Adaptive Multi-Granularity Skill Reuse for Cost-Efficient LLM Agents](https://arxiv.org/abs/2605.08386)
* (2026-05) [SkillOS: Learning Skill Curation for Self-Evolving Agents](https://arxiv.org/abs/2605.06614)
* (2026-04) [Graph-of-Skills: Dependency-Aware Structural Retrieval for Massive Agent Skills](https://arxiv.org/abs/2604.05333) [![Star](https://img.shields.io/github/stars/davidliuk/graph-of-skills.svg?style=social&label=Star)](https://github.com/davidliuk/graph-of-skills)
* (2026-04) [SkillClaw: Let Skills Evolve Collectively with Agentic Evolver](https://arxiv.org/abs/2604.08377)  [![Star](https://img.shields.io/github/stars/AMAP-ML/SkillClaw.svg?style=social&label=Star)](https://github.com/AMAP-ML/SkillClaw) 
* (2026-04) [CoEvoSkills: Self-Evolving Agent Skills via Co-Evolutionary Verification](https://arxiv.org/abs/2604.01687) [![Website](https://img.shields.io/badge/Website-Project-green)](https://zhang-henry.github.io/CoEvoSkills/)  [![Star](https://img.shields.io/github/stars/Zhang-Henry/CoEvoSkills.svg?style=social&label=Star)](https://github.com/Zhang-Henry/CoEvoSkills) 
* (2026-04) [SKILLFOUNDRY: Building Self-Evolving Agent Skill Libraries from Heterogeneous Scientific Resources](https://arxiv.org/abs/2604.03964) [![Website](https://img.shields.io/badge/Website-Project-green)](https://ma-compbio-lab.github.io/SkillFoundry/#overview) [![Star](https://img.shields.io/github/stars/ma-compbio-lab/SkillFoundry.svg?style=social&label=Star)](https://github.com/ma-compbio-lab/SkillFoundry)
* (2026-03) [SkillReducer: Optimizing LLM Agent Skills for Token Efficiency](https://arxiv.org/abs/2603.29919)
* (2026-03) [Trace2Skill: Distill Trajectory-Local Lessons into Transferable Agent Skills](https://arxiv.org/abs/2603.25158) [![Star](https://img.shields.io/github/stars/Qwen-Applications/Trace2Skill.svg?style=social&label=Star)](https://github.com/Qwen-Applications/Trace2Skill)
* (2026-03) [AutoSkill: Experience-Driven Lifelong Learning via Skill Self-Evolution](https://arxiv.org/abs/2603.01145)  [![Star](https://img.shields.io/github/stars/ECNU-ICALK/AutoSkill.svg?style=social&label=Star)](https://github.com/ECNU-ICALK/AutoSkill) 
* (2026-02) [MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](https://arxiv.org/abs/2602.02474) [![Website](https://img.shields.io/badge/Website-Project-green)](https://viktoraxelsen.github.io/MemSkill/)  [![Star](https://img.shields.io/github/stars/ViktorAxelsen/MemSkill.svg?style=social&label=Star)](https://github.com/ViktorAxelsen/MemSkill)
* (2026-02) [Skill-Pro: Learning Reusable Skills from Experience via Non-Parametric PPO for LLM Agents](https://arxiv.org/abs/2602.01869) ![ICML 2026](https://img.shields.io/badge/ICML%202026%20spotlight-blue) 
* (2026-02) [SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning](https://arxiv.org/abs/2602.08234) [![Star](https://img.shields.io/github/stars/aiming-lab/SkillRL.svg?style=social&label=Star)](https://github.com/aiming-lab/SkillRL)

<a name="multi-agent-memory"></a>

#### Multi-Agent Memory

<a name="shared-memory"></a>

#####  Shared Memory

* (2026-11) [SwarmEvolve: Latent Agent Swarms for Evolutionary Discovery and Optimization](https://arxiv.org/abs/2611.08483) [![Star](https://img.shields.io/github/stars/Qile-J/SwarmEvolve.svg?style=social&label=Star)](https://github.com/Qile-J/SwarmEvolve)
* (2026-09) [Learning What to Retain: Gated-Memory Routing for Efficient Collaboration in Multi-Agent LLM Systems](https://arxiv.org/abs/2609.00237) [![Star](https://img.shields.io/github/stars/rajibrhasan/gated-memory-routing.svg?style=social&label=Star)](https://github.com/rajibrhasan/gated-memory-routing)
* (2026-09) [MACE: Memory-Agent Co-Evolution with Adaptive Memory Graphs for Multi-Agent Systems](https://arxiv.org/abs/2609.21533)
* (2026-02) [LatentMem: Customizing Latent Memory for Multi-Agent Systems](https://arxiv.org/abs/2602.03036)  [![Star](https://img.shields.io/github/stars/KANABOON1/LatentMem.svg?style=social&label=Star)](https://github.com/KANABOON1/LatentMem) 
*  (2025-11) [Latent Collaboration in Multi-Agent Systems](https://arxiv.org/abs/2511.20639) [![Star](https://img.shields.io/github/stars/Gen-Verse/LatentMAS.svg?style=social&label=Star)](https://github.com/Gen-Verse/LatentMAS)
* (2025-11) [MemIndex: Agentic Event-based Distributed Memory Management for Multi-agent Systems](https://dl.acm.org/doi/10.1145/3774946) ![ACM TAAS](https://img.shields.io/badge/ACM%20TAAS%202025-blue)
* (2025-10) [Cache-to-Cache: Direct Semantic Communication Between Large Language Models](https://arxiv.org/abs/2510.03215) ![ICLR](https://img.shields.io/badge/ICLR%202026-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://fuvty.github.io/C2C_Project_Page/)  [![Star](https://img.shields.io/github/stars/thu-nics/C2C.svg?style=social&label=Star)](https://github.com/thu-nics/C2C)
* (2025-10) [KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems](https://arxiv.org/abs/2510.12872) ![NeurIPS](https://img.shields.io/badge/NeurIPS%202025-blue) [![Star](https://img.shields.io/github/stars/FastMAS/KVCOMM.svg?style=social&label=Star)](https://github.com/FastMAS/KVCOMM)
* (2025-08) [RCR-Router: Efficient Role-Aware Context Routing for Multi-Agent LLM Systems with Structured Memory](https://arxiv.org/abs/2508.04903) 
* (2025-07) [MIRIX: Multi-Agent Memory System for LLM-Based Agents](https://arxiv.org/abs/2507.07957) [![Website](https://img.shields.io/badge/Website-Project-green)](https://mirix.io/)  [![Star](https://img.shields.io/github/stars/Mirix-AI/MIRIX.svg?style=social&label=Star)](https://github.com/Mirix-AI/MIRIX)
* (2025-06) [G-Memory: Tracing Hierarchical Memory for Multi-Agent Systems](https://arxiv.org/abs/2506.07398) ![NeurIPS](https://img.shields.io/badge/NeurIPS%202025%20spotlight-blue) [![Star](https://img.shields.io/github/stars/bingreeky/GMemory.svg?style=social&label=Star)](https://github.com/bingreeky/GMemory)
* (2024-04) [Memory Sharing for Large Language Model based Agents](https://arxiv.org/abs/2404.09982) [![Star](https://img.shields.io/github/stars/GHupppp/InteractiveMemorySharingLLM.svg?style=social&label=Star)](https://github.com/GHupppp/InteractiveMemorySharingLLM)

<a name="local-memory"></a>
#####  Local Memory

* (2025-08) [Intrinsic Memory Agents: Heterogeneous Multi-Agent LLM Systems through Structured Contextual Memory](https://arxiv.org/abs/2508.08997) 
* (2025-04) [AgentNet: Decentralized Evolutionary Coordination for LLM-based Multi-Agent Systems](https://arxiv.org/abs/2504.00587) ![NeurIPS](https://img.shields.io/badge/NeurIPS%202025-blue)  [![Star](https://img.shields.io/github/stars/zoe-yyx/AgentNet.svg?style=social&label=Star)](https://github.com/zoe-yyx/AgentNet)
* (2025-02) [LLM-Powered Decentralized Generative Agents with Adaptive Hierarchical Knowledge Graph for Cooperative Planning](https://arxiv.org/abs/2502.05453)  [![Website](https://img.shields.io/badge/Website-Project-green)](https://happyeureka.github.io/damcs/) [![Star](https://img.shields.io/github/stars/13RENDA/Mcrafter_LLM_Agent.svg?style=social&label=Star)](https://github.com/13RENDA/Mcrafter_LLM_Agent)

<a name="mixed-memory"></a>

#####  Mixed Memory

* (2026-09) [CoMem: Collective-Individual Memory Synergy for Evolutionary Multi-Agent Systems](https://arxiv.org/abs/2609.15009)
* (2025-10) [LEGOMem: Modular Procedural Memory for Multi-agent LLM Systems for Workflow Automation](https://arxiv.org/abs/2510.04851) ![AAMAS 2026](https://img.shields.io/badge/AAMAS%202026%20Extended%20Abstract-blue)
* (2025-05) [Collaborative Memory: Multi-User Memory Sharing in LLM Agents with Dynamic Access Control](https://arxiv.org/abs/2505.18279)
* (2025-01) [SRMT: Shared Memory for Multi-agent Lifelong Pathfinding](https://arxiv.org/abs/2501.13200)  [![Star](https://img.shields.io/github/stars/Aloriosa/srmt.svg?style=social&label=Star)](https://github.com/Aloriosa/srmt)

<a name="tool-use"></a>

### 🛠️Tool Use

![tool-learning](assets/tool-learning.png)

<a name="tool-selection"></a>
#### Tool Selection

<a name="external-retriever"></a>

#####  External Retriever

* (2026-09) [Toollery: Scaling LLM Agents to Thousands of Skills and Tools](https://arxiv.org/abs/2609.22218)
* (2026-07) [Scalable LLM Agent Tool Access in the Cloud](https://arxiv.org/abs/2607.15593)
* (2025-10) [ToolScope: Enhancing LLM Agent Tool Use through Tool Merging and Context-Aware Filtering](https://arxiv.org/abs/2510.20036) ![ACL](https://img.shields.io/badge/ACL%202026-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://toolscope.github.io/)
* (2024-10) [Toolshed: Scale Tool-Equipped Agents with Advanced RAG-Tool Fusion and Tool Knowledge Bases](https://arxiv.org/abs/2410.14594) ![ICAART](https://img.shields.io/badge/ICAART%202025-blue)  [![Star](https://img.shields.io/github/stars/EliasLumer/Toolshed-Scale-Tool-Equipped-Agents-with-Advanced-RAG-Tool-Fusion-and-Tool-Knowledge-Bases.svg?style=social&label=Star)](https://github.com/EliasLumer/Toolshed-Scale-Tool-Equipped-Agents-with-Advanced-RAG-Tool-Fusion-and-Tool-Knowledge-Bases)
* (2024-10) [From Exploration to Mastery: Enabling LLMs to Master Tools via Self-Driven Interactions](https://arxiv.org/abs/2410.08197) ![ICLR](https://img.shields.io/badge/ICLR%202025%20oral-blue)  [![Star](https://img.shields.io/github/stars/quchangle1/DRAFT.svg?style=social&label=Star)](https://github.com/quchangle1/DRAFT)
* (2024-02) [AnyTool: Self-Reflective, Hierarchical Agents for Large-Scale API Calls](https://arxiv.org/abs/2402.04253) ![ICML](https://img.shields.io/badge/ICML%202024-blue)  [![Star](https://img.shields.io/github/stars/dyabel/AnyTool.svg?style=social&label=Star)](https://github.com/dyabel/AnyTool)
* (2023-12) [ProTIP: Progressive Tool Retrieval Improves Planning](https://arxiv.org/abs/2312.10332) ![EACL 2024 Workshop](https://img.shields.io/badge/EACL%202024%20Workshop-blue)

<a name="multi-label-classification-mlc"></a>
#####  Multi-Label Classification (MLC)

* (2026-02) [TabAgent: Distilling LLM Agent Components into Cheap Classifiers](https://arxiv.org/abs/2602.16429)  [![Star](https://img.shields.io/github/stars/dolev31/TabAgent.svg?style=social&label=Star)](https://github.com/dolev31/TabAgent)
* (2024-09) [Efficient and Scalable Estimation of Tool Representations in Vector Space](https://arxiv.org/abs/2409.02141) [![Star](https://img.shields.io/github/stars/SqueezeAILab/Tool2Vec.svg?style=social&label=Star)](https://github.com/SqueezeAILab/Tool2Vec)
* (2024-09) [TinyAgent: Function Calling at the Edge](https://arxiv.org/abs/2409.00608) ![EMNLP 2024 Demo](https://img.shields.io/badge/EMNLP%202024%20Demo-blue)  [![Star](https://img.shields.io/github/stars/SqueezeAILab/TinyAgent.svg?style=social&label=Star)](https://github.com/SqueezeAILab/TinyAgent)

<a name="vocabulary-based-retrieval"></a>
#####  Vocabulary-based Retrieval

* (2025-03) [Chain-of-Tools: Utilizing Massive Unseen Tools in the CoT Reasoning of Frozen Language Models](https://arxiv.org/abs/2503.16779)  [![Star](https://img.shields.io/github/stars/fairyshine/Chain-of-Tools.svg?style=social&label=Star)](https://github.com/fairyshine/Chain-of-Tools)
* (2024-10) [Toolken+: Improving LLM Tool Usage with Reranking and a Reject Option](https://arxiv.org/abs/2410.12004) ![EMNLP 2024 Findings](https://img.shields.io/badge/EMNLP%202024%20Findings-blue)
* (2024-10) [ToolGen: Unified Tool Retrieval and Calling via Generation](https://arxiv.org/abs/2410.03439) ![ICLR](https://img.shields.io/badge/ICLR%202025-blue) [![Star](https://img.shields.io/github/stars/Reason-Wang/ToolGen.svg?style=social&label=Star)](https://github.com/Reason-Wang/ToolGen)
* (2024-07) [Concise and Precise Context Compression for Tool-Using Language Models](https://arxiv.org/abs/2407.02043) ![ACL 2024 Findings](https://img.shields.io/badge/ACL%202024%20Findings-blue) 
* (2023-05) [ToolkenGPT: Augmenting Frozen Language Models with Massive Tools via Tool Embeddings](https://arxiv.org/abs/2305.11554) ![NeurIPS](https://img.shields.io/badge/NeurIPS%202023%20oral-blue) [![Star](https://img.shields.io/github/stars/Ber666/ToolkenGPT.svg?style=social&label=Star)](https://github.com/Ber666/ToolkenGPT)

<a name="tool-calling"></a>

#### Tool Calling

<a name="in-place-parameter-filling"></a>
#####  In-Place Parameter Filling

* (2026-10) [SchemaFill: Efficient LLM Tool Calling via Slot-Parallel Speculative Decoding](https://arxiv.org/abs/2610.07086) [![Star](https://img.shields.io/github/stars/Czzzk/SchemaFill.svg?style=social&label=Star)](https://github.com/Czzzk/SchemaFill)
* (2024-01) [Efficient Tool Use with Chain-of-Abstraction Reasoning](https://arxiv.org/abs/2401.17464) ![COLING 2025](https://img.shields.io/badge/COLING%202025-blue)
* (2023-02) [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761) ![NeurIPS](https://img.shields.io/badge/NeurIPS%202023%20oral-blue)

<a name="parallel-tool-calling"></a>

#####  Parallel Tool Calling

* (2026-02) [W&D:Scaling Parallel Tool Calling for Efficient Deep Research Agents](https://arxiv.org/abs/2602.07359) [![Website](https://img.shields.io/badge/Website-Project-green)](https://xqlin98.github.io/wide-deep-research-agent/) [![Star](https://img.shields.io/github/stars/SalesforceAIResearch/MCP-Universe?style=social&label=Star)](https://github.com/SalesforceAIResearch/MCP-Universe)
* (2024-11) [CATP-LLM: Empowering Large Language Models for Cost-Aware Tool Planning](https://arxiv.org/abs/2411.16313) ![ICCV 2025](https://img.shields.io/badge/ICCV%202025-blue) [![Star](https://img.shields.io/github/stars/duowuyms/OpenCATP-LLM?style=social&label=Star)](https://github.com/duowuyms/OpenCATP-LLM)
* (2024-05) [An LLM-Tool Compiler for Fused Parallel Function Calling](https://arxiv.org/abs/2405.17438)
* (2023-12) [An LLM Compiler for Parallel Function Calling](https://arxiv.org/abs/2312.04511) ![ICML 2024](https://img.shields.io/badge/ICML%202024-blue) [![Star](https://img.shields.io/github/stars/SqueezeAILab/LLMCompiler.svg?style=social&label=Star)](https://github.com/SqueezeAILab/LLMCompiler)

<a name="cost-aware-tool-calling"></a>

#####  Cost-Aware Tool Calling

* (2026-11) [Tools Need Not Speak in Text: Latent Context Compression for Agents](https://arxiv.org/abs/2611.06500)
* (2026-09) [DTOC: Dynamic Tool Output Compression for Adaptive Context Management in AI Agents](https://arxiv.org/abs/2609.26121)
* (2026-08) [ReCache: Efficient KV Cache Reuse and Compression for Tool-Augmented LLM Agents](https://arxiv.org/abs/2608.19662) [![Star](https://img.shields.io/github/stars/EIT-NLP/ReCache.svg?style=social&label=Star)](https://github.com/EIT-NLP/ReCache)
* (2025-07) [A Joint Optimization Framework for Enhancing Efficiency of Tool Utilization in LLM Agents](https://aclanthology.org/2025.findings-acl.1149/) ![ACL 2025 Findings](https://img.shields.io/badge/ACL%202025%20Findings-blue) [![Star](https://img.shields.io/github/stars/Bingo-W/ToolOptimization.svg?style=social&label=Star)](https://github.com/Bingo-W/ToolOptimization)
* (2025-05) [Distilling LLM Agent into Small Models with Retrieval and Code Tools](https://arxiv.org/abs/2505.17612) [![Star](https://img.shields.io/github/stars/Nardien/agent-distillation.svg?style=social&label=Star)](https://github.com/Nardien/agent-distillation)
* (2025-03) [Alignment for Efficient Tool Calling of Large Language Models](https://arxiv.org/abs/2503.06708) ![EMNLP 2025](https://img.shields.io/badge/EMNLP%202025-blue)
* (2025-02) [ToolCoder: A Systematic Code-Empowered Tool Learning Framework for Large Language Models](https://arxiv.org/abs/2502.11404) ![ACL 2025](https://img.shields.io/badge/ACL%202025-blue) [![Star](https://img.shields.io/github/stars/dhx20150812/toolcoder.svg?style=social&label=Star)](https://github.com/dhx20150812/toolcoder)
* (2024-02) [Budget-Constrained Tool Learning with Planning](https://arxiv.org/abs/2402.15960) ![ACL 2024 Findings](https://img.shields.io/badge/ACL%202024%20Findings-blue) [![Star](https://img.shields.io/github/stars/THUNLP-MT/BTP.svg?style=social&label=Star)](https://github.com/THUNLP-MT/BTP)
* (2024-01) [TroVE: Inducing Verifiable and Efficient Toolboxes for Solving Programmatic Tasks](https://arxiv.org/abs/2401.12869) ![ICML 2024](https://img.shields.io/badge/ICML%202024-blue) [![Star](https://img.shields.io/github/stars/zorazrw/trove.svg?style=social&label=Star)](https://github.com/zorazrw/trove)

<a name="efficient-test-time-scaling"></a>

#####  Efficient Test-Time Scaling

* (2026-03) [ToolTree: Efficient LLM Agent Tool Planning via Dual-Feedback Monte Carlo Tree Search and Bidirectional Pruning](https://arxiv.org/abs/2603.12740) ![ICLR](https://img.shields.io/badge/ICLR%202026-blue) [![Star](https://img.shields.io/github/stars/SYang2000/ICLR_2026_ToolTree?style=social)](https://github.com/SYang2000/ICLR_2026_ToolTree) 
* (2026-03) [Utility-Guided Agent Orchestration for Efficient LLM Tool Use](https://arxiv.org/abs/2603.19896) 
* (2024-09) [ToolPlanner: A Tool Augmented LLM for Multi Granularity Instructions with Path Planning and Feedback](https://arxiv.org/abs/2409.14826) ![EMNLP 2024](https://img.shields.io/badge/EMNLP%202024-blue) [![Star](https://img.shields.io/github/stars/XiaoMi/toolplanner.svg?style=social&label=Star)](https://github.com/XiaoMi/toolplanner)
* (2023-10) [ToolChain\*: Efficient Action Space Navigation in Large Language Models with A\* Search](https://arxiv.org/abs/2310.13227) ![ICLR](https://img.shields.io/badge/ICLR%202024-blue) 

<a name="efficient-tool-calling-with-post-training"></a>

#####  Efficient Tool Calling with Post-training

* (2026-05) [On Effectiveness and Efficiency of Agentic Tool-calling and RL Training](https://arxiv.org/abs/2606.00135)  [![ICML 2026](https://img.shields.io/badge/ICML%202026-blue)](https://openreview.net/forum?id=OcqbkROe8J) 
* (2025-11) [ToolOrchestra: Elevating Intelligence via Efficient Model and Tool Orchestration](https://arxiv.org/abs/2511.21689)  [![Website](https://img.shields.io/badge/Website-Project-green)](https://research.nvidia.com/labs/lpr/ToolOrchestra/) [![Star](https://img.shields.io/github/stars/NVlabs/ToolOrchestra.svg?style=social&label=Star)](https://github.com/NVlabs/ToolOrchestra)
* (2025-09) [ToolRM: Outcome Reward Models for Tool-Calling Large Language Models](https://arxiv.org/abs/2509.11963)
* (2025-04) [Acting Less is Reasoning More! Teaching Model to Act Efficiently](https://arxiv.org/abs/2504.14870)

<a name="tool-integrated-reasoning-tir"></a>
#### Tool-Integrated Reasoning (TIR)

<a name="selective-invocation"></a>

#####  Selective Invocation

* (2026-01) [Over-Searching in Search-Augmented Large Language Models](https://arxiv.org/abs/2601.05503) ![EACL 2026](https://img.shields.io/badge/EACL%202026-blue) [![Star](https://img.shields.io/github/stars/apple/ml-over-searching.svg?style=social&label=Star)](https://github.com/apple/ml-over-searching)
* (2025-09) [TableMind: An Autonomous Programmatic Agent for Tool-Augmented Table Reasoning](https://arxiv.org/abs/2509.06278) ![WSDM 2026](https://img.shields.io/badge/WSDM%202026-blue) [![Star](https://img.shields.io/github/stars/lennendd/TableMind.svg?style=social&label=Star)](https://github.com/lennendd/TableMind)
* (2025-05) [Tool-Star: Empowering LLM-Brained Multi-Tool Reasoner via Reinforcement Learning](https://arxiv.org/abs/2505.16410) [![Star](https://img.shields.io/github/stars/RUC-NLPIR/Tool-Star.svg?style=social&label=Star)](https://github.com/RUC-NLPIR/Tool-Star)
* (2025-02) [SMART: Self-Aware Agent for Tool Overuse Mitigation](https://arxiv.org/abs/2502.11435) ![ACL 2025 Findings](https://img.shields.io/badge/ACL%202025%20Findings-blue) [![Star](https://img.shields.io/github/stars/qiancheng0/Open-SMARTAgent.svg?style=social&label=Star)](https://github.com/qiancheng0/Open-SMARTAgent)
* (2024-03) [Agent-FLAN: Designing Data and Methods of Effective Agent Tuning for Large Language Models](https://arxiv.org/abs/2403.12881) ![ACL 2024 Findings](https://img.shields.io/badge/ACL%202024%20Findings-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://internlm.github.io/Agent-FLAN/)  [![Star](https://img.shields.io/github/stars/InternLM/Agent-FLAN.svg?style=social&label=Star)](https://github.com/InternLM/Agent-FLAN)

<a name="cost-aware-policy-optimization"></a>

#####  Cost-Aware Policy Optimization

* (2026-09) [Making Every Tool Call Count: Necessary Tool-Evidence Path Rewards for Agentic Vision-Language Models](https://arxiv.org/abs/2609.03493) ![Multimodal](https://img.shields.io/badge/Multimodal-9B8CFF?style=flat)
* (2026-03) [EvoTool: Self-Evolving Tool-Use Policy Optimization in LLM Agents via Blame-Aware Mutation and Diversity-Aware Selection](https://arxiv.org/abs/2603.04900)
* (2026-02) [Learning from the Irrecoverable: Error-Localized Policy Optimization for Tool-Integrated LLM Reasoning](https://arxiv.org/abs/2602.09598) 
* (2026-01) [Video-o3: Native Interleaved Clue Seeking for Long Video Multi-Hop Reasoning](https://arxiv.org/abs/2601.23224) [![Star](https://img.shields.io/github/stars/MCG-NJU/Video-o3.svg?style=social&label=Star)](https://github.com/MCG-NJU/Video-o3) ![Multimodal](https://img.shields.io/badge/Multimodal-9B8CFF?style=flat)
* (2026-01) [ET-Agent: Incentivizing Effective Tool-Integrated Reasoning Agent via Behavior Calibration](https://arxiv.org/abs/2601.06860) [![Star](https://img.shields.io/github/stars/asilverlight/ET-Agent.svg?style=social&label=Star)](https://github.com/asilverlight/ET-Agent)
* (2025-10) [PORTool: Tool-Use LLM Training with Rewarded Tree](https://arxiv.org/abs/2510.26020)
* (2025-10) [A$^2$FM: An Adaptive Agent Foundation Model for Tool-Aware Hybrid Reasoning](https://arxiv.org/abs/2510.12838) [![Website](https://img.shields.io/badge/Website-Project-green)](https://chain-of-agents-afm.github.io/) [![Star](https://img.shields.io/github/stars/OPPO-PersonalAI/Adaptive_Agent_Foundation_Models.svg?style=social&label=Star)](https://github.com/OPPO-PersonalAI/Adaptive_Agent_Foundation_Models)
* (2025-09) [Toward Effective Tool-Integrated Reasoning via Self-Evolved Preference Learning](https://arxiv.org/abs/2509.23285) [![Star](https://img.shields.io/github/stars/RUC-NLPIR/Tool-Light.svg?style=social&label=Star)](https://github.com/RUC-NLPIR/Tool-Light)
* (2025-09) [TableMind: An Autonomous Programmatic Agent for Tool-Augmented Table Reasoning](https://arxiv.org/abs/2509.06278) ![WSDM 2026](https://img.shields.io/badge/WSDM%202026-blue) [![Star](https://img.shields.io/github/stars/lennendd/TableMind.svg?style=social&label=Star)](https://github.com/lennendd/TableMind)
* (2025-07) [Agentic Reinforced Policy Optimization](https://arxiv.org/abs/2507.19849) [![Star](https://img.shields.io/github/stars/RUC-NLPIR/ARPO.svg?style=social&label=Star)](https://github.com/RUC-NLPIR/ARPO)
* (2025-07) [AutoTIR: Autonomous Tools Integrated Reasoning via Reinforcement Learning](https://arxiv.org/abs/2507.21836) [![Star](https://img.shields.io/github/stars/weiyifan1023/AutoTIR.svg?style=social&label=Star)](https://github.com/weiyifan1023/AutoTIR)
* (2025-05) [Reinforced Internal-External Knowledge Synergistic Reasoning for Efficient Adaptive Search Agent](https://arxiv.org/abs/2505.07596) [![Star](https://img.shields.io/github/stars/hzy312/knowledge-r1.svg?style=social&label=Star)](https://github.com/hzy312/knowledge-r1)
* (2025-05) [Agentic Reasoning and Tool Integration for LLMs via Reinforcement Learning](https://arxiv.org/abs/2505.01441)
* (2025-04) [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958) ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS%202025-blue) [![Star](https://img.shields.io/github/stars/qiancheng0/ToolRL.svg?style=social&label=Star)](https://github.com/qiancheng0/ToolRL)
* (2025-04) [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536) [![Website](https://img.shields.io/badge/Website-Project-green)](https://retool-rl.github.io/) [![Star](https://img.shields.io/github/stars/ReTool-RL/ReTool.svg?style=social&label=Star)](https://github.com/ReTool-RL/ReTool)
* (2025-04) [Synthetic Data Generation & Multi-Step RL for Reasoning & Tool Use](https://arxiv.org/abs/2504.04736) ![COLM 2025](https://img.shields.io/badge/COLM%202025-blue)
* (2025-04) [Acting Less is Reasoning More! Teaching Model to Act Efficiently](https://arxiv.org/abs/2504.14870)


<a name="planning"></a>
### 🧩Planning

![Single-agent planning and multi-agent coordination, including model allocation and routing](assets/planning.png)

<a name="single-agent-planning-efficiency"></a>
#### Single-Agent Planning Efficiency

<a name="adaptive-budgeting-and-control"></a>

#####  Adaptive Budgeting and Control

* (2026-10) [Empowering Edge Agents: A Systematic Analysis of Edge-Cloud Collaboration in LLM Agent Execution](https://arxiv.org/abs/2610.17816) [![Star](https://img.shields.io/github/stars/OpenBMB/EC2-Bench.svg?style=social&label=Star)](https://github.com/OpenBMB/EC2-Bench)
* (2026-10) [Harnessing LLMs as Agents: What Does It Cost?](https://arxiv.org/abs/2610.02488)
* (2026-09) [Act More, Decide Less: Skill-Guided Adaptive Action Chunking for Long-Horizon LLM Agents](https://arxiv.org/abs/2609.02042)
* (2026-09) [AgentRouter: Heterogeneous Model Routing for Cost-Optimal Multi-Step Agentic Workflows](https://arxiv.org/abs/2609.22951)
* (2026-07) [MTRouter: Cost-Aware Multi-Turn LLM Routing with History–Model Joint Embeddings](https://aclanthology.org/2026.acl-long.2045/) ![ACL 2026](https://img.shields.io/badge/ACL%202026-blue)
* (2026-06) [SWE-Router: Routing in Multi-turn Agentic Software Engineering Tasks](https://arxiv.org/abs/2607.00053)
* (2026-06) [Steer, Don't Solve: Training Small Critic Models for Large Code Agents](https://arxiv.org/abs/2606.21811) [![Star](https://img.shields.io/github/stars/shubhamrgandhi/critic-training.svg?style=social&label=Star)](https://github.com/shubhamrgandhi/critic-training)
* (2026-06) [BAGEN: Are LLM Agents Budget-Aware?](https://arxiv.org/abs/2606.00198) [![Website](https://img.shields.io/badge/Website-Project-green)](https://ragen-ai.github.io/bagen/) [![Star](https://img.shields.io/github/stars/mll-lab-nu/BAGEN.svg?style=social&label=Star)](https://github.com/mll-lab-nu/BAGEN)
* (2026-06) [JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence](https://arxiv.org/abs/2606.14777) ![Multimodal](https://img.shields.io/badge/Multimodal-9B8CFF?style=flat) [![Star](https://img.shields.io/github/stars/jd-opensource/JoyAI-VL-Interaction.svg?style=social&label=Star)](https://github.com/jd-opensource/JoyAI-VL-Interaction)
* (2026-04) [Step-level Optimization for Efficient Computer-use Agents](https://arxiv.org/abs/2604.27151)
* (2026-03) [Ares: Adaptive Reasoning Effort Selection for Efficient LLM Agents](https://arxiv.org/abs/2603.07915) 
* (2026-03) [SpecEyes: Accelerating Agentic Multimodal LLMs via Speculative Perception and Planning](https://arxiv.org/abs/2603.23483) [![Star](https://img.shields.io/github/stars/MAC-AutoML/SpecEyes.svg?style=social&label=Star)](https://github.com/MAC-AutoML/SpecEyes) ![Multimodal](https://img.shields.io/badge/Multimodal-9B8CFF?style=flat)
* (2026-02) [Budget-Aware Agentic Routing via Boundary-Guided Training](https://arxiv.org/abs/2602.21227)
* (2026-02) [Think Fast and Slow: Step-Level Cognitive Depth Adaptation for LLM Agents ](https://arxiv.org/abs/2602.12662)  [![Star](https://img.shields.io/github/stars/rhyang2021/CogRouter.svg?style=social)](https://github.com/rhyang2021/CogRouter)
* (2025-11) [Budget-Aware Tool-Use Enables Effective Agent Scaling](https://arxiv.org/abs/2511.17006)
* (2025-09) [Learning When to Plan: Efficiently Allocating Test-Time Compute for LLM Agents](https://arxiv.org/abs/2509.03581) 
* (2025-06) [Query-Level Uncertainty in Large Language Models](https://arxiv.org/abs/2506.09669)  [![Star](https://img.shields.io/github/stars/tigerchen52/query_level_uncertainty.svg?style=social&label=Star)](https://github.com/tigerchen52/query_level_uncertainty)
* (2023-05) [SwiftSage: A Generative Agent with Fast and Slow Thinking for Complex Interactive Tasks](https://arxiv.org/abs/2305.17390) ![NeurIPS](https://img.shields.io/badge/NeurIPS%202023%20spotlight-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://swiftsage.github.io/)  [![Star](https://img.shields.io/github/stars/SwiftSage/SwiftSage.svg?style=social&label=Star)](https://github.com/SwiftSage/SwiftSage)
* (2023-03) [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) ![NeurIPS](https://img.shields.io/badge/NeurIPS%202023-blue) [![Star](https://img.shields.io/github/stars/noahshinn/reflexion.svg?style=social&label=Star)](https://github.com/noahshinn/reflexion)


<a name="structured-search-strategies"></a>

#####  Structured Search

* (2025-05) [Cost-Augmented Monte Carlo Tree Search for LLM-Assisted Planning](https://arxiv.org/abs/2505.14656)
* (2023-12) [ProTIP: Progressive Tool Retrieval Improves Planning](https://arxiv.org/abs/2312.10332)
* (2023-10) [ToolChain\*: Efficient Action Space Navigation in Large Language Models with A\* Search](https://arxiv.org/abs/2310.13227) ![ICLR 2024](https://img.shields.io/badge/ICLR%202024%20poster-blue)
* (2023-10) [Language Agent Tree Search Unifies Reasoning Acting and Planning in Language Models](https://arxiv.org/abs/2310.04406) ![ICML 2024](https://img.shields.io/badge/ICML%202024-blue) [![Star](https://img.shields.io/github/stars/lapisrocks/LanguageAgentTreeSearch.svg?style=social&label=Star)](https://github.com/lapisrocks/LanguageAgentTreeSearch)

<a name="task-decomposition-and-routing"></a>

#####  Task Decomposition

* (2026-10) [TaReD: Tool-Aware Recursive Decomposition for Long-Horizon Tasks](https://arxiv.org/abs/2610.11268)
* (2026-01) [Beyond Entangled Planning: Task-Decoupled Planning for Long-Horizon Agents](https://arxiv.org/abs/2601.07577) 
* (2025-12) [Video-Browser: Towards Agentic Open-web Video Browsing](https://arxiv.org/abs/2512.23044)  [![Star](https://img.shields.io/github/stars/chrisx599/Video-Browser.svg?style=social&label=Star)](https://github.com/chrisx599/Video-Browser) ![Multimodal](https://img.shields.io/badge/Multimodal-9B8CFF?style=flat)
* (2025-05) [Alita: Generalist Agent Enabling Scalable Agentic Reasoning with Minimal Predefinition and Maximal Self-Evolution](https://arxiv.org/abs/2505.20286)  [![Star](https://img.shields.io/github/stars/CharlesQ9/Alita.svg?style=social&label=Star)](https://github.com/CharlesQ9/Alita)
* (2024-02) [AutoGPT+P: Affordance-based Task Planning with Large Language Models](https://arxiv.org/abs/2402.10778) [![Star](https://img.shields.io/gitlab/stars/874?gitlab_url=https%3A%2F%2Fgit.h2t.iar.kit.edu&style=social&label=Star)](https://git.h2t.iar.kit.edu/birr/autogpt-p-standalone)
* (2023-05) [ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models](https://arxiv.org/abs/2305.18323)  [![Star](https://img.shields.io/github/stars/billxbf/ReWOO.svg?style=social&label=Star)](https://github.com/billxbf/ReWOO)
* (2023-03) [HuggingGPT: Solving AI Tasks with ChatGPT and its Friends in Hugging Face](https://arxiv.org/abs/2303.17580) ![NeurIPS 2023](https://img.shields.io/badge/NeurIPS%202023-blue) [![Star](https://img.shields.io/github/stars/microsoft/JARVIS.svg?style=social&label=Star)](https://github.com/microsoft/JARVIS)

<a name="policy-optimization"></a>

#####  Policy Optimization

* (2026-10) [JevSpawn: Adaptive Agentic Inference through Compositional Action Spaces](https://arxiv.org/abs/2610.00437) [![Star](https://img.shields.io/github/stars/Hoyant-Su/JevSpawn.svg?style=social&label=Star)](https://github.com/Hoyant-Su/JevSpawn)
* (2026-10) [LAGEN: Are Vision-Language Agents Latency Aware?](https://ragen-ai.github.io/lagen/assets/paper.pdf) ![Multimodal](https://img.shields.io/badge/Multimodal-9B8CFF?style=flat) [![Website](https://img.shields.io/badge/Website-Project-green)](https://ragen-ai.github.io/lagen/) [![Star](https://img.shields.io/github/stars/mll-lab-nu/latency-aware-agents.svg?style=social&label=Star)](https://github.com/mll-lab-nu/latency-aware-agents)
* (2026-05) [Learning CLI Agents with Structured Action Credit under Selective Observation](https://arxiv.org/abs/2605.08013) ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS%202026-blue) [![Star](https://img.shields.io/github/stars/Hoyant-Su/Agentic-RL-A3.svg?style=social&label=Star)](https://github.com/Hoyant-Su/Agentic-RL-A3)
* (2026-01) [WebAnchor: Anchoring Agent Planning to Stabilize Long-Horizon Web Reasoning](https://arxiv.org/abs/2601.03164) 
* (2025-09) [Planner-R1: Reward Shaping Enables Efficient Agentic RL with Smaller LLMs](https://arxiv.org/abs/2509.25779)
* (2025-08) [Encouraging Good Processes Without the Need for Good Answers: Reinforcement Learning for LLM Agent Planning](https://arxiv.org/abs/2508.19598) ![EMNLP 2025 Industry](https://img.shields.io/badge/EMNLP%202025%20Industry-blue)
* (2025-05) [Planning without Search: Refining Frontier LLMs with Offline Goal-Conditioned RL](https://arxiv.org/abs/2505.18098) ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS%202025-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://jxihong.github.io/pnlc_website/)
* (2025-02) [QLASS: Boosting Language Agent Inference via Q-Guided Stepwise Search](https://arxiv.org/abs/2502.02584) ![ICML 2025](https://img.shields.io/badge/ICML%202025-blue) [![Star](https://img.shields.io/github/stars/Rafa-zy/QLASS.svg?style=social&label=Star)](https://github.com/Rafa-zy/QLASS)
* (2024-03) [Trial and Error: Exploration-Based Trajectory Optimization for LLM Agents](https://arxiv.org/abs/2403.02502) ![ACL 2024](https://img.shields.io/badge/ACL%202024-blue) [![Star](https://img.shields.io/github/stars/Yifan-Song793/ETO.svg?style=social&label=Star)](https://github.com/Yifan-Song793/ETO)
* (2023-12) [ReST meets ReAct: Self-Improvement for Multi-Step Reasoning LLM Agent](https://arxiv.org/abs/2312.10003) ![ICLR 2024 Workshop](https://img.shields.io/badge/ICLR%202024%20Workshop-blue)


<a name="architectural-synergy-with-memory-and-tools"></a>

#####   Memory and Skill Acquisition

* (2026-11) [ReTrace: Distilling Tool-Using Agents into Planner-Free Workflows](https://arxiv.org/abs/2611.14492)
* (2025-10) [GAP: Graph-Based Agent Planning with Parallel Tool Use and Reinforcement Learning](https://arxiv.org/abs/2510.25320)  [![Star](https://img.shields.io/github/stars/WJQ7777/Graph-Agent-Planning.svg?style=social&label=Star)](https://github.com/WJQ7777/Graph-Agent-Planning)
* (2024-07) [Sibyl: Simple yet Effective Agent Framework for Complex Real-world Reasoning](https://arxiv.org/abs/2407.10718) [![Star](https://img.shields.io/github/stars/Ag2S1/Sibyl-System.svg?style=social&label=Star)](https://github.com/Ag2S1/Sibyl-System)
* (2024-06) [GraphReader: Building Graph-based Agent to Enhance Long-Context Abilities of Large Language Models](https://arxiv.org/abs/2406.14550) ![EMNLP 2024 Findings](https://img.shields.io/badge/EMNLP%202024%20Findings-blue)
* (2024-02) [Graph-enhanced Large Language Models in Asynchronous Plan Reasoning](https://arxiv.org/abs/2402.02805) ![ICML 2024](https://img.shields.io/badge/ICML%202024-blue) [![Star](https://img.shields.io/github/stars/fangru-lin/graph-llm-asynchow-plan.svg?style=social&label=Star)](https://github.com/fangru-lin/graph-llm-asynchow-plan)
* (2023-05) [Voyager: An Open-Ended Embodied Agent with Large Language Models](https://arxiv.org/abs/2305.16291) ![TMLR 2024](https://img.shields.io/badge/TMLR%202024-blue) [![Website](https://img.shields.io/badge/Website-Project-green)](https://voyager.minedojo.org/) [![Star](https://img.shields.io/github/stars/MineDojo/Voyager.svg?style=social&label=Star)](https://github.com/MineDojo/Voyager)


<a name="multi-agent-collaborative-efficiency"></a>
#### Multi-Agent Collaborative Efficiency

<a name="topological-efficiency"></a>

#####  Topological Efficiency and Sparsification

* (2026-05) [NeuroMAS: Multi-Agent Systems as Neural Networks with Joint Reinforcement Learning](https://arxiv.org/abs/2605.16757) ![STAI-X 2026](https://img.shields.io/badge/STAI--X%202026-blue) [![Star](https://img.shields.io/github/stars/haoranlustat/NeuroMAS.svg?style=social&label=Star)](https://github.com/haoranlustat/NeuroMAS)
* (2026-04) [InfoSeeker: A Scalable Hierarchical Parallel Agent Framework for Web Information Seeking](https://arxiv.org/abs/2604.02971) [![Star](https://img.shields.io/github/stars/Memento-Teams/InfoSeeker.svg?style=social&label=Star)](https://github.com/Memento-Teams/InfoSeeker)
* (2025-09) [MARS: toward more efficient multi-agent collaboration for LLM reasoning](https://arxiv.org/abs/2509.20502)  [![Star](https://img.shields.io/github/stars/xwang97/MARS.svg?style=social&label=Star)](https://github.com/xwang97/MARS)
* (2025-08) [SafeSieve: From Heuristics to Experience in Progressive Pruning for LLM-based Multi-Agent Communication](https://arxiv.org/abs/2508.11733) ![AAAI 2026](https://img.shields.io/badge/AAAI%202026-blue) [![Star](https://img.shields.io/github/stars/csgen/SafeSieve.svg?style=social&label=Star)](https://github.com/csgen/SafeSieve)
* (2025-03) [AgentDropout: Dynamic Agent Elimination for Token-Efficient and High-Performance LLM-Based Multi-Agent Collaboration](https://arxiv.org/abs/2503.18891) ![ACL 2025](https://img.shields.io/badge/ACL%202025-blue) [![Star](https://img.shields.io/github/stars/wangzx1219/AgentDropout.svg?style=social&label=Star)](https://github.com/wangzx1219/AgentDropout)
* (2025-02) [S$^2$-MAD: Breaking the Token Barrier to Enhance Multi-Agent Debate Efficiency](https://arxiv.org/abs/2502.04790) ![NAACL 2025](https://img.shields.io/badge/NAACL%202025-blue)
* (2024-10) [Cut the Crap: An Economical Communication Pipeline for LLM-based Multi-Agent Systems](https://arxiv.org/abs/2410.02506) ![ICLR 2025](https://img.shields.io/badge/ICLR%202025-blue) [![Star](https://img.shields.io/github/stars/yanweiyue/AgentPrune.svg?style=social&label=Star)](https://github.com/yanweiyue/AgentPrune)
* (2024-09) [GroupDebate: Enhancing the Efficiency of Multi-Agent Debate Using Group Discussion](https://arxiv.org/abs/2409.14051) 
* (2024-06) [Scaling Large Language Model-based Multi-Agent Collaboration](https://arxiv.org/abs/2406.07155) ![ICLR 2025](https://img.shields.io/badge/ICLR%202025-blue) [![Star](https://img.shields.io/github/stars/OpenBMB/ChatDev.svg?style=social&label=Star)](https://github.com/OpenBMB/ChatDev) 
* (2024-06) [Chain of Agents: Large Language Models Collaborating on Long-Context Tasks](https://arxiv.org/abs/2406.02818) ![NeurIPS 2024](https://img.shields.io/badge/NeurIPS%202024-blue)


<a name="protocol-and-context-optimization"></a>

#####  Protocol and Context Optimization

* (2026-10) [Jev-LiteMAS: Separating Decisions from Generation in Multi-Agent Workflows](https://arxiv.org/abs/2610.21411)
* (2026-08) [AgonAlpha: Autonomous Alpha Discovery via Prompt Economy and Scalable Agentic Search](https://arxiv.org/abs/2608.11250) [![Star](https://img.shields.io/github/stars/AutoResearch-Factory/AgonAlpha.svg?style=social&label=Star)](https://github.com/AutoResearch-Factory/AgonAlpha)
* (2026-08) [SyncPlan: Long-Horizon LLM Coordination with Explicit Synchronization and Adaptive Correction](https://arxiv.org/abs/2608.01652)
* (2026-08) [BANDMAS: Causality-Inspired Semantic Packet Scheduling for Bandwidth-Efficient Multi-Agent Collaboration](https://arxiv.org/abs/2608.00458)
* (2026-06) [Agon: An Autonomous Large-Scale Omnidisciplinary Research System Built on Prompt Economy](https://arxiv.org/abs/2606.24177) [![Star](https://img.shields.io/github/stars/AutoResearch-Factory/Agon.svg?style=social&label=Star)](https://github.com/AutoResearch-Factory/Agon)
* (2025-10) [Stop Wasting Your Tokens: Towards Efficient Runtime Multi-Agent Systems](https://arxiv.org/abs/2510.26585) 
* (2025-09) [Free-MAD: Consensus-Free Multi-Agent Debate](https://arxiv.org/abs/2509.11035)
* (2025-07) [CONSENSAGENT: Towards Efficient and Effective Consensus in Multi-Agent LLM Interactions Through Sycophancy Mitigation](https://aclanthology.org/2025.findings-acl.1141/) ![ACL 2025 Findings](https://img.shields.io/badge/ACL%202025%20Findings-blue)
* (2025-07) [CodeAgents: A Token-Efficient Framework for Codified Multi-Agent Reasoning in LLMs](https://arxiv.org/abs/2507.03254)  [![Code](https://img.shields.io/badge/Code-Anonymous-lightgrey?style=social&logo=github&logoColor=black)](https://anonymous.4open.science/r/CodifyingAgent-5A86)
* (2024-05) [Smurfs: Multi-Agent System using Context-Efficient DFSDT for Tool Planning](https://arxiv.org/abs/2405.05955) ![NAACL 2025](https://img.shields.io/badge/NAACL%202025-blue) [![Star](https://img.shields.io/github/stars/FreedomIntelligence/Smurfs.svg?style=social&label=Star)](https://github.com/FreedomIntelligence/Smurfs)

<a name="model-allocation-and-routing"></a>

#####  Model Allocation and Routing

Teams can assign models to roles in advance or choose which agent and model should handle each step.

* (2026-07) [EvoRoute: Experience-Driven Self-Routing LLM Agent Systems](https://aclanthology.org/2026.acl-long.1771/) ![ACL 2026](https://img.shields.io/badge/ACL%202026-blue)
* (2025-03) [ReSo: A Reward-driven Self-organizing LLM-based Multi-Agent System for Reasoning Tasks](https://arxiv.org/abs/2503.02390) ![EMNLP 2025](https://img.shields.io/badge/EMNLP%202025-blue) [![Star](https://img.shields.io/github/stars/hengzzzhou/ReSo.svg?style=social&label=Star)](https://github.com/hengzzzhou/ReSo)
* (2024-11) [BudgetMLAgent: A Cost-Effective LLM Multi-Agent system for Automating Machine Learning Tasks](https://arxiv.org/abs/2411.07464) ![AIMLSystems 2024](https://img.shields.io/badge/AIMLSystems%202024-blue)

<a name="distilling-coordination-into-planning"></a>

#####  Distilling Coordination into Planning

* (2025-11) [SMAGDi: Socratic Multi Agent Interaction Graph Distillation for Efficient High Accuracy Reasoning](https://arxiv.org/abs/2511.05528) ![MTI-LLM @ NeurIPS 2025 Workshop](https://img.shields.io/badge/NeurIPS%202025%20Workshop-blue)
* (2025-06) [Debate, Reflect, and Distill: Multi-Agent Feedback with Tree-Structured Preference Optimization for Efficient Language Model Enhancement](https://arxiv.org/abs/2506.03541) ![ACL 2025 Findings](https://img.shields.io/badge/ACL%202025%20Findings-blue) [![Star](https://img.shields.io/github/stars/zhouxiaofengshelf/D-R.svg?style=social&label=Star)](https://github.com/zhouxiaofengshelf/D-R)
* (2024-02) [MAGDi: Structured Distillation of Multi-Agent Interaction Graphs Improves Reasoning in Smaller Language Models](https://arxiv.org/abs/2402.01620) ![ICML 2024](https://img.shields.io/badge/ICML%202024-blue) [![Star](https://img.shields.io/github/stars/dinobby/MAGDi.svg?style=social&label=Star)](https://github.com/dinobby/MAGDi)

<a name="related-survey"></a>

### 📑Related Surveys

Given that our work mainly focuses on efficiency, which is rooted in effectiveness, we’ve gathered a list of related survey papers to offer a complementary perspective. We hope this will help bring visibility to some valuable surveys that deserve more attention.💡

<a name="memory-survey"></a>

#### Memory Survey

* (2026-10) [Learning to Remember: Advances in Memory Mechanisms for Large Language Models](https://arxiv.org/abs/2610.35089)
* (2026-07) [Dynamic Agent Skills: A Lifecycle Survey and Taxonomy of Evolving Skill Libraries](https://arxiv.org/abs/2607.10113)
* (2026-01) [Survey on AI Memory: Theories, Taxonomies, Evaluations, and Emerging Trends](https://baijia.online/homepage/survey/Survey%20on%20AI%20Memory.pdf) [![Star](https://img.shields.io/github/stars/BAI-LAB/Survey-on-AI-Memory.svg?style=social&label=Star)](https://github.com/BAI-LAB/Survey-on-AI-Memory)
* (2025-12)  [Memory in the Age of AI Agents](https://arxiv.org/abs/2512.13564) [![Star](https://img.shields.io/github/stars/Shichun-Liu/Agent-Memory-Paper-List.svg?style=social&label=Star)](https://github.com/Shichun-Liu/Agent-Memory-Paper-List)
* (2025-05)  [Rethinking Memory in AI: Taxonomy, Operations, Topics, and Future Directions](https://arxiv.org/abs/2505.00675v2) [![Star](https://img.shields.io/github/stars/Elvin-Yiming-Du/Survey_Memory_in_AI.svg?style=social&label=Star)](https://github.com/Elvin-Yiming-Du/Survey_Memory_in_AI)
* (2025-04) [From Human Memory to AI Memory: A Survey on Memory Mechanisms in the Era of LLMs](https://arxiv.org/abs/2504.15965) 
* (2024-04) [A Survey on the Memory Mechanism of Large Language Model based Agents](https://arxiv.org/abs/2404.13501) [![Star](https://img.shields.io/github/stars/nuster1128/LLM_Agent_Memory_Survey.svg?style=social&label=Star)](https://github.com/nuster1128/LLM_Agent_Memory_Survey)

<a name="tool-use-survey"></a>

#### Tool Use Survey

* (2026-10) [The evolution of tool use in LLM agents: from single-tool call to multi-tool orchestration](https://link.springer.com/article/10.1007/s10462-026-11700-9)
* (2026-05) [Tool and Agent Selection for Large Language Model Agents in Production: A Survey](https://doi.org/10.1109/CAI68641.2026.11536377) ![IEEE CAI 2026](https://img.shields.io/badge/IEEE%20CAI%202026-blue)
* (2025-06) [LLM-Based Agents for Tool Learning: A Survey](https://link.springer.com/article/10.1007/s41019-025-00296-9)
* (2024-05) [Tool Learning with Large Language Models: A Survey](https://arxiv.org/abs/2405.17935) [![Star](https://img.shields.io/github/stars/quchangle1/LLM-Tool-Survey.svg?style=social&label=Star)](https://github.com/quchangle1/LLM-Tool-Survey)

<a name="planning-survey"></a>

#### Planning and Reasoning Survey

* (2026-12) [A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement](https://arxiv.org/abs/2612.05702)
* (2026-03) [From Static Templates to Dynamic Runtime Graphs: A Survey of Workflow Optimization for LLM Agents](https://arxiv.org/abs/2603.22386)
* (2026-01) [A Survey of Agentic Reasoning for Large Language Models: Towards Recursively Self-Improving and Collective Agents](https://arxiv.org/abs/2601.12538) ![TMLR](https://img.shields.io/badge/TMLR-blue) [![Star](https://img.shields.io/github/stars/weitianxin/Awesome-Agentic-Reasoning.svg?style=social&label=Star)](https://github.com/weitianxin/Awesome-Agentic-Reasoning)
* (2025-08) [LLM-based Agentic Reasoning Frameworks: A Survey from Methods to Scenarios](https://arxiv.org/abs/2508.17692)
* (2025-02) [PlanGenLLMs: A Modern Survey of LLM Planning Capabilities](https://arxiv.org/abs/2502.11221) ![ACL](https://img.shields.io/badge/ACL%202025-blue)  [![Star](https://img.shields.io/github/stars/wll199566/Awesome-LLM-Planning-Capability.svg?style=social&label=Star)](https://github.com/wll199566/Awesome-LLM-Planning-Capability)
* (2024-02) [Understanding the planning of LLM agents: A survey](https://arxiv.org/abs/2402.02716)


## 📌Citation

If you find this survey useful, please cite:
```bibtex
@misc{yang2026efficientagentsmemorytool,
      title={Toward Efficient Agents: Memory, Tool learning, and Planning}, 
      author={Xiaofang Yang and Lijun Li and Heng Zhou and Tong Zhu and Xiaoye Qu and Yuchen Fan and Qianshan Wei and Rui Ye and Li Kang and Yiran Qin and Zhiqiang Kou and Daizong Liu and Qi Li and Ning Ding and Siheng Chen and Jing Shao},
      year={2026},
      eprint={2601.14192},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2601.14192}, 
}
```

