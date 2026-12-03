# LFUSE (ICASSP 2027 #17003) Rebuttal 实验架构与 Codex 逐步执行指令书 (AD)

> **文档用途**：直接交付服务器端 Codex Agent 逐步执行。本文档定义了 ICASSP 2027 审稿回复（400 词硬上限，提交对象为 Area Chair / Meta-reviewer）所需的全部补充实验架构、数据防泄漏红线、统计检验口径与自动化汇总规范。
> **当前审稿局势**：`1D97` (Marginal Accept) / `9D40` (Borderline，核心摇摆票) / `7164` (Marginal Accept)。核心目标是用 **5 组高密度控制变量实验（4 组 CPU + 1 组单卡 GPU）** 正面击穿 `9D40` 与 `7164` 的全部重合质疑，为 AC 提供无可争议的录用依据。

---

## 1. 给 Codex 的全局工程铁律（Global Guardrails）

Codex 在执行任何代码前必须严格遵守以下 6 条约束：

1. **只读隔离原则（Zero-Mutation）**：严禁修改、覆盖或删除原仓库中已有的脚本、特征缓存（`*.pkl` / `*.parquet` / `*.npy`）、FAISS/BM25 索引或论文原表结果。所有新增代码、模型权重、日志与结果必须严格隔离在新建目录 `rebuttal_exp/` 下。
2. **口径 100% 对齐原则（Strict Parity）**：所有新实验必须复用投稿版原仓库的检索候选集与基础特征定义，禁止中途修改分词器、BM25 参数（$k_1=1.5, b=0.75$）或截断规则（Medical 64 tokens），确保新旧实验结果完全可比。
3. **强制前置复现（Reproduce Before Extend）**：必须先完成 `Exp 0` 并验证能够复现论文 Table 1/2/3 的锚点数字（误差容忍 $\le 0.002$）；若复现偏差超过阈值或找不到缓存路径，立即停止并输出诊断报告，禁止凭空猜想特征列名。
4. **统一统计检验协议**：所有 GBDT / LambdaMART 模型均跑 **5 个固定随机种子** `[42, 43, 44, 45, 46]` 取均值与范围；所有方法两两对比均输出 **2,000 次 paired bootstrap 95% 置信区间** 及 **10,000 次 paired random-sign permutation test 双侧 $p$ 值**，且每个实验必须保存逐条查询得分 `per_query_metrics.parquet` 供跨实验配对检验。
5. **禁止静默调用外部付费 API**：若本地缺少某些音频/文本缓存（例如英文语音转写），将其标记为 `SKIPPED_MISSING_CACHE` 并继续后续实验，切勿自动调用外部 TTS/ASR/LLM 付费接口。
6. **分阶段 Checkpoint 汇报**：严格按 `Stage 0 (Exp 0) → Stage 1 (Exp 1–4, CPU) → Stage 2 (Exp 5, GPU) → Stage 3 (Exp 6 汇总)` 顺序推进；每完成一个实验，写入 `rebuttal_exp/<exp_dir>/done.flag` 与 `summary.md` 后再进入下一阶段。

---

## 2. 审稿质疑与实验追踪矩阵（Traceability Matrix）

| 实验编号 | 优先级 & 算力 | 精准狙击审稿点 | 核心科学论点（面向 AC 裁决） |
| --- | --- | --- | --- |
| **Exp 0** | P0｜CPU (15 min) | 全流程防翻车 | 盘点仓库路径与 29 维特征真实列名，100% 复现 Table 1/2/3 锚点，冻结评测基线。 |
| **Exp 1** | **P0 必做｜CPU (30 min)** | `9D40` W1/W2<br><br>`7164` #1/#2 | 对比 `Score+Rank-only GBDT/LambdaMART` 与完整 `LFUSE`；做 `特征 × 噪声训练` 2×3 因子交互检验 + **10k 同总量（6k clean + 4k ASR）** 控制组，证明增益非传统 LTR 或单纯加数据量。 |
| **Exp 2** | **P0 必做｜CPU/轻GPU (30 min)** | `9D40` W1<br><br>`7164` #1 | 对比无 LLM 查询级动态加权 `QuDAR-confidence` (ACL 2026) 与 `QDAP-S` (MAKE 2026)，并计算 **Oracle per-query $\alpha^*(q)$ 帕累托支配上限**，量化 LFUSE 打破线性标量混合天花板的挽回率。 |
| **Exp 3** | **P0 必做｜CPU (20 min)** | `7164` #2<br><br>`9D40` W3<br><br>`1D97` #2 | (A) **500 / 1k / 2k / 5k / 10k 样本效率曲线**，证明在与 Convex 完全相同的 **2k** 预算下已显著领先；(B) 若仓库已有英文 `en_spoken` 4 SNR 转写，补齐双语语音鲁棒性。 |
| **Exp 4** | **P1 强推｜CPU (20 min)** | `9D40` W3<br><br>`7164` #3 | 修复 Table 3 叙事断层：诊断 `0-shot LFUSE-LR (0.126)` 崩盘根因，在 **photo-disjoint** 与 **class-disjoint (43 类)** 严格 5 折 CV 下验证域内适配 LFUSE 全面恢复并解决 T2 退化。 |
| **Exp 5** | **P1 强推｜单卡 GPU (1–2 h)** | `7164` #2<br><br>`1D97` #1 | 同 **10k** 电商查询微调 `bge-small-zh-v1.5` 并重编码 1M 商品库，在 Clean + ASR 4 SNR 上证明 LFUSE 与微调双塔**正交互补**，且在 ASR 噪声下免去重刷百万级向量索引。 |
| **Exp 6** | P2 汇总｜CPU (5 min) | 400 词成稿 | 自动汇总全部实验指标、显著性 $p$ 值与异常告警，输出 `FINAL_REBUTTAL_REPORT.md` 与 400 词填空模板。 |

---

## 3. 目录架构与公共评测契约

Codex 需首先建立以下目录结构：

```text
rebuttal_exp/
├── common_eval.py                 # 统一指标计算、Bootstrap CI、Permutation Test、结果读写
├── 00_audit_and_repro.py          # Exp 0: 仓库审计与原表复现
├── 01_ltr_baselines_and_2x3.py    # Exp 1: Score+Rank LTR (GBDT/LambdaMART) 与 2x3 噪声交互
├── 02_query_adaptive_pareto.py    # Exp 2: QuDAR-conf、QDAP-S 与 Oracle-alpha 帕累托突破分析
├── 03_sample_eff_and_en_asr.py    # Exp 3: 数据效率曲线 + 英文 en_spoken 4 SNR
├── 04_image_grounded_adapt.py     # Exp 4: Table 3 图文场景 0-shot 诊断 + 5折域内适配
├── 05_finetune_bge_small.py       # Exp 5: 10k 微调 bge-small-zh-v1.5 + 1M 重索引 + LFUSE 叠加
├── 06_aggregate_report.py         # Exp 6: 汇总所有结果并生成 FINAL_REBUTTAL_REPORT.md
└── outputs/
    ├── exp00_audit/
    ├── exp01_ltr/
    ├── exp02_qadaptive/
    ├── exp03_efficiency/
    ├── exp04_multimodal/
    ├── exp05_ft_bge/
    └── FINAL_REBUTTAL_REPORT.md
```

### `common_eval.py` 强制接口规范

* `compute_mrr_at_k(ranked_doc_ids, rel_set, k=10)`：返回 $1 / \text{rank}$ （若首个相关文档在 Top-10 内）否则 0；单正例（Multi-CPR）与多正例（ESCI Exact）均取排名最靠前的相关文档。
* `compute_recall_at_k(ranked_doc_ids, rel_set, k=10)`：与原仓库 ESCI / Multi-CPR 评测口径严格保持一致（必须在 `Exp 0` 中核对原仓库 `Recall@10` 在多正例 ESCI 上是 `Hit@10` 还是标准 `Recall@10` 并记录在 manifest 中）。
* `compute_hit_at_1(ranked_doc_ids, rel_set)`：用于 Table 3 图文任务。
* `paired_bootstrap_ci(scores_a, scores_b, n_resamples=2000, seed=42)`：返回 `(mean_diff, ci_low, ci_high)`，计算 `A - B` 的 95% 百分位区间。
* `paired_permutation_test(scores_a, scores_b, n_samples=10000, seed=42)`：执行 10,000 次按查询随机翻转符号的双侧配对置换检验，返回精确 $p$ 值。
* `save_per_query(path, qids, metric_dict)`：以 Parquet/JSON 落盘每条查询的 MRR@10 / R@10 / Hit@1，确保任意新基线均可与原模型精确配对检验。

---

## 4. 分阶段实验详细执行规范

### Stage 0 / Exp 0：仓库审计与锚点复现 (`00_audit_and_repro.py`)

**执行任务**：

1. 扫描当前仓库所有脚本、配置文件、特征缓存（如 `feat_*.pkl`）、原始检索结果（BM25/Dense Top-50）、多模态数据与 `benchmarks/` 目录。
2. 核对并打印 29 维特征的精确列名，按论文 §3 定义自动映射并校验三大特征子集数量是否严格满足 **`R(10) + L(6) + Q(13) = 29`**：

* **`R`（Score+Rank 检索特征，10 维）**：`bm25_hit`, `dense_hit`, `bm25_rr` ($1/(60+r)$), `dense_rr`, `bm25_std`, `dense_std`, `bm25_minmax`, `dense_minmax`, `dense_sim`, `joint_hit`。
* **`L`（字符/拼音交互特征，6 维）**：`rapidfuzz_partial`, `rapidfuzz_tokenset`, `char_jaccard`, `pinyin_jaccard`, `len_ratio`, `substr_match`。
* **`Q`（查询级统计特征，13 维）**：`q_len`, `has_digit`, `has_latin`, `bm25_top1`, `dense_top1`, `bm25_gap12`, `dense_gap12`, `bm25_entropy10`, `dense_entropy10`, `top10_overlap`, `mean_idf`, `max_idf`, `oov_rate`（实际列名以仓库为准，如有差异或存在冗余列如 `de_mm == de_sim`，如实记录在 manifest 中，**不修改原特征**）。

3. 检查本地是否存在英文语音转写缓存（如 `benchmarks/en_spoken/`）、Multi-CPR 10k 训练集原始查询与 `bge-small-zh-v1.5` 权重/1M 语料路径，以及可用 GPU 型号与显存。
4. 运行复现校验，核对以下论文原表锚点（MRR@10 / Hit@1）：
   * **Table 1（Clean）**：E-commerce Convex `0.306` / LFUSE-GBDT `0.337` (5-seed `0.335–0.338`)；Video Convex `0.306` / LFUSE-GBDT `0.321`；Medical Convex `0.308` / LFUSE-GBDT `0.332`；ESCI Convex `0.502` / LFUSE-LR `0.514` / LFUSE-GBDT `0.504`。
   * **Table 2（Spoken E-commerce，clean/20/10/0 dB）**：Convex `0.167/0.162/0.157/0.123`；LFUSE-clean `0.180/0.178/0.173/0.137`；LFUSE-ASR `0.185/0.186/0.179/0.144`。
   * **Table 3（Image-grounded Hit@1，T1/T2/T3）**：VLM+speech BM25 `0.505/0.375/0.848`；Convex `0.418/0.383/0.864`；0-shot LFuse-LR `0.126/0.083/0.328`。
5. **输出与验收**：生成 `outputs/exp00_audit/00_audit_manifest.json` 与 `summary.md`。若核心锚点偏差 `> 0.002`，立刻暂停并报告差异原因。

---

### Stage 1 / Exp 1：标准 LTR 基线与 2×3 噪声交互拆解 (`01_ltr_baselines_and_2x3.py`)

**目标**：彻底回应 `9D40` W1/W2 与 `7164` #1/#2（*“是否只是传统 Score+Rank LTR + 常规数据增强？是否靠 14k 比 10k 多用数据赢的？”*）。

**模型配置**（均跑 5 个种子）：

* **GBDT (`binary`)**：与原论文一致（300 棵树，`class_weight='balanced'`，沿用原仓库 LightGBM 超参）。
* **LambdaMART (`lambdarank`)**：LightGBM `objective='lambdarank'`，`metric='ndcg'`，`ndcg_eval_at=[10]`，按 `query_id` 分组传入 `group`（正例标签=1，负例=0），树数与学习率同 GBDT；同时保存验证集调优版本（如有必要）。

**子实验 1A — 全域特征分层消融（Clean）**：

* 数据集：`Multi-CPR E-commerce`、`Video`、`Medical`、`Amazon ESCI (en)`。
* 对比矩阵（共 6 组学习型模型 vs. `Convex`）：
  1. `RankScore-GBDT`（仅 `R` 10 维）
  2. `RankScore-LambdaMART`（仅 `R` 10 维）
  3. `R+L-GBDT`（16 维，无 Query 特征）
  4. `Full-LFUSE-GBDT`（29 维，对应原表）
  5. `Full-LFUSE-LambdaMART`（29 维；**重点检查 ESCI 多正例场景下是否显著超越 Convex `0.502`**）
  6. `RankScore-LR` vs `Full-LFUSE-LR`（可选补充）
* 检验：汇报相对 `Convex` 与相对 `RankScore-GBDT / RankScore-LambdaMART` 的 $\Delta$、95% CI 和 $p$ 值。

**子实验 1B — 特征 × 噪声训练 2×3 因子实验（Spoken E-commerce 4 SNR + Clean）**：

* 特征组：`R-only (10d)` vs. `Full-LFUSE (29d)`（同时跑 GBDT 与 LambdaMART）。
* 训练集组合（4 组，重点补齐 **10k 同总量控制组**）：
  1. `Clean-10k`（原版 10,000 条干净查询）
  2. `NoiseAware-10k`（30% 同音替换/删字扰动，总量 10,000）
  3. `ASR-Aware-10k-Matched`（**新增公平控制组**：6,000 条随机 clean 查询 + 4,000 条 ASR 转写 = **严格 10,000 条总查询**，与 `Clean-10k` 完全同数据量）
  4. `ASR-Aware-14k`（原版 10,000 条 clean + 4,000 条 ASR 转写）

* **核心交互统计量**：在每个 SNR（clean / 20 / 10 / 0 dB）上计算交互增益：

$$\Delta_{\text{inter}} = \big(\text{MRR}(\text{Full}_{\text{ASR}}) - \text{MRR}(\text{Full}_{\text{Clean}})\big) - \big(\text{MRR}(\text{R}_{\text{ASR}}) - \text{MRR}(\text{R}_{\text{Clean}})\big)$$

并对 $\Delta_{\text{inter}}$ 执行 10,000 次 paired permutation test，同时检验 `Full(ASR-10k-Matched)` vs `R-only(ASR-10k-Matched)` 的 $p$ 值。

---

### Stage 1 / Exp 2：查询级动态加权对照与帕累托支配突破 (`02_query_adaptive_pareto.py`)

**目标**：正面回应 `7164` #1 与 `9D40` W1（点名对比 **MAKE 2026 QDAP** 与 **ACL 2026 QuDAR-confidence**，并从理论上证明候选级融合超越一切查询级单标量加权）。

**评估场景**：`Multi-CPR E-commerce (Clean)` + `Spoken E-commerce (clean / 20 / 10 / 0 dB)`（有余力加跑 Video/Medical Clean）。

**实现 4 个对照组**：

1. **`QuDAR-confidence` (2-list, LLM-free)**：
   * 对每条查询的 BM25 和 Dense Min-Max 标准化列表，计算 Top-1 与 Top-2 的置信分差 $m_i = \max(\tilde{s}_{i,1} - \tilde{s}_{i,2}, 0), i \in \{\text{bm}, \text{de}\}$。
   * 使用温度控制 Softmax 计算两路权重：$w_i = \frac{\exp((m_i + \epsilon)/\tau)}{\sum_j \exp((m_j + \epsilon)/\tau)}$（$\epsilon=10^{-6}$），融合得分 $s = w_{\text{bm}}\tilde{s}_{\text{bm}} + w_{\text{de}}\tilde{s}_{\text{de}}$。
   * 在与 Convex 相同的 **2,000 条验证查询**上网格搜索最优温度 $\tau \in \{0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0\}$。

2. **`QDAP-S` (Posokhov et al., MAKE 2026 复现)**：
   * 输入：冻结的 `bge-small-zh-v1.5` 查询向量（384 维）。
   * 架构：轻量 Adapter（Linear 384→256 + ReLU + Dropout 0.1 + Linear 256→101）→ 可学习 1D 卷积平滑层（`Conv1d(1, 1, kernel_size=7, padding=3)`）→ `Softmax` 输出 101 档离散权重 $\alpha \in \{0.00, 0.01, \dots, 1.00\}$ 的概率分布，推理时取期望 $\hat{\alpha}(q) = \sum_{k=0}^{100} p_k \cdot (k/100)$ 或 argmax 融合 $s = \hat{\alpha}\tilde{s}_{\text{de}} + (1-\hat{\alpha})\tilde{s}_{\text{bm}}$。
   * 训练标签与损失：对每条训练查询计算 101 档 $\alpha$ 对应的实际 MRR@10 向量 $r(q) \in \mathbb{R}^{101}$，采用软标签分布 $\text{softmax}(r(q)/T)$ 的 KL 散度或直接优化期望 MRR 损失 $-\sum_k p_k r_k(q)$（记录两者表现取较优者作为最强基线）。使用**与 LFUSE 完全相同的 10k Clean** 以及 **10k/14k ASR-aware** 训练集分别训练 5 个种子。
   * 补充消融 `QDAP-Q13`：将输入换为论文的 13 维 Query 统计特征训练同样的 $\alpha(q)$ 预测器，用于直接对比“Query 特征预测标量 $\alpha$”与“候选级交叉证据融合”。

3. **`Oracle per-query` $\alpha^*(q)$（线性单标量融合理论天花板）**：
   * 在测试集上逐条查询遍历 $\alpha \in \{0.00, 0.01, \dots, 1.00\}$，取使该条查询 MRR@10 最大的上帝视角权重 $\alpha^*(q)$，记录 `Oracle-Alpha` 的 MRR@10。

4. **帕累托支配分析（Pareto Dominance Ceiling Diagnostics）**：
   * 针对测试集中所有进入候选并集（$d^* \in U(q)$）的查询，判定 $d^*$ 是否被任意错误文档 $d' \in U(q) \setminus \{d^*\}$ **帕累托支配**：

$$\tilde{s}_{\text{bm}}(d') \ge \tilde{s}_{\text{bm}}(d^*) \quad \text{且} \quad \tilde{s}_{\text{de}}(d') \ge \tilde{s}_{\text{de}}(d^*) \quad (\text{至少一个严格大于})$$

   * 统计并输出：
     * (a) 被帕累托支配的查询数与占比（Clean & 4 SNR）——数学上任何 $\alpha \in [0,1]$ 线性融合都**绝对不可能**将这些查询排至 Rank 1；
     * (b) **LFUSE 帕累托挽回率**：在这些被支配查询中，LFUSE 成功将 $d^*$ 排到 **Rank 1** 的数量/比例，以及 **LFUSE 严格超过 Oracle-$\alpha^*(q)$** 的查询占比；
     * (c) 导出 3–5 个典型的 ASR 同音错字挽回案例（展示查询、目标标题、错误干扰标题、两路排名及 LFUSE 排名）。

---

### Stage 1 / Exp 3：监督样本效率曲线与英文语音鲁棒性 (`03_sample_eff_and_en_asr.py`)

**目标**：消除 `7164` #2 对“10k 监督数据对比 2k Convex 不公平”的顾虑，并借本地已有英文语音数据回应 `9D40` W3 与 `1D97` #2。

**Part A — 样本效率曲线（Multi-CPR E-commerce 必做；Video & Medical 如耗时 <10 min 一并跑完）**：

* 训练查询规模：$N \in \{500, 1000, 2000, 5000, 10000\}$（每个 $N$ 跑 5 个随机子采样种子）。
* **关键对齐**：$N = 2000$ 必须额外跑一组**严格使用原论文 Convex 调参所用的同一批 2,000 条查询**，直接汇报 `LFUSE-GBDT (2k)` vs `Convex (2k)` 的 MRR@10、95% CI 和 $p$ 值。

**Part B — 英文 `en_spoken` 4 SNR 评测（条件触发）**：

* 若 `Exp 0` 确认仓库中已存在英文 ESCI 的 4 档 SNR（clean / 20 / 10 / 0 dB）ASR 转写文件：
  * 复用 ESCI 的 BM25 + `bge-small-en-v1.5` 管道，评测 `BM25`、`Dense`、`RRF`、`Convex`、`LFUSE-LR (clean)`、`LFUSE-GBDT (clean)`、`LFUSE-LambdaMART (clean)`（若同时存在英文训练转写，再加 `LFUSE-ASR`）。
  * 输出 4 档 SNR 下的 MRR@10、R@10 及 vs Convex/RRF 的 $p$ 值。
* 若本地无现成英文转写缓存，写入 `"en_spoken_status": "SKIPPED_MISSING_CACHE"`，不调用外部 API。

---

### Stage 1 / Exp 4：Image-Grounded（Table 3）域内适配闭环 (`04_image_grounded_adapt.py`)

**目标**：彻底扭转 `9D40` W3 与 `7164` #3 对表 3“LFUSE 崩成 0.126，仅证明 VLM 认识菠萝”的负面观感。

**数据范围**：4,123 张按类别分层抽取的智能手机照片、9,261 条合成语音（T1 纯指代、T2 指代+粗类词、T3 完整商品名），覆盖 43 个粗类。

**实验分组**：

1. **Zero-shot 崩盘归因诊断**：
   * 复现 `0-shot LFUSE-LR`（锚点 `0.126 / 0.083 / 0.328`）。
   * 新增 `0-shot LFUSE-GBDT`（同一套 Multi-CPR 电商模型直接零样本迁移，检验树模型是否比带乘积项的 LR 抗 OOD 外推崩溃）。
   * 新增 `0-shot LFUSE-LR/GBDT (no-len/OOV)`（零样本推理前将长度比、查询长度、IDF/OOV 特征消融或重标定，验证分布偏移源头）。

2. **域内适配 LFUSE（双层防泄漏 5 折交叉验证）**：
   * **协议 A — `Photo-Disjoint 5-Fold CV`**：严格使用 `GroupKFold(n_splits=5)` 按 `photo_id` 划分，确保同一张照片对应的 T1/T2/T3 语音绝不跨训练/验证集。
   * **协议 B — `Class-Disjoint 5-Fold CV`（最严苛零泄露检验）**：严格按 **43 个粗类**做 `GroupKFold(n_splits=5)`，确保验证集中的所有商品类别在训练融合器时**完全未见过**，彻底杜绝树模型“背诵高频 SKU 标题或类名”的质疑。
   * 训练模型：`In-domain LFUSE-GBDT`、`In-domain LFUSE-LambdaMART`、`In-domain LFUSE-LR`（在 VLM+speech 的 BM25+Dense 候选并集上训练，5 折 OOF 汇总 9,261 条全量预测）。

3. **重点观测与检验**：
   * 汇报 T1、T2、T3 及 Overall 的 **Hit@1** 与 **MRR@10**。
   * 重点做 paired permutation test：对比 `In-domain LFUSE` vs. `VLM+speech BM25` (`0.505 / 0.375 / 0.848`) 和 `VLM+speech Convex` (`0.418 / 0.383 / 0.864`)，**核心关注是否修复了 T2 (+cat.) 上静态排序的暴跌（从 `0.375/0.383` 拉升）**。
   * 若仓库中存在原稿提到的“stratified sample under human audit”人工审计标注文件，顺手统计并汇报人工核验一致率。

---

### Stage 2 / Exp 5：同 10k 数据微调 `bge-small-zh-v1.5` 与正交互补验证 (`05_finetune_bge_small.py`)

**目标**：正面回应 `7164` #2（点名要求对比 10k 微调 `bge-small`）与 `1D97` #1（冻结小编码器局限），验证 **LFUSE 与微调双塔正交互补 + ASR 噪声下免重索引优势**。

**执行规范（单卡 GPU）**：

1. **数据准备（100% 公平对齐）**：
   * 仅使用与 LFUSE 完全相同的 **10,000 条 Multi-CPR E-commerce Clean 训练查询**及其对应正例文档。
   * 负样本构造：每条查询配 **in-batch negatives + 1~3 个 BM25 Top-50 难负例（排除正例）**。

2. **微调 `BAAI/bge-small-zh-v1.5`**：
   * 损失函数：InfoNCE / MultipleNegativesRankingLoss（余弦相似度，温度 $\tau = 0.05$ 或 $0.02$，遵循 BGE 默认微调设定，开启 L2 归一化）。
   * 超参建议：`lr=2e-5`（cosine schedule，10% warmup），`epochs=3`，有效 `batch_size=64`（可梯度累积），`max_seq_length=64`（电商短标题），`bf16/fp16`。
   * **强校验**：如果 3 epoch 验证集过拟合，保存按 2k 开发子集（注意绝不用 1,000 条官方 dev 测试集做 early stopping！）选出的最佳 checkpoint。
   * **精确计时**：分别记录 **(1) GPU 微调耗时** 与 **(2) 重新编码 1,000,000 条电商商品标题并构建索引的耗时**（单位：分钟），同时记录 GPU 型号。

3. **重检索与融合评测**：
   * 使用 `FT-bge-small` 对 1M 电商文档库重编码，并提取以下集合的 Top-50 Dense 候选（复用原 BM25 Top-50，组成新并集 $U_{\text{FT}}(q)$）：
     * 10,000 条 Clean 训练查询（用于训练叠加在 `FT-bge` 上的 LFUSE）
     * 4,000 条 ASR 训练查询（用于训练 `ASR-aware LFUSE`）
     * 1,000 条 Clean Dev 查询 + 4×1,000 条 Spoken E-commerce（clean / 20 / 10 / 0 dB）Dev 查询
   * 在 Clean 和 Spoken 4 SNR 上完整对比 6 个系统（全做 10,000 次 paired permutation test）：
     1. `Frozen-bge + LFUSE`（原论文基线参照）
     2. `FT-bge-small`（单路微调双塔）
     3. `RRF(BM25, FT-bge-small)`
     4. `Convex(BM25, FT-bge-small)`（在 2k 训练查询上重新调优 $\alpha$）
     5. `LFUSE-clean(BM25, FT-bge-small)`（CPU 训练，记录耗时）
     6. `LFUSE-ASR(BM25, FT-bge-small)`（CPU 训练，分别跑 14k 与 10k-matched，记录耗时）

4. **核心验证点**：
   * `LFUSE(BM25, FT-bge)` 是否显著优于 `FT-bge` 单路及 `Convex(BM25, FT-bge)`（验证与微调双塔正交互补，呼应原稿 `qwen3.7-text-embedding` 从 `0.379 → 0.395` 的结论）；
   * 在 ASR 噪声（尤其 10 dB / 0 dB）下，`LFUSE-ASR(BM25, FT-bge)` 相对 `FT-bge` 和 `Convex(BM25, FT-bge)` 的增益，以及“无需 GPU 重训和重刷 1M 向量库”的部署时间对比。

---

### Stage 3 / Exp 6：自动化汇总与 Rebuttal 槽位映射 (`06_aggregate_report.py`)

跑完 Exp 0–5 后，执行汇总脚本生成 `rebuttal_exp/outputs/FINAL_REBUTTAL_REPORT.md`，必须包含以下 6 张标准 Markdown 表及自动异常检查：

1. **Table A（Exp 1A & 1B）**：Multi-CPR 三域 + ESCI + Spoken 4 SNR 上 `Convex` vs `RankScore-GBDT` vs `RankScore-LambdaMART` vs `Full-LFUSE-GBDT` vs `Full-LFUSE-LambdaMART`（含 `10k-matched ASR` 与交互项 $\Delta_{\text{inter}}$ 及 $p$ 值）。
2. **Table B（Exp 2）**：E-commerce Clean & Spoken 4 SNR 上 `Convex` vs `QuDAR-conf` vs `QDAP-S` vs `QDAP-Q13` vs `Oracle-Alpha` vs `LFUSE`，附帕累托支配样本占比、LFUSE 挽回至 Rank-1 比例及案例。
3. **Table C（Exp 3）**：样本效率表（500 / 1k / **2k 同预算** / 5k / 10k）+ 英文 `en_spoken` 4 SNR 表（若存在缓存）。
4. **Table D（Exp 4）**：Table 3 图文场景 `0-shot LR` / `0-shot GBDT` / `Photo-Disjoint 5-fold LFUSE` / `Class-Disjoint 5-fold LFUSE` vs `BM25` & `Convex`（T1 / T2 / T3 / Overall Hit@1 与 $p$ 值）。
5. **Table E（Exp 5）**：`FT-bge-small` 单路 vs `Convex(BM25+FT-bge)` vs `LFUSE-clean/ASR(BM25+FT-bge)` 在 Clean + 4 SNR 下的 MRR@10、$p$ 值及耗时对照（GPU 训练+1M 重索引 vs CPU 融合训练）。
6. **异常自检日志（Sanity Flags）**：自动标注任何未达统计显著（$p \ge 0.05$）、样本量缺失或潜在过拟合项，便于后续编写双轨话术（诚实界定边界，绝不夸大）。

---

## 5. 可选加分项（仅在 Exp 0–5 提前完成且有富余算力时执行）

* **Exp 5B（Cross-ASR 泛化测试，仅当本地保留音频 wav 文件且有 Whisper-large-v3 时）**：用 `Whisper-large-v3` 转写 1,000 条 Spoken E-commerce 测试音频，直接评测原版在 `qwen3-asr-flash` 上训练的 `ASR-aware LFUSE`，顺带回应 `1D97` 对单一 ASR 系统的担忧。
* **Camera-Ready 参考文献清理清单（非代码，供写作引用）**：回应 `9D40` 关于部分文献相关性有限的意见，计划在修改稿中删减 `[15]`（生物医学实体链接）、`[23]`（TTMR++ 音乐检索）、`[24]`（Audiocards 音效元数据），腾出空间引用 Posokhov et al. (*MAKE* 2026, QDAP) 与新增基线分析，同时严格遵守 ICASSP 4 页正文 + 1 页文献限制。

---

## 6. 给服务器 Codex 的启动操作指令（Step-by-Step Kickoff）

将本 AD 文档保存在服务器项目根目录 `rebuttal_exp/REBUTTAL_AD.md` 后，按以下四步发给 Codex 逐步推进：

* **Step 1（审计与基线冻结）**：
> 请阅读 `rebuttal_exp/REBUTTAL_AD.md`，严格遵守第 1 节所有只读隔离和统计口径铁律。首先实现 `rebuttal_exp/common_eval.py` 和 `rebuttal_exp/00_audit_and_repro.py` 并运行，输出 `00_audit_manifest.json` 和锚点复现结果后暂停向我汇报，确认无偏差再跑后续实验。

* **Step 2（纯 CPU 核心三联 Exp 1 + 2 + 3）**：
> `Exp 0` 复现已确认无误。请依次实现并运行 `01_ltr_baselines_and_2x3.py`、`02_query_adaptive_pareto.py` 和 `03_sample_eff_and_en_asr.py`。所有结果按 5-seed + 10,000 次 paired permutation test 输出到 `rebuttal_exp/outputs/`。完成后把三个 `summary.md` 的核心表格汇报给我。

* **Step 3（多模态闭环 Exp 4 + GPU 微调 Exp 5）**：
> 请运行 `04_image_grounded_adapt.py`（严格执行 Photo-disjoint 与 Class-disjoint 两组 5 折 CV），同时启动 GPU 任务 `05_finetune_bge_small.py`（记录训练与 1M 重索引耗时，严禁使用测试集做早停）。

* **Step 4（全量汇总）**：
> 请运行 `06_aggregate_report.py` 生成 `rebuttal_exp/outputs/FINAL_REBUTTAL_REPORT.md`，检查所有 `p` 值、95% CI 与 `Sanity Flags` 后输出完整报告。

等你跑完 Step 2 或 Step 4，直接把 `FINAL_REBUTTAL_REPORT.md` 贴回来，我按 385–395 词的黄金长度为你生成最终可直接提交给 ICASSP AC 的终版 Rebuttal。
