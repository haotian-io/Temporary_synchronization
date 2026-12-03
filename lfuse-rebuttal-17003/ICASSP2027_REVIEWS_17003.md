# ICASSP 2027 Paper Reviews

**Paper Number:** 17003

**Paper Title:** LFUSE: LEARNED EVIDENCE FUSION FOR NOISY SPOKEN AND IMAGE-GROUNDED PRODUCT SEARCH

---

## Reviewer 1D97

**Is the work within the scope of the conference and relevant to ICASSP 2027?**

Clearly within scope

**Is the manuscript technically correct?**

Some minor concerns that should be easily corrected without altering the contribution or conclusions

**Is the technical contribution novel?**

Substantial novelty, with clearly identifiable new methods/concepts

**Is the level of experimental validation sufficient?**

Limited but convincing

**Is the technical contribution significant?**

Substantial contribution, with a clear potential for impact

**Are the references appropriate, without any significant omissions?**

A largely complete list of references with only minor omissions that would not affect the novelty of the submission

**Are there any references that do not appear to be relevant?**

All references are directly relevant to the contribution of the manuscript

**Is the manuscript properly structured and clearly written?**

Well-structured and clearly written with no issues of exposition

**Overall evaluation**

Marginal accept

### Comments to the Author(s)

The paper introduces LFUSE (Learned Evidence Fusion), a highly efficient model designed to tackle noisy text, voice, and image-grounded queries in e-commerce search. By combining sparse and dense retrieval with noise-aware training and visual-language models, LFUSE achieves LLM-level accuracy with 80 to 100 times lower latency. To support future research, the authors also open-sourced new bilingual voice and image-grounded query benchmarks. I have some concerns for this paper:

1. LFUSE combines sparse and dense retrieval with noise-aware training to achieve LLM-level accuracy at 80–100x lower latency, though it currently relies on small, non-fine-tuned encoders.
2. The model integrates visual-language models to resolve complex image-grounded voice queries, but evaluations are restricted to simple single-item photos, synthetic voice data, and clean English audio rather than real-world noisy environments.
3. The authors open-sourced valuable new bilingual voice and multimodal benchmarks, despite some experimental validations still depending on small, auto-labeled private datasets.

---

## Reviewer 9D40

**Is the work within the scope of the conference and relevant to ICASSP 2027?**

Clearly within scope

**Is the manuscript technically correct?**

Some minor concerns that should be easily corrected without altering the contribution or conclusions

**Is the technical contribution novel?**

Limited novelty, not clearly differentiated from existing methods/concepts

**Is the level of experimental validation sufficient?**

Limited but convincing

**Is the technical contribution significant?**

Moderate contribution, with the possibility of an impact on the field

**Are the references appropriate, without any significant omissions?**

A largely complete list of references with only minor omissions that would not affect the novelty of the submission

**Are there any references that do not appear to be relevant?**

Some of the references are of limited relevance

**Is the manuscript properly structured and clearly written?**

Some minor structural, language, or other issues of exposition that would be easily rectified

**Overall evaluation**

Borderline

### Comments to the Author(s)

**Paper Summary**

This paper proposes LFUSE, a learned fusion framework for noisy spoken and image-grounded product retrieval. It combines BM25 and dense retrieval candidates using a lightweight learning-to-rank model with retrieval scores, ranks, lexical and pinyin similarity, and query-level agreement features. Noise-aware training is introduced to improve robustness against character corruption and ASR errors. Experiments across Chinese and English retrieval benchmarks demonstrate improvements over static fusion methods, with performance comparable to LLM-based adaptive fusion at substantially lower inference latency. The paper also evaluates an image-grounded retrieval extension using VLM-generated descriptions.

**Strengths**

1. Practically relevant problem. The paper addresses retrieval robustness under noisy spoken queries, particularly ASR errors and Chinese homophone substitutions, which are meaningful challenges in real-world product search.
2. Effective and efficient fusion. LFUSE consistently improves over static fusion baselines on the three Chinese retrieval benchmarks and achieves competitive performance against LLM-based adaptive fusion without requiring additional LLM calls during fusion.
3. Comprehensive experimental evaluation. The paper evaluates multiple retrieval domains, synthetic character corruption, ASR noise at different SNR levels, and image-grounded queries. Statistical significance tests and component ablations further support the empirical findings.

**Weaknesses**

1. Limited methodological novelty. The proposed framework largely follows conventional feature-based learning-to-rank approaches, combining retrieval scores, ranks, lexical similarity, and query-level statistics through standard GBDT or logistic regression models. Pinyin-aware features and noise-augmented training provide task-specific adaptations, but the paper does not establish a sufficiently distinct fusion mechanism beyond existing learning-to-rank techniques.
2. Insufficient comparison with conventional learning-to-rank baselines. The main comparisons focus on static fusion and LLM-based adaptive fusion methods. However, a standard learning-to-rank baseline using retrieval scores and ranks would provide a more direct assessment of whether the proposed feature design offers meaningful improvements beyond established supervised reranking approaches.
3. Limited evidence for the generalizability of the proposed fusion strategy. The improvements are most pronounced on Chinese retrieval benchmarks, while the method provides no statistically significant advantage over convex fusion on the English benchmark and does not consistently outperform static fusion in zero-shot transfer. Moreover, the image-grounded experiments do not demonstrate an advantage for LFUSE itself. These findings limit the evidence that the learned fusion strategy generalizes beyond its primary evaluation setting.

---

## Reviewer 7164

**Is the work within the scope of the conference and relevant to ICASSP 2027?**

Clearly within scope

**Is the manuscript technically correct?**

Some minor concerns that should be easily corrected without altering the contribution or conclusions

**Is the technical contribution novel?**

Moderate novelty, with clear extensions of existing methods/concepts

**Is the level of experimental validation sufficient?**

Limited but convincing

**Is the technical contribution significant?**

Moderate contribution, with the possibility of an impact on the field

**Are the references appropriate, without any significant omissions?**

A largely complete list of references with only minor omissions that would not affect the novelty of the submission

**Are there any references that do not appear to be relevant?**

All references are directly relevant to the contribution of the manuscript

**Is the manuscript properly structured and clearly written?**

Well-structured and clearly written with no issues of exposition

**Overall evaluation**

Marginal accept

### Comments to the Author(s)

Not quite an expert here. I asked AI to help me find some relevant papers. After reading them, here are some comments:

1. As far as I can tell, LFuse is a learning-to-rank reranker with hand-crafted features on top of a BM25/dense union, and both of these pieces has been around for quite long. The query-level statistics (top-1/top-2 gap, list overlap, score entropy) are close to classic QPP predictors, and QuDAR already relies on margin-based confidence. The noise-aware training is, in the end, data augmentation. The LLM-free query-adaptive method in “Query-Adaptive Hybrid Search” (MAKE 2026) also seems relevant and is not discussed.
2. I’m a bit uncomfortable with how the comparison is set up. LFuse learns from 10k labeled queries per domain, while convex fusion tunes one weight, RRF has nothing to tune, and DAT/QuDAR are zero-shot. The baselines I would actually expect are a GBDT or LambdaMART using only the rank and score features, and a bge-small fine-tuned on the same training queries.
3. The image-grounded part feel only loosely tied to the method. LFuse collapses on VLM descriptions (0.126 zero-shot), and every good number in Table 3 comes from static rankers or the omni model. So this section mostly shows that a VLM can recognize a pineapple, and says little about learned fusion I think?
