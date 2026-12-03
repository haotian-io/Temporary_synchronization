# LFUSE Exp 0 审计与锚点复现

**验收状态**　`BLOCKED`。允许绝对误差 ≤ 0.002。

## 锚点

| 锚点 | AD | 投稿参考稿宏 | 历史汇总 | 当前重算 | 重算误差 | 证据 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| T1/E-commerce/Convex(BM25,Dense) | 0.306000 | 0.306000 | 0.305617 | 0.305742 | 0.000258 | EARLY_REVISION_REPLAY |
| T1/E-commerce/QAF-GBDT | 0.337000 | 0.337000 | 0.337378 | 0.335160 | 0.001840 | EARLY_REVISION_REPLAY |
| T1/Video/Convex(BM25,Dense) | 0.306000 | 0.306000 | 0.305992 | — | — | ARCHIVE_ONLY |
| T1/Video/QAF-GBDT | 0.321000 | 0.321000 | 0.321472 | — | — | ARCHIVE_ONLY |
| T1/Medical/Convex(BM25,Dense) | 0.308000 | 0.308000 | 0.307501 | — | — | ARCHIVE_ONLY |
| T1/Medical/QAF-GBDT | 0.332000 | 0.332000 | 0.331910 | — | — | ARCHIVE_ONLY |
| T1/ESCI/Convex | 0.502000 | 0.502000 | 0.502198 | 0.502198 | 0.000198 | REAGGREGATED_PER_QUERY |
| T1/ESCI/LFuse-GBDT | 0.504000 | 0.504000 | 0.504210 | 0.504210 | 0.000210 | REAGGREGATED_PER_QUERY |
| T1/ESCI/LFuse-LR | 0.514000 | 0.514000 | 0.513525 | 0.513525 | 0.000475 | REAGGREGATED_PER_QUERY |
| T2/clean/Convex | 0.167000 | 0.167000 | 0.167458 | — | — | ARCHIVE_ONLY |
| T2/clean/LFuse | 0.180000 | 0.180000 | 0.179857 | — | — | ARCHIVE_ONLY |
| T2/clean/LFuse ASR-aware | 0.185000 | 0.185000 | 0.185429 | — | — | ARCHIVE_ONLY |
| T2/20db/Convex | 0.162000 | 0.162000 | 0.162356 | — | — | ARCHIVE_ONLY |
| T2/20db/LFuse | 0.178000 | 0.178000 | 0.178386 | — | — | ARCHIVE_ONLY |
| T2/20db/LFuse ASR-aware | 0.186000 | 0.186000 | 0.185627 | — | — | ARCHIVE_ONLY |
| T2/10db/Convex | 0.157000 | 0.157000 | 0.157473 | — | — | ARCHIVE_ONLY |
| T2/10db/LFuse | 0.173000 | 0.173000 | 0.172907 | — | — | ARCHIVE_ONLY |
| T2/10db/LFuse ASR-aware | 0.179000 | 0.179000 | 0.178650 | — | — | ARCHIVE_ONLY |
| T2/0db/Convex | 0.123000 | 0.123000 | 0.122871 | — | — | ARCHIVE_ONLY |
| T2/0db/LFuse | 0.137000 | 0.137000 | 0.136794 | — | — | ARCHIVE_ONLY |
| T2/0db/LFuse ASR-aware | 0.144000 | 0.144000 | 0.143628 | — | — | ARCHIVE_ONLY |
| T3/T1/BM25 | 0.505000 | 0.505000 | 0.504730 | — | — | ARCHIVE_ONLY |
| T3/T2/BM25 | 0.375000 | 0.375000 | 0.375212 | — | — | ARCHIVE_ONLY |
| T3/T3/BM25 | 0.848000 | 0.848000 | 0.848276 | — | — | ARCHIVE_ONLY |
| T3/T1/Convex | 0.418000 | 0.418000 | 0.417900 | — | — | ARCHIVE_ONLY |
| T3/T2/Convex | 0.383000 | 0.383000 | 0.383459 | — | — | ARCHIVE_ONLY |
| T3/T3/Convex | 0.864000 | 0.864000 | 0.864039 | — | — | ARCHIVE_ONLY |
| T3/T1/LFuse-LR | 0.126000 | 0.126000 | 0.125879 | — | — | ARCHIVE_ONLY |
| T3/T2/LFuse-LR | 0.083000 | 0.083000 | 0.083192 | — | — | ARCHIVE_ONLY |
| T3/T3/LFuse-LR | 0.328000 | 0.328000 | 0.328079 | — | — | ARCHIVE_ONLY |

电商重算从冻结特征重排并重新训练。ESCI 逐查询重汇总验证旧预测的聚合。历史汇总用于核对归档数字。

## 特征顺序

- R（10 维）　`bm_hit`, `bm_rr`, `bm_z`, `bm_mm`, `de_hit`, `de_rr`, `de_z`, `de_mm`, `de_sim`, `both`
- L（6 维）　`fz_partial`, `fz_tokenset`, `char_jacc`, `py_jacc`, `len_ratio`, `substr`
- Q（13 维）　`q_len`, `q_digit`, `q_latin`, `bm_top1`, `bm_gap`, `de_top1`, `de_gap`, `bm_ent`, `de_ent`, `overlap10`, `idf_mean`, `idf_max`, `oov`

## 阻塞与口径

- T1 Video 缺少 `experiments/lfuse/multicpr_video/feat_train.pkl`、`experiments/lfuse/multicpr_video/feat_dev.pkl`、`experiments/lfuse/multicpr_video/train.query.txt`、`experiments/lfuse/multicpr_video/qrels.dev.tsv`、`experiments/lfuse/multicpr_video/qrels.train.tsv`、`experiments/lfuse/multicpr_video/corpus.tsv`、`experiments/lfuse/multicpr_video/querysets.json`。
- T1 Medical 缺少 `experiments/lfuse/multicpr_medical/feat_train.pkl`、`experiments/lfuse/multicpr_medical/feat_dev.pkl`、`experiments/lfuse/multicpr_medical/train.query.txt`、`experiments/lfuse/multicpr_medical/qrels.dev.tsv`、`experiments/lfuse/multicpr_medical/qrels.train.tsv`、`experiments/lfuse/multicpr_medical/corpus.tsv`、`experiments/lfuse/multicpr_medical/querysets.json`。
- T1 ESCI 缺少 `experiments/lfuse/esci/feat_train.pkl`、`experiments/lfuse/esci/feat_dev.pkl`、`experiments/lfuse/esci/train.query.txt`、`experiments/lfuse/esci/qrels.dev.tsv`、`experiments/lfuse/esci/qrels.train.tsv`、`experiments/lfuse/esci/corpus.tsv`。
- T2 Spoken E-commerce 缺少 `experiments/lfuse/multicpr/feat_train_asr.pkl`、`experiments/lfuse/multicpr/feat_dev_asr_clean.pkl`、`experiments/lfuse/multicpr/feat_dev_asr_20db.pkl`、`experiments/lfuse/multicpr/feat_dev_asr_10db.pkl`、`experiments/lfuse/multicpr/feat_dev_asr_0db.pkl`、`experiments/lfuse/multicpr/qaf_models.pkl`。
- T3 Image-grounded 缺少 `experiments/lfuse/multicpr/qaf_models.pkl`。
- 图文输入与历史汇总存在。原候选和逐查询预测缓存未定位，旧主机路径当前无法读取。
- 中文语音脚本拼接 4,000 条转写和 `train[1000:]` 的 9,000 条 clean，共 13,000 条训练记录。AD 的 14,000 条需作为独立配置。
- 原复现脚本使用 sklearn HistGradientBoosting，新增 LightGBM 实验应保留独立实现标识。
- 当前公开及迁移后的特征生成器把 raw cosine 写入 `de_mm` 和 `de_sim`。本地冻结缓存需要按实际值和历史代码核验。
- ESCI 归档使用 5,000 条训练查询，召回口径是任一 Exact 相关文档进入前十。
- 稿件宏取自当前 Overleaf 本地快照。项目归档的参考 PDF 与 CMS 上传记录字节数不同。

## 电商重算记录

- 电商语料行数为 1,002,822。训练和开发查询 ID 无交集。
- 前 2,000 条训练查询重新调得 Convex 的 BM25 权重为 0.4。
- Convex 与 GBDT 重算值逐项匹配早期 Git 快照 `83932ad`。投稿归档保留后续运行的不同未舍入值。冻结缓存的列语义也与迁移后的生成器不同。
- legacy 种子平均 MRR@10 为 0.337109，范围 0.335160–0.339669。
- AD 种子平均 MRR@10 为 0.337534，范围 0.335609–0.338532。
- GBDT-seed-0 - Convex/MRR@10，Δ=+0.029418，95% CI [+0.019624, +0.039439]，p=9.999e-05。
- GBDT-AD-seed-mean - Convex/MRR@10，Δ=+0.031792，95% CI [+0.021908, +0.041767]，p=9.999e-05。
- GBDT-seed-0 - Convex/R@10，Δ=+0.028000，95% CI [+0.014000, +0.042000]，p=0.00039996。
- GBDT-AD-seed-mean - Convex/R@10，Δ=+0.028800，95% CI [+0.016200, +0.041805]，p=9.999e-05。

## 下一个检查点

取得投稿候选缓存、查询顺序及对应生成器版本后复跑 Exp 0。完整验收和作者确认后进入 Exp 1。
