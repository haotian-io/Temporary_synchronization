# LFUSE rebuttal 实验交接

## 当前任务

ICASSP 2027 #17003 的补实验。当前停在 AD Step 1，待投稿 Table 1–3 锚点独立复现完成后向作者确认。

## 已完成

- 保存 [AD](REBUTTAL_AD.md)，实现 [公共评测](common_eval.py) 与 [Exp 0 审计入口](00_audit_and_repro.py)。
- 核对 30 个参考稿锚点和归档聚合、29 维真实列名以及 ESCI 的 Hit@10 口径。电商重算 Convex 和两组各五个 GBDT 种子，ESCI 重汇总已保存的逐查询 MRR。
- [检查点摘要](outputs/exp00_audit/summary.md)、[机器可读清单](outputs/exp00_audit/00_audit_manifest.json) 与 [运行日志](outputs/exp00_audit/run.log) 在实验目录。电商和 ESCI 的逐查询 Parquet 各含 1,000 个唯一 qid。

## 阻塞与未决

- 电商现存缓存复算精确匹配早期提交 `83932ad`。投稿归档来自后续运行，仍需对应缓存及生成器版本。
- Video、Medical、ESCI 缺投稿候选和标签相关输入。中文语音缺候选缓存，图文缺原候选或逐查询排序结果。中文语音和图文脚本共同依赖 `qaf_models.pkl`。已知旧目录 `/home/beyond/ProcuraClaw-sigir` 当前不可读。
- 本机中英文四档 ASR 转写可用，中文 BGE 权重和电商语料可用。未检测到 NVIDIA GPU。
- 原中文 ASR-aware 代码用 9k clean 加 4k 转写。14k 应单独执行。CMS 提交 PDF 字节数与本地参考 PDF 不同。

## 恢复方式

提供旧目录的授权只读路径或投稿缓存包，确认候选、查询顺序、模型、代码版本与原始结果相符，再补全当前审计入口的各域独立回放。用 `PYTHONDONTWRITEBYTECODE=1 python3 -B rebuttal_exp/00_audit_and_repro.py` 运行。退出码 2 表示未通过，只有完整通过才写 `done.flag`。按 AD 确认后进入 Exp 1。

## 已知坑

- 历史 `*.pkl` 特征是 NumPy 对象数组，以候选语料行号和特征矩阵保存，没有 qid 元数据。复跑依赖原始查询顺序、语料顺序和 qrels。
- 早期缓存的 `de_mm` 是从 dense Top-50 归一化得到，现行脚本把 raw cosine 放入 `de_mm` 和 `de_sim`。用相同列名不足以确定特征口径。
- 数字容差通过无法证明版本相同。历史汇总和逐查询重汇总只能验证所保存的结果。
