"""Stage 0 only. Read frozen inputs and write evidence under rebuttal_exp."""

import ast
from collections import defaultdict
from hashlib import sha256
import importlib.metadata
from itertools import combinations
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import traceback

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from common_eval import (
    compute_mrr_at_k,
    compute_recall_at_k,
    paired_bootstrap_ci,
    paired_permutation_test,
    save_per_query,
)


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rebuttal_exp/outputs/exp00_audit"
EXP = ROOT / "experiments/lfuse"
ECOM = EXP / "multicpr"
ESCI = EXP / "esci"
PUBLIC = ROOT / "ICASSP/LFuse"
PAPER = ROOT / "ICASSP/overleaf"
SPEECH = ECOM / "speech_eval_results.json"
IMAGE = EXP / "image_pilot/multimodal_eval_results_all.json"
REPLAY_REVISION = "83932ad"
REPLAY_PATH = "experiments_v2/multicpr/s4_qaf.py"
TOLERANCE = 0.002


def git(args, cwd=ROOT):
    return subprocess.run(
        ["git", "--no-optional-locks", *args], cwd=cwd, check=True,
        capture_output=True, text=True,
    ).stdout.strip()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_input(path):
    """Require evidence inputs to resolve inside the repository."""
    return path.resolve().is_relative_to(ROOT) and path.is_file()


def paper_anchors():
    macros = dict(re.findall(
        r"\\newcommand\{\\(\w+)\}\{([^{}]*)\}",
        (PAPER / "tex/results.tex").read_text(encoding="utf-8"),
    ))
    anchors = {}
    for domain, directory, prefix, values in [
        ("E-commerce", ECOM, "EC", (0.306, 0.337)),
        ("Video", EXP / "multicpr_video", "VI", (0.306, 0.321)),
        ("Medical", EXP / "multicpr_medical", "ME", (0.308, 0.332)),
        ("ESCI", ESCI, "EN", (0.502, 0.504)),
    ]:
        source = directory / "qaf_results.json"
        methods = ("Convex", "LFuse-GBDT") if domain == "ESCI" else ("Convex(BM25,Dense)", "QAF-GBDT")
        for method, tag, value in zip(methods, ("CVX", "GB"), values, strict=True):
            anchors[f"T1/{domain}/{method}"] = (value, macros[prefix + tag], source, ("dev", method, "MRR@10"))
        if domain == "ESCI":
            anchors["T1/ESCI/LFuse-LR"] = (0.514, macros["ENLR"], source, ("dev", "LFuse-LR", "MRR@10"))
    for snr, suffix, values in [
        ("clean", "Clean", (0.167, 0.180, 0.185)),
        ("20db", "Twenty", (0.162, 0.178, 0.186)),
        ("10db", "Ten", (0.157, 0.173, 0.179)),
        ("0db", "Zero", (0.123, 0.137, 0.144)),
    ]:
        for method, tag, value in zip(("Convex", "LFuse", "LFuse ASR-aware"), ("CVX", "LF", "LFA"), values, strict=True):
            anchors[f"T2/{snr}/{method}"] = (value, macros["SP" + tag + suffix], SPEECH, (snr, method, "MRR@10"))
    for method, tag, values in [
        ("BM25", "BM", (0.505, 0.375, 0.848)),
        ("Convex", "CVX", (0.418, 0.383, 0.864)),
        ("LFuse-LR", "LF", (0.126, 0.083, 0.328)),
    ]:
        for kind, suffix, value in zip(("T1", "T2", "T3"), ("One", "Two", "Three"), values, strict=True):
            anchors[f"T3/{kind}/{method}"] = (
                value, macros["MMCleanVs" + tag + suffix], IMAGE,
                ("clean", "vlm_plus_speech", method, kind, "Hit@1"),
            )
    return anchors


def historical_rows():
    rows = {}
    loaded = {}
    for anchor, (target, macro, source, keys) in paper_anchors().items():
        if source not in loaded:
            loaded[source] = read_json(source) if local_input(source) else None
        value = loaded[source]
        if value is not None:
            for key in keys:
                value = value[key]
        rows[anchor] = {
            "target": target, "manuscript_macro": float(macro),
            "archived_value": value,
            "archived_abs_error": abs(value - target) if value is not None else None,
            "source": relative(source), "json_keys": keys,
            "verification": "ARCHIVE_ONLY" if value is not None else "MISSING",
        }
    return rows


def source_definitions(source, filename):
    tree = ast.parse(source, filename=filename)
    declarations = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"CAND", "QRY"}:
                    declarations[target.id] = ast.literal_eval(node.value)
    return declarations["CAND"], declarations["QRY"], tree


def replay_rankers():
    # The migrated and public scripts use a different de_mm producer. The
    # historical branch also contains a Convex reader for normalized caches.
    revision = git(["rev-parse", REPLAY_REVISION])
    historical = git(["show", f"{revision}:{REPLAY_PATH}"])
    cand, qry, tree = source_definitions(historical, REPLAY_PATH)
    scope = {"np": np}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "rank_static"]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), f"{revision}:{REPLAY_PATH}", "exec"), scope)
    if (len(cand[:10]), len(cand[10:]), len(qry), len(set(cand + qry))) != (10, 6, 13, 29):
        raise ValueError("Historical source does not declare 29 unique R/L/Q columns")
    current = ECOM / "s4_qaf.py"
    public = PUBLIC / "lfuse/s4_qaf.py"
    for source in (current, public):
        other_cand, other_qry, _ = source_definitions(source.read_text(encoding="utf-8"), relative(source))
        if (cand, qry) != (other_cand, other_qry):
            raise ValueError(f"Feature order disagrees with {relative(source)}")
    info = {
        "ordered_columns": cand + qry,
        "R": cand[:10], "L": cand[10:], "Q": qry,
        "historical_convex_reader": {"commit": revision, "path": REPLAY_PATH},
        "current_producers": [relative(current), relative(public)],
        "current_producer_de_mm": "Raw cosine copied into both de_mm and de_sim",
        "historical_producer_de_mm": "Top-50 min-max normalized; missing dense path set to zero",
        "bm25": {"k1": 1.5, "b": 0.75, "zh_tokenizer": "jieba + character bigrams", "en_tokenizer": "words + within-word character trigrams"},
        "top_k_per_path": 50,
        "medical_dense_truncation": {"tokens": 64, "verification": "MANUSCRIPT_ONLY"},
        "recall_at_10": "Hit@10 in Multi-CPR and ESCI; first Exact product hit on ESCI",
    }
    return scope["rank_static"], info


def load_queries(path):
    with path.open(encoding="utf-8") as stream:
        return [tuple(line.rstrip("\n").split("\t", 1)) for line in stream]


def ecom_inputs():
    sources = {
        key: ECOM / name for key, name in {
            "train": "train.query.txt", "corpus": "corpus.tsv", "ids": "corpus_ids.npy",
            "querysets": "querysets.json", "train_qrels": "qrels.train.tsv",
            "dev_qrels": "qrels.dev.tsv", "train_features": "feat_train.pkl", "dev_features": "feat_dev.pkl",
        }.items()
    }
    missing = [relative(path) for path in sources.values() if not local_input(path)]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    ids = np.load(sources["ids"], allow_pickle=False)
    with sources["corpus"].open(encoding="utf-8") as corpus:
        for doc_id, row in zip(ids, corpus, strict=True):
            if int(row.split("\t", 1)[0]) != doc_id:
                raise ValueError("corpus_ids.npy does not match corpus.tsv row order")
    positions = {int(doc): row for row, doc in enumerate(ids)}
    if len(positions) != len(ids):
        raise ValueError("Duplicate document IDs")
    qrels = defaultdict(set)
    for key in ("train_qrels", "dev_qrels"):
        with sources[key].open(encoding="utf-8") as stream:
            for line in stream:
                qid, _, doc, _ = line.split()
                qrels[qid].add(positions[int(doc)])
    train = load_queries(sources["train"])
    random.Random(42).shuffle(train)
    train = train[:10000]
    dev = read_json(sources["querysets"])["dev"]
    train_ids, dev_ids = [[qid for qid, _ in split] for split in (train, dev)]
    if len(set(train_ids)) != 10000 or len(set(dev_ids)) != 1000 or set(train_ids) & set(dev_ids):
        raise ValueError("Unexpected counts or overlap in the published E-commerce split")
    if not set(train_ids + dev_ids) <= qrels.keys():
        raise ValueError("Missing relevance judgments")
    checked = {}
    for label, qids in (("train_features", train_ids), ("dev_features", dev_ids)):
        # Original local caches are NumPy object arrays with a .pkl suffix.
        # They contain candidate row indices and matrices rather than query IDs.
        with sources[label].open("rb") as stream:
            if stream.read(6) != b"\x93NUMPY":
                raise ValueError(f"Unexpected cache format for {label}")
        rows = np.load(sources[label], allow_pickle=True)
        if rows.shape != (len(qids), 2):
            raise ValueError(f"{label} does not match the published query count")
        equal_count = 0
        for (_, query), (candidates, features) in zip(
            train if label == "train_features" else dev, rows, strict=True,
        ):
            if (
                features.shape != (len(candidates), 29)
                or candidates.dtype.kind not in "iu"
                or len(set(candidates)) != len(candidates)
                or np.any(candidates < 0)
                or np.any(candidates >= len(ids))
            ):
                raise ValueError(f"Invalid candidate rows or feature widths in {label}")
            normalized = re.sub(r"\s+", "", query.lower())
            query_columns = (len(normalized), bool(re.search(r"\d", normalized)), bool(re.search(r"[a-z]", normalized)))
            if not np.all(features[:, 16:19] == query_columns):
                raise ValueError(f"Cached query-level text fields disagree with source order in {label}")
            equal_count += int(np.array_equal(features[:, 7], features[:, 8]))
        checked[label] = (rows, equal_count)
    info = {
        "files": {relative(path): sha(path) for path in sources.values()},
        "corpus_rows": len(ids),
        "split": {"train": len(train_ids), "dev": len(dev_ids), "overlap": 0},
        "ordered_qid_provenance": "Legacy source order verified against cached q_len/q_digit/q_latin; caches do not embed query IDs",
        "convex_tuning_qids": train_ids[:2000],
        "queries_with_identical_de_mm_and_de_sim": {key: value[1] for key, value in checked.items()},
    }
    return train_ids, dev_ids, qrels, checked["train_features"][0], checked["dev_features"][0], info


def record_replay(row, values, status):
    average = float(np.mean(values))
    row.update(
        verification=status, replay_value=average,
        replay_abs_error=abs(average - row["target"]), replay_n=len(values),
    )


def replay_ecommerce(report, rank_static):
    train_ids, dev_ids, qrels, train, dev, inputs = ecom_inputs()
    report["ecommerce"] = inputs
    targets = report["anchors"]
    per_query = {}

    def add_metrics(method, rankings):
        pairs = list(zip(dev_ids, rankings, strict=True))
        per_query[f"{method}/MRR@10"] = [compute_mrr_at_k(ranks, qrels[qid]) for qid, ranks in pairs]
        per_query[f"{method}/R@10"] = [compute_recall_at_k(ranks, qrels[qid]) for qid, ranks in pairs]

    def tune_score(alpha):
        return np.mean([
            compute_mrr_at_k(rank_static(features, "convex", alpha), qrels[qid])
            for qid, features in zip(train_ids[:2000], train[:2000], strict=True)
        ])

    alpha = float(max(np.linspace(0, 1, 21), key=tune_score))
    inputs["retuned_convex_bm25_weight"] = alpha
    add_metrics("Convex", (rank_static(features, "convex", alpha) for features in dev))
    record_replay(targets["T1/E-commerce/Convex(BM25,Dense)"], per_query["Convex/MRR@10"], "RERUN_FROM_FEATURES")
    print(f"E-commerce Convex: alpha={alpha:g}, MRR@10={np.mean(per_query['Convex/MRR@10']):.6f}", flush=True)
    save_per_query(OUT / "per_query_metrics.parquet", dev_ids, per_query)
    if targets["T1/E-commerce/Convex(BM25,Dense)"]["replay_abs_error"] > TOLERANCE:
        return

    x_train, labels = [], []
    for qid, (candidates, features) in zip(train_ids, train, strict=True):
        relevant = np.isin(candidates, list(qrels[qid]))
        if relevant.any():
            x_train.append(features)
            labels.append(relevant)
    inputs["model_training_queries_with_positive_in_union"] = len(x_train)
    x_train, labels = np.vstack(x_train), np.concatenate(labels)
    x_dev = np.vstack(dev[:, 1])
    bounds = np.cumsum([0, *[len(candidates) for candidates, _ in dev]])
    options = {
        "max_iter": 300, "learning_rate": 0.06, "max_leaf_nodes": 31, "class_weight": "balanced",
    }
    inputs["gbdt_estimator"] = {"class": "sklearn.ensemble.HistGradientBoostingClassifier", **options}
    scores_by_seed = {}
    for seed in (*range(5), *range(42, 47)):
        model = HistGradientBoostingClassifier(random_state=seed, **options)
        with threadpool_limits(limits=min(4, len(os.sched_getaffinity(0)))):
            model.fit(x_train, labels)
            scores = model.predict_proba(x_dev)[:, 1]
        method = f"GBDT-seed-{seed}"
        add_metrics(method, (
            candidates[np.argsort(-scores[start:stop], kind="stable")]
            for (candidates, _), start, stop in zip(dev, bounds[:-1], bounds[1:], strict=True)
        ))
        scores_by_seed[seed] = float(np.mean(per_query[f"{method}/MRR@10"]))
        print(f"E-commerce {method}: MRR@10={scores_by_seed[seed]:.6f}, iterations={model.n_iter_}", flush=True)
        if seed == 0:
            record_replay(targets["T1/E-commerce/QAF-GBDT"], per_query[f"{method}/MRR@10"], "RERUN_FROM_FEATURES")
            if targets["T1/E-commerce/QAF-GBDT"]["replay_abs_error"] > TOLERANCE:
                break
    inputs["gbdt_seeds_mrr"] = scores_by_seed
    inputs["gbdt_seed_summaries"] = {}
    inputs["comparisons"] = {}
    for label, seeds in [("legacy", range(5)), ("AD", range(42, 47))]:
        if all(seed in scores_by_seed for seed in seeds):
            scores = [scores_by_seed[seed] for seed in seeds]
            inputs["gbdt_seed_summaries"][label] = {"mean": float(np.mean(scores)), "range": [min(scores), max(scores)]}
            for metric in ("MRR@10", "R@10"):
                per_query[f"GBDT-{label}-seed-mean/{metric}"] = np.mean(
                    [per_query[f"GBDT-seed-{seed}/{metric}"] for seed in seeds], axis=0
                )
    for metric in ("MRR@10", "R@10"):
        for method in ("GBDT-seed-0", "GBDT-AD-seed-mean"):
            if f"{method}/{metric}" in per_query:
                a, b = per_query[f"{method}/{metric}"], per_query[f"Convex/{metric}"]
                delta, low, high = paired_bootstrap_ci(a, b)
                inputs["comparisons"][f"{method} - Convex/{metric}"] = {
                    "delta": delta, "ci95": [low, high], "p": paired_permutation_test(a, b),
                }
    save_per_query(OUT / "per_query_metrics.parquet", dev_ids, per_query)


def replay_esci_metrics(report):
    path = ESCI / "qaf_per_query.json"
    if not local_input(path):
        return
    archived = read_json(path)
    qids = [qid for qid, _ in read_json(ESCI / "querysets.json")["dev"]]
    if archived["qids"] != qids or len(qids) != 1000:
        raise ValueError("Archived ESCI per-query rows disagree with the dev query set")
    metrics = archived["per_query_mrr"]
    target_rows = report["anchors"]
    for method in ("Convex", "LFuse-LR", "LFuse-GBDT"):
        record_replay(target_rows[f"T1/ESCI/{method}"], metrics[method], "REAGGREGATED_PER_QUERY")
    target = OUT / "esci"
    target.mkdir(exist_ok=True)
    save_per_query(target / "per_query_metrics.parquet", qids, {
        f"{method}/MRR@10": values for method, values in metrics.items()
    })
    report["esci"] = {
        "per_query_archive": relative(path), "sha256": sha(path),
        "reported_training_queries": read_json(ESCI / "qaf_results.json")["n_train"],
        "per_query_metrics_available": ["MRR@10"],
        "pooled_source_metrics_rerun": False,
    }
    comparisons = {}
    for first, second in combinations(metrics, 2):
        a, b = metrics[first], metrics[second]
        delta, low, high = paired_bootstrap_ci(a, b)
        comparisons[f"{first} - {second}"] = {
            "delta": delta, "ci95": [low, high], "p": paired_permutation_test(a, b),
        }
    report["esci"]["archived_mrr_comparisons"] = comparisons


def record_ecommerce_provenance(report):
    if "ecommerce" not in report:
        return
    historical = json.loads(git(["show", f"{REPLAY_REVISION}:experiments_v2/multicpr/qaf_results.json"]))
    reference = read_json(ECOM / "qaf_results.json")
    ecom = report["ecommerce"]
    checks = {}
    for method in ("Convex(BM25,Dense)", "QAF-GBDT"):
        row = report["anchors"][f"T1/E-commerce/{method}"]
        if "replay_value" not in row:
            continue
        value = row["replay_value"]
        earlier = historical["dev"][method]["MRR@10"]
        later = reference["dev"][method]["MRR@10"]
        checks[method] = {
            "exactly_matches_early_revision": abs(value - earlier) < 1e-12,
            "earlier_value": earlier,
            "submission_archive_value": later,
            "submission_archive_abs_error": abs(value - later),
        }
    ecom["source_check"] = checks
    if checks and all(
        check["exactly_matches_early_revision"] and check["submission_archive_abs_error"] > 1e-12
        for check in checks.values()
    ):
        ecom["provenance"] = "EARLY_REVISION_REPLAY"
        for method in checks:
            report["anchors"][f"T1/E-commerce/{method}"]["verification"] = "EARLY_REVISION_REPLAY"


def inspect_inputs():
    required = {
        "T1 Video": [EXP / "multicpr_video" / name for name in ("feat_train.pkl", "feat_dev.pkl", "train.query.txt", "qrels.dev.tsv", "qrels.train.tsv", "corpus.tsv", "querysets.json")],
        "T1 Medical": [EXP / "multicpr_medical" / name for name in ("feat_train.pkl", "feat_dev.pkl", "train.query.txt", "qrels.dev.tsv", "qrels.train.tsv", "corpus.tsv", "querysets.json")],
        "T1 ESCI": [ESCI / name for name in ("feat_train.pkl", "feat_dev.pkl", "train.query.txt", "qrels.dev.tsv", "qrels.train.tsv", "corpus.tsv")],
        "T2 Spoken E-commerce": [ECOM / f"feat_{tag}.pkl" for tag in ("train_asr", "dev_asr_clean", "dev_asr_20db", "dev_asr_10db", "dev_asr_0db")]
        + [ECOM / "qaf_models.pkl"],
        "T3 Image-grounded": [ECOM / "qaf_models.pkl"],
    }
    missing = {
        group: [relative(path) for path in paths if not local_input(path)]
        for group, paths in required.items()
    }
    missing = {group: files for group, files in missing.items() if files}
    subsets = ("clean", "20db", "10db", "0db")
    available = {}
    for language, path in [
        ("zh", EXP / "speech/querysets_asr.json"),
        ("en", PUBLIC / "benchmarks/en_spoken/querysets_asr.json"),
    ]:
        if not local_input(path):
            available[language] = {"status": "SKIPPED_MISSING_CACHE"}
            continue
        data = read_json(path)
        counts = {}
        for split in ("train", "dev"):
            parts = [data.get(split, {}).get(f"asr_{snr}", []) for snr in subsets]
            counts[split] = {
                "rows_by_snr": dict(zip(subsets, map(len, parts), strict=True)),
                "distinct_qids": len({qid for part in parts for qid, _ in part}),
            }
        available[language] = {
            "status": "PRESENT" if all(counts["dev"]["rows_by_snr"].values()) else "SKIPPED_MISSING_CACHE",
            "path": relative(path), "sha256": sha(path), **counts,
        }

    snapshot = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/snapshots"
    snapshots = []
    if snapshot.resolve().is_relative_to(Path.home() / ".cache/huggingface") and snapshot.is_dir():
        for directory in sorted(snapshot.iterdir()):
            paths = [directory / name for name in ("config.json", "model.safetensors", "tokenizer.json")]
            if all(path.resolve().is_relative_to(snapshot.parent) and path.is_file() for path in paths):
                snapshots.append(str(directory))
    gpu = shutil.which("nvidia-smi")
    gpus = []
    if gpu:
        result = subprocess.run(
            [gpu, "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=False,
        )
        if result.returncode == 0:
            gpus = result.stdout.splitlines()
    image_sources = {}
    for source, directory, label in [
        ("pilot", ROOT / "data/image_speech/pilot_speech", ROOT / "data/image_speech/gsd500_labels.json"),
        ("gsd_all", ROOT / "data/image_speech/gsd_all/speech", ROOT / "data/image_speech/gsd_all/labels.json"),
    ]:
        paths = [directory / "speech_texts.json", directory / "asr/clean.jsonl", label]
        image_sources[source] = {relative(path): local_input(path) for path in paths}
    return {
        "missing_required_inputs": missing,
        "speech_transcripts": available,
        "zh_bge_hf_snapshots": snapshots,
        "gpus": gpus,
        "image_input_files": image_sources,
        "image_archived_counts": read_json(IMAGE)["n"],
        "multimodal_rank_cache": "No original VLM+speech candidate or per-query prediction cache located in the workspace",
        "ecommerce_dense_chunks": len([path for path in (ECOM / "emb").glob("c*.npy") if local_input(path)]),
        "historical_root": "/home/beyond/ProcuraClaw-sigir",
        "historical_root_accessible": os.access("/home/beyond/ProcuraClaw-sigir", os.R_OK | os.X_OK),
    }


def package_versions():
    versions = {}
    for package in ("numpy", "scikit-learn", "scipy", "pyarrow", "lightgbm", "torch", "sentence-transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def render_summary(report):
    inputs = report.get("inventory", {})
    lines = [
        "# LFUSE Exp 0 审计与锚点复现",
        "",
        f"**验收状态**　`{report['status']}`。允许绝对误差 ≤ {TOLERANCE:g}。",
        "",
        "## 锚点",
        "",
        "| 锚点 | AD | 投稿参考稿宏 | 历史汇总 | 当前重算 | 重算误差 | 证据 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def number(value):
        return "—" if value is None else f"{value:.6f}"

    for key, row in report.get("anchors", {}).items():
        values = [row.get(field) for field in ("target", "manuscript_macro", "archived_value", "replay_value", "replay_abs_error")]
        lines.append(f"| {key} | " + " | ".join(map(number, values)) + f" | {row['verification']} |")
    lines += [
        "", "电商重算从冻结特征重排并重新训练。ESCI 逐查询重汇总验证旧预测的聚合。历史汇总用于核对归档数字。",
    ]
    if "features" in report:
        lines += ["", "## 特征顺序", ""]
        for group in ("R", "L", "Q"):
            names = report["features"][group]
            lines.append(f"- {group}（{len(names)} 维）　`" + "`, `".join(names) + "`")
    lines += ["", "## 阻塞与口径", ""]
    for group, paths in inputs.get("missing_required_inputs", {}).items():
        lines.append(f"- {group} 缺少 `" + "`、`".join(paths) + "`。")
    lines += [
        "- 图文输入与历史汇总存在。原候选和逐查询预测缓存未定位，旧主机路径当前无法读取。",
        "- 中文语音脚本拼接 4,000 条转写和 `train[1000:]` 的 9,000 条 clean，共 13,000 条训练记录。AD 的 14,000 条需作为独立配置。",
        "- 原复现脚本使用 sklearn HistGradientBoosting，新增 LightGBM 实验应保留独立实现标识。",
        "- 当前公开及迁移后的特征生成器把 raw cosine 写入 `de_mm` 和 `de_sim`。本地冻结缓存需要按实际值和历史代码核验。",
        "- ESCI 归档使用 5,000 条训练查询，召回口径是任一 Exact 相关文档进入前十。",
        "- 稿件宏取自当前 Overleaf 本地快照。项目归档的参考 PDF 与 CMS 上传记录字节数不同。",
    ]
    if "error" in report:
        lines.append(f"- 运行出错　`{report['error']}`。")
    if "ecommerce" in report:
        ecom = report["ecommerce"]
        lines += ["", "## 电商重算记录", "", f"- 电商语料行数为 {ecom['corpus_rows']:,}。训练和开发查询 ID 无交集。"]
        if "retuned_convex_bm25_weight" in ecom:
            lines.append(f"- 前 2,000 条训练查询重新调得 Convex 的 BM25 权重为 {ecom['retuned_convex_bm25_weight']:g}。")
        if ecom.get("provenance") == "EARLY_REVISION_REPLAY":
            lines.append(f"- Convex 与 GBDT 重算值逐项匹配早期 Git 快照 `{REPLAY_REVISION}`。投稿归档保留后续运行的不同未舍入值。冻结缓存的列语义也与迁移后的生成器不同。")
        for key, stats in ecom.get("gbdt_seed_summaries", {}).items():
            low, high = stats["range"]
            lines.append(f"- {key} 种子平均 MRR@10 为 {stats['mean']:.6f}，范围 {low:.6f}–{high:.6f}。")
        for key, stats in ecom.get("comparisons", {}).items():
            low, high = stats["ci95"]
            lines.append(f"- {key}，Δ={stats['delta']:+.6f}，95% CI [{low:+.6f}, {high:+.6f}]，p={stats['p']:.6g}。")
    lines += [
        "", "## 下一个检查点", "",
        "取得投稿候选缓存、查询顺序及对应生成器版本后复跑 Exp 0。完整验收和作者确认后进入 Exp 1。",
    ]
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "done.flag").unlink(missing_ok=True)
    report = {
        "status": "BLOCKED",
        "tolerance": TOLERANCE,
        "git": {name: git(["rev-parse", "HEAD"], path) for name, path in (("workspace", ROOT), ("public", PUBLIC), ("overleaf", PAPER))},
        "python": sys.version,
        "packages": package_versions(),
        "statistics": {"bootstrap": 2000, "permutation_sign_flips": 10000, "seed": 42, "monte_carlo_plus_one": True},
    }
    try:
        report["anchors"] = historical_rows()
        report["inventory"] = inspect_inputs()
        rank_static, report["features"] = replay_rankers()
        replay_esci_metrics(report)
        replay_ecommerce(report, rank_static)
        record_ecommerce_provenance(report)
        rows = report["anchors"]
        violations = [
            key for key, value in rows.items()
            if any(
                value.get(field) is not None and value[field] > TOLERANCE
                for field in ("archived_abs_error", "replay_abs_error")
            ) or abs(value["manuscript_macro"] - value["target"]) > TOLERANCE
        ]
        report["over_tolerance"] = violations
        report["unreproduced_anchors"] = [
            key for key, value in rows.items() if value["verification"] != "RERUN_FROM_FEATURES"
        ]
        if not (violations or report["unreproduced_anchors"] or report["inventory"]["missing_required_inputs"]):
            report["status"] = "PASS"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    (OUT / "00_audit_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.md").write_text(render_summary(report), encoding="utf-8")
    if report["status"] == "PASS":
        (OUT / "done.flag").write_text("PASS\n", encoding="utf-8")
    print(f"{report['status']}: {relative(OUT / 'summary.md')}", flush=True)
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
