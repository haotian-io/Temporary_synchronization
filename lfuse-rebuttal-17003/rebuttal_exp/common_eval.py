"""Query-level metrics and paired comparisons for the LFUSE rebuttal."""

from itertools import islice
import json
from pathlib import Path

import numpy as np


def compute_mrr_at_k(ranked_doc_ids, rel_set, k=10):
    return next(
        (1.0 / rank for rank, doc in enumerate(islice(ranked_doc_ids, k), 1) if doc in rel_set),
        0.0,
    )


def compute_recall_at_k(ranked_doc_ids, rel_set, k=10):
    """The submission's R@k is hit rate, including on multi-positive ESCI."""
    return float(any(doc in rel_set for doc in islice(ranked_doc_ids, k)))


def compute_hit_at_1(ranked_doc_ids, rel_set):
    return compute_recall_at_k(ranked_doc_ids, rel_set, k=1)


def _paired_differences(scores_a, scores_b, draws):
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("Paired score arrays must be nonempty 1-D arrays of equal length")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or draws < 1:
        raise ValueError("Paired scores must be finite and draws must be positive")
    return a - b


def paired_bootstrap_ci(scores_a, scores_b, n_resamples=2000, seed=42):
    delta = _paired_differences(scores_a, scores_b, n_resamples)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    batch_size = min(256, max(1, 1_000_000 // len(delta)))
    for start in range(0, n_resamples, batch_size):
        stop = min(start + batch_size, n_resamples)
        indices = rng.integers(len(delta), size=(stop - start, len(delta)))
        means[start:stop] = delta[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(delta.mean()), float(low), float(high)


def paired_permutation_test(scores_a, scores_b, n_samples=10000, seed=42):
    """Two-sided Monte Carlo sign-flip test, with the observed draw included."""
    delta = _paired_differences(scores_a, scores_b, n_samples)
    rng = np.random.default_rng(seed)
    threshold = abs(delta.mean()) - 1e-12
    batch_size = min(256, max(1, 1_000_000 // len(delta)))
    exceedances = 0
    for start in range(0, n_samples, batch_size):
        size = min(batch_size, n_samples - start)
        signs = rng.choice([-1, 1], size=(size, len(delta)))
        exceedances += np.count_nonzero(np.abs((signs * delta).mean(axis=1)) >= threshold)
    return float((exceedances + 1) / (n_samples + 1))


def save_per_query(path, qids, metric_dict):
    """Write columns paired by unique query ID, in the supplied order."""
    path = Path(path)
    qids = list(qids)
    if len(qids) != len(set(qids)) or "qid" in metric_dict:
        raise ValueError("Expected unique query IDs and metric names other than 'qid'")
    columns = {"qid": qids}
    for name, values in metric_dict.items():
        scores = np.asarray(values, dtype=np.float64)
        if scores.shape != (len(qids),) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid per-query values for {name}")
        columns[name] = scores.tolist()
    if path.suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.table(columns), path)
    elif path.suffix == ".json":
        path.write_text(json.dumps(columns, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        raise ValueError(f"Unsupported per-query file extension: {path.suffix}")
