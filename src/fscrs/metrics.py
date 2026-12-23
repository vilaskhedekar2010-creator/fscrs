"""Retrieval metrics at cut-off k (per query)."""
import numpy as np

from fscrs import config


def per_query(ranked, grade_row, k=config.TOP_K):
    """ranked: indices returned by a method (best first). grade_row: grades vs all records."""
    ranked = np.asarray(ranked)[:k]
    rel_bin = grade_row >= config.RELEVANT_GRADE
    n_rel = int(rel_bin.sum())
    hits = rel_bin[ranked] if len(ranked) else np.zeros(0, bool)
    tp = int(hits.sum())
    p = tp / k
    r = tp / n_rel if n_rel else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    # average precision @k (normalised by min(k, n_rel))
    prec_at = np.cumsum(hits) / (np.arange(len(hits)) + 1) if len(hits) else np.zeros(0)
    ap = float((prec_at * hits).sum() / min(k, n_rel)) if n_rel else 0.0
    # nDCG@k with graded relevance (grades 0..3; self = -1 -> 0)
    gains = np.clip(grade_row, 0, None).astype(float)
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = float(((2 ** gains[ranked] - 1) * disc[:len(ranked)]).sum())
    ideal = np.sort(gains)[::-1][:k]
    idcg = float(((2 ** ideal - 1) * disc[:len(ideal)]).sum())
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return {"P@k": p, "R@k": r, "F1@k": f1, "AP@k": ap, "nDCG@k": ndcg}


def ndcg_batch(scores, grades, k=config.TOP_K):
    """Fast mean nDCG@k for a score matrix (used inside the fitness function)."""
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    row = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[row, top], axis=1)
    top = top[row, order]
    gains = np.clip(grades, 0, None).astype(np.float32)
    disc = (1 / np.log2(np.arange(2, k + 2))).astype(np.float32)
    dcg = ((2 ** gains[row, top] - 1) * disc).sum(1)
    ideal = -np.sort(-gains, axis=1)[:, :k]
    idcg = ((2 ** ideal - 1) * disc).sum(1)
    return float(np.mean(np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)))
