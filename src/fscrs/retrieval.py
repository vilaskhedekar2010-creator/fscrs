"""Retrieval methods compared in the paper.

All methods answer query-by-example requests: given record q, return the top-k
most similar other records. Query time is measured per query with
time.perf_counter(), in the same way for every method.
"""
import time
import numpy as np
import scipy.sparse as sp
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import normalize

from fscrs import config


def _topk(scores, exclude, k):
    scores = scores.copy()
    if exclude is not None:
        scores[exclude] = -np.inf
    k = min(k, len(scores) - 1)
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


# ---------------------------------------------------------------- full scan
class FullScan:
    """Exhaustive cosine similarity against every record (no index)."""
    def __init__(self, X):
        self.X = X

    def query(self, q, k):
        s = (self.X @ self.X[q].T).toarray().ravel()
        return _topk(s, q, k), len(s)


# ---------------------------------------------------------------- BM25
class BM25:
    """Okapi BM25 over the textual attributes (k1=1.5, b=0.75)."""
    def __init__(self, texts, k1=1.5, b=0.75):
        from sklearn.feature_extraction.text import CountVectorizer
        self.cv = CountVectorizer(min_df=1)
        tf = self.cv.fit_transform(texts).tocsr().astype(np.float32)
        N = tf.shape[0]
        df = np.diff(tf.tocsc().indptr)
        idf = np.log((N - df + 0.5) / (df + 0.5) + 1).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel(); avg = dl.mean()
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avg)
        w = tf.data * (k1 + 1) / denom * idf[tf.col]
        self.W = sp.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        self.Qbin = sp.csr_matrix((np.ones_like(tf.data), (tf.row, tf.col)), shape=tf.shape)

    def query(self, q, k):
        s = (self.W @ self.Qbin[q].T).toarray().ravel()
        return _topk(s, q, k), len(s)


# ---------------------------------------------------------------- cluster index
class ClusterIndex:
    """Cluster-based retrieval: route the query to the N_PROBE most similar
    cluster centroids, then rank only the members of those clusters."""
    def __init__(self, X, labels):
        self.X = X
        self.labels = labels
        ids = np.unique(labels)
        self.members = {c: np.where(labels == c)[0] for c in ids}
        C = np.vstack([np.asarray(X[m].mean(0)).ravel() for m in self.members.values()])
        self.centroids = normalize(C).astype(np.float32)
        self.cids = np.array(list(self.members.keys()))

    def query(self, q, k, n_probe=config.N_PROBE):
        xq = self.X[q].toarray().ravel()
        cs = self.centroids @ xq
        probe = self.cids[np.argsort(-cs)[:n_probe]]
        cand = np.concatenate([self.members[c] for c in probe])
        s = (self.X[cand] @ xq)
        s = np.asarray(s).ravel()
        s[cand == q] = -np.inf
        kk = min(k, len(cand))
        top = np.argpartition(-s, kk - 1)[:kk] if kk < len(cand) else np.arange(len(cand))
        top = top[np.argsort(-s[top])]
        return cand[top], len(cand) + len(self.cids)

    def as_documents(self):
        return {c: {"centroid": self.centroids[i], "members": self.members[c]}
                for i, c in enumerate(self.cids)}


def _cluster_quality(X, labels, rng, sample=3000):
    rng = np.random.default_rng(0)        # same sample for every method -> comparable scores
    if len(np.unique(labels)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    idx = rng.choice(X.shape[0], min(sample, X.shape[0]), replace=False)
    Xd = X[idx].toarray()
    lab = labels[idx]
    if len(np.unique(lab)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"silhouette": float(silhouette_score(Xd, lab, metric="cosine")),
            "davies_bouldin": float(davies_bouldin_score(Xd, lab)),
            "calinski_harabasz": float(calinski_harabasz_score(Xd, lab))}


def tune_dbscan(X, rng):
    """Grid-search eps/min_samples (cosine distance) by silhouette on the
    non-noise points, subject to noise <= MAX_NOISE_FRACTION and at least
    MIN_CLUSTERS clusters. Returns labels with noise assigned to the nearest
    centroid, plus the chosen parameters and quality scores."""
    from sklearn.neighbors import NearestNeighbors
    Xd = X.toarray()
    # one radius-neighbour graph at the largest eps, reused for every grid point
    nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(Xd)
    G = nn.radius_neighbors_graph(Xd, radius=max(config.DBSCAN_EPS), mode="distance")
    G.data[G.data == 0] = 1e-12          # keep exact duplicates as neighbours
    best = None
    for eps in config.DBSCAN_EPS:
        Ge = G.copy(); Ge.data[Ge.data > eps] = 0; Ge.eliminate_zeros()
        for ms in config.DBSCAN_MIN_SAMPLES:
            lab = DBSCAN(eps=eps, min_samples=ms, metric="precomputed").fit_predict(Ge)
            noise = float((lab == -1).mean())
            ncl = len(set(lab) - {-1})
            if noise > config.MAX_NOISE_FRACTION or ncl < config.MIN_CLUSTERS:
                continue
            keep = lab != -1
            idx = np.where(keep)[0]
            if len(idx) > 3000:
                idx = rng.choice(idx, 3000, replace=False)
            if len(np.unique(lab[idx])) < 2:
                continue
            sil = silhouette_score(Xd[idx], lab[idx], metric="cosine")
            if best is None or sil > best["sil"]:
                best = {"eps": eps, "min_samples": ms, "sil": sil, "labels": lab,
                        "noise": noise, "n_clusters": ncl}
    if best is None:                       # no setting met the constraints
        return None
    lab = best["labels"].copy()
    noise = lab == -1
    if noise.any():                        # attach noise points to nearest cluster centroid
        ids = np.unique(lab[~noise])
        C = normalize(np.vstack([Xd[lab == c].mean(0) for c in ids]))
        lab[noise] = ids[np.argmax(Xd[noise] @ C.T, axis=1)]
    quality = _cluster_quality(X, best["labels"], rng)   # on DBSCAN output incl. noise label
    quality.update({"silhouette_non_noise": float(best["sil"]), "eps": best["eps"],
                    "min_samples": best["min_samples"], "noise_fraction": best["noise"],
                    "n_clusters": best["n_clusters"]})
    return lab, quality


def tune_kmeans(X, rng):
    best = None
    Xd = X.toarray()
    for k in config.KMEANS_K:
        km = KMeans(n_clusters=k, n_init=3, random_state=int(rng.integers(1e9))).fit(Xd)
        idx = rng.choice(len(Xd), min(3000, len(Xd)), replace=False)
        sil = silhouette_score(Xd[idx], km.labels_[idx], metric="cosine")
        if best is None or sil > best[1]:
            best = (km.labels_, sil, k)
    quality = _cluster_quality(X, best[0], rng)
    quality.update({"k": best[2], "n_clusters": best[2], "noise_fraction": 0.0})
    return best[0], quality


def time_queries(index, queries, k):
    out, times, cand = [], [], []
    for q in queries:
        t0 = time.perf_counter()
        r, c = index.query(q, k)
        times.append(time.perf_counter() - t0)
        out.append(r); cand.append(c)
    return out, np.array(times), np.array(cand)
