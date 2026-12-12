"""Ground-truth relevance for query-by-example pattern retrieval.

grade(q, d) = [same location] + [cuisine Jaccard >= tau] + [same cost band]   (0..3)
relevant(q, d)  <=>  grade >= RELEVANT_GRADE

The definition is fixed in config.py before any method is run, and it is
computed from the raw cleaned attributes, never from a method's output.
"""
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

import config


class Relevance:
    def __init__(self, df):
        self.C = MultiLabelBinarizer().fit_transform(df["cuisines_list"]).astype(np.float32)
        self.size = self.C.sum(1)
        self.loc = df["location"].to_numpy()
        self.band = df["cost_band"].to_numpy()

    def grades(self, q_idx):
        """Return (len(q_idx), n_records) int8 grade matrix; self-match set to -1."""
        q_idx = np.asarray(q_idx)
        inter = self.C[q_idx] @ self.C.T
        union = self.size[q_idx][:, None] + self.size[None, :] - inter
        jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        g = ((self.loc[q_idx][:, None] == self.loc[None, :]).astype(np.int8)
             + (jac >= config.CUISINE_JACCARD).astype(np.int8)
             + (self.band[q_idx][:, None] == self.band[None, :]).astype(np.int8))
        g[np.arange(len(q_idx)), q_idx] = -1
        return g

    def usable_queries(self, candidates):
        """Queries with at least one relevant record (others cannot be scored)."""
        candidates = np.asarray(candidates)
        keep = []
        for i in range(0, len(candidates), 500):
            g = self.grades(candidates[i:i + 500])
            keep.append((g >= config.RELEVANT_GRADE).sum(1) > 0)
        return candidates[np.concatenate(keep)]
