"""Ground-truth relevance used for attribute selection and evaluation.

A relevance object answers one question: for a set of query records, how
relevant is every record in the collection? It returns an integer grade matrix
(0 = not relevant ... higher = more relevant). A record counts as "relevant" in
the binary metrics when its grade is >= config.RELEVANT_GRADE.

The rule must be fixed before any method is run and computed from the cleaned
data, never from a method's output. Write your own by subclassing Relevance and
implementing grades(); the Zomato rule of the paper is in fscrs.presets.
"""
import numpy as np

from fscrs import config


class Relevance:
    def __init__(self, df):
        self.n = len(df)

    def grades(self, q_idx):
        """Return a (len(q_idx), n_records) int8 grade matrix with the query's
        own entry set to -1."""
        raise NotImplementedError

    def usable_queries(self, candidates):
        """Queries with at least one relevant record (others cannot be scored)."""
        candidates = np.asarray(candidates)
        keep = []
        for i in range(0, len(candidates), 500):
            g = self.grades(candidates[i:i + 500])
            keep.append((g >= config.RELEVANT_GRADE).sum(1) > 0)
        return candidates[np.concatenate(keep)] if keep else candidates


class SameValueRelevance(Relevance):
    """Simple rule for any dataset: grade = number of listed columns on which the
    record has the same value as the query. Useful for a first experiment; set
    config.RELEVANT_GRADE to len(columns) to require all of them to match."""

    def __init__(self, df, columns):
        super().__init__(df)
        self.cols = [df[c].astype(str).to_numpy() for c in columns]

    def grades(self, q_idx):
        q_idx = np.asarray(q_idx)
        g = np.zeros((len(q_idx), self.n), dtype=np.int8)
        for v in self.cols:
            g += (v[q_idx][:, None] == v[None, :]).astype(np.int8)
        g[np.arange(len(q_idx)), q_idx] = -1
        return g
