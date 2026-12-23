"""Attribute blocks.

Each attribute of a record becomes one *block*: a small sparse matrix that
encodes that attribute alone. The optimisers choose which blocks are kept.
Every block is L2-normalised per record, so the cosine similarity of the
concatenated selected blocks equals the average of the per-block cosine
similarities (each block has equal weight).

Which column becomes which kind of block is described by a Schema. The Zomato
schema used in the paper is in fscrs.presets.
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from fscrs import config

ENCODERS = ("onehot", "multihot", "angle", "tfidf", "char_tfidf")


@dataclass
class Block:
    """One attribute block.

    name   : label used in results (e.g. "cuisines")
    column : column of the cleaned DataFrame
    kind   : "onehot"     one category per record (e.g. city)
             "multihot"   a list of categories per record (e.g. cuisines);
                          strings are split on commas
             "angle"      a number already scaled to [0, 1]
             "tfidf"      free text, word TF-IDF
             "char_tfidf" short codes such as phone numbers, character 3-4 grams
    """
    name: str
    column: str
    kind: str

    def __post_init__(self):
        if self.kind not in ENCODERS:
            raise ValueError(f"block '{self.name}': kind must be one of {ENCODERS}")


@dataclass
class Schema:
    """How a dataset is cleaned and encoded.

    blocks  : list of Block, in a fixed order
    prepare : function(raw DataFrame) -> (clean DataFrame, log dict). The clean
              DataFrame must contain every block column. If None, the raw data
              are used as they are.
    usecols : optional list of raw CSV columns to read
    id_column : optional column shown next to results (e.g. "name")
    """
    blocks: List[Block]
    prepare: Optional[Callable] = None
    usecols: Optional[List[str]] = None
    id_column: Optional[str] = None
    show_columns: List[str] = field(default_factory=list)

    @property
    def names(self):
        return [b.name for b in self.blocks]


def _onehot(values):
    vals = np.asarray(values)
    cats, inv = np.unique(vals, return_inverse=True)
    return sp.csr_matrix((np.ones(len(vals)), (np.arange(len(vals)), inv)),
                         shape=(len(vals), len(cats)))


def _as_list(v):
    if isinstance(v, (list, tuple, set, np.ndarray)):
        return list(v)
    if isinstance(v, str):
        return sorted({t.strip().lower() for t in v.split(",") if t.strip()})
    return []


def _multihot(lists):
    m = MultiLabelBinarizer(sparse_output=True).fit_transform([_as_list(v) for v in lists])
    return sp.csr_matrix(m, dtype=float)


def _angle(v):
    """Encode a [0,1] number as (cos, sin) of an angle so cosine similarity
    decreases smoothly with the numeric difference: cos(pi/2 * |a-b|)."""
    a = np.pi / 2 * np.asarray(v, dtype=float)
    return sp.csr_matrix(np.c_[np.cos(a), np.sin(a)])


def _tfidf(texts, analyzer="word", ngram=(1, 1)):
    vec = TfidfVectorizer(max_features=config.TFIDF_MAX_FEATURES, analyzer=analyzer,
                          ngram_range=ngram, min_df=2)
    texts = [t if isinstance(t, str) else "" for t in texts]
    try:
        return vec.fit_transform(texts)
    except ValueError:            # empty vocabulary
        return sp.csr_matrix((len(texts), 1))


def _encode(block, values):
    if block.kind == "onehot":
        return _onehot(values)
    if block.kind == "multihot":
        return _multihot(values)
    if block.kind == "angle":
        return _angle(values)
    if block.kind == "tfidf":
        return _tfidf(values)
    return _tfidf(values, analyzer="char", ngram=(3, 4))


def build_blocks(df, schema):
    """Return (list of block matrices, (n_records, n_blocks) non-empty indicator)."""
    blocks, nonempty = [], []
    for blk in schema.blocks:
        if blk.column not in df.columns:
            raise KeyError(f"block '{blk.name}': column '{blk.column}' not found in the data")
        raw = _encode(blk, df[blk.column])
        b = normalize(sp.csr_matrix(raw, dtype=np.float32), norm="l2", axis=1)
        blocks.append(b.tocsr())
        nonempty.append(np.asarray(b.getnnz(axis=1) > 0, dtype=np.float32))
    return blocks, np.vstack(nonempty).T


def select(blocks, mask):
    """Concatenate selected blocks and L2-normalise rows -> cosine-ready matrix."""
    chosen = [b for b, m in zip(blocks, mask) if m]
    X = sp.hstack(chosen, format="csr")
    return normalize(X, norm="l2", axis=1).astype(np.float32)


def block_dims(blocks, names):
    return {n: b.shape[1] for n, b in zip(names, blocks)}
