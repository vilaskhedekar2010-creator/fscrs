"""Feature blocks.

Each restaurant attribute becomes one *feature block*.  Fossa (and GA/PSO)
select which blocks are kept.  Every block is L2-normalised per record, so the
cosine similarity of the concatenated selected blocks equals the average of the
per-block cosine similarities (each block has equal weight).
"""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

import config

BLOCK_NAMES = ["location", "city_area", "rest_type", "cuisines", "cost", "rating", "votes",
               "online_order", "book_table", "listing_type", "dish_liked", "name",
               "address", "phone"]


def _onehot(values):
    vals = np.asarray(values)
    cats, inv = np.unique(vals, return_inverse=True)
    return sp.csr_matrix((np.ones(len(vals)), (np.arange(len(vals)), inv)),
                         shape=(len(vals), len(cats)))


def _multihot(lists):
    m = MultiLabelBinarizer(sparse_output=True).fit_transform(lists)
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


def build_blocks(df):
    phone_prefix = df["phone"].fillna("").str.replace(r"[^0-9 ]", " ", regex=True)
    raw = {
        "location": _onehot(df["location"]),
        "city_area": _onehot(df["listed_in(city)"]),
        "rest_type": _multihot(df["rest_type_list"]),
        "cuisines": _multihot(df["cuisines_list"]),
        "cost": _angle(df["cost_num_mm"]),
        "rating": _angle(df["rate_num_mm"]),
        "votes": _angle(df["votes_num_mm"]),
        "online_order": _onehot(df["online_order"]),
        "book_table": _onehot(df["book_table"]),
        "listing_type": _multihot(df["listed_in(type)_list"]),
        "dish_liked": _tfidf(df["dish_liked"]),
        "name": _tfidf(df["name_clean"]),
        "address": _tfidf(df["address_clean"]),
        "phone": _tfidf(phone_prefix, analyzer="char", ngram=(3, 4)),
    }
    blocks, nonempty = [], []
    for name in BLOCK_NAMES:
        b = normalize(sp.csr_matrix(raw[name], dtype=np.float32), norm="l2", axis=1)
        blocks.append(b.tocsr())
        nonempty.append(np.asarray(b.getnnz(axis=1) > 0, dtype=np.float32))
    return blocks, np.vstack(nonempty).T          # (n_records, n_blocks)


def select(blocks, mask):
    """Concatenate selected blocks and L2-normalise rows -> cosine-ready matrix."""
    chosen = [b for b, m in zip(blocks, mask) if m]
    X = sp.hstack(chosen, format="csr")
    return normalize(X, norm="l2", axis=1).astype(np.float32)


def block_dims(blocks):
    return {n: b.shape[1] for n, b in zip(BLOCK_NAMES, blocks)}
