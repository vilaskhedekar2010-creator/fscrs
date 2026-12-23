"""Ready-made settings for the Zomato Bangalore restaurant data used in the paper.

    from fscrs import FSCRS, presets
    model = FSCRS(schema=presets.ZOMATO_SCHEMA, relevance=presets.zomato_relevance)

Cleaning steps (each step's record count is logged):
  1. load raw CSV (or MongoDB collection)
  2. drop malformed rows (review text spilled into new rows by broken CSV quoting)
  3. drop records without name, location or cuisines
  4. clean fields (rating, cost, votes, lists)
  5. merge duplicate listings of the same restaurant (same name + address)
"""
import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

from fscrs import config
from fscrs.features import Block, Schema
from fscrs.relevance import Relevance

ZOMATO_COLUMNS = ["url", "address", "name", "online_order", "book_table", "rate", "votes",
                  "phone", "location", "rest_type", "dish_liked", "cuisines",
                  "approx_cost(for two people)", "listed_in(type)", "listed_in(city)"]


def _split_list(s):
    if not isinstance(s, str):
        return []
    return sorted({t.strip().lower() for t in s.split(",") if t.strip()})


def _parse_rate(s):
    if not isinstance(s, str):
        return np.nan
    m = re.match(r"^\s*(\d(?:\.\d)?)\s*/\s*5\s*$", s)
    return float(m.group(1)) if m else np.nan


def _parse_cost(s):
    if not isinstance(s, str):
        return np.nan
    s = s.replace(",", "").strip()
    return float(s) if s.isdigit() else np.nan


def zomato_clean(df, log=None):
    log = log if log is not None else {}
    log["raw_rows"] = len(df)

    ok = df["online_order"].isin(["Yes", "No"]) & df["book_table"].isin(["Yes", "No"])
    df = df[ok].copy()
    log["after_malformed_removed"] = len(df)

    df = df.dropna(subset=["name", "location", "cuisines"])
    log["after_missing_key_fields"] = len(df)

    df["rate_num"] = df["rate"].map(_parse_rate)
    df["cost_num"] = df["approx_cost(for two people)"].map(_parse_cost)
    df["votes_num"] = pd.to_numeric(df["votes"], errors="coerce")
    for col in ["rest_type", "cuisines", "dish_liked", "listed_in(type)"]:
        df[col + "_list"] = df[col].map(_split_list)
    df["name_clean"] = df["name"].str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.strip()
    df["address_clean"] = df["address"].fillna("").str.lower()

    # merge duplicate listings: same restaurant appears once per listing category
    key = df["name_clean"] + "||" + df["address_clean"]
    df["_key"] = key
    agg = {c: "first" for c in df.columns if c not in ("_key", "listed_in(type)_list")}
    agg["listed_in(type)_list"] = lambda s: sorted({t for lst in s for t in lst})
    df = df.groupby("_key", sort=False).agg(agg).reset_index(drop=True)
    log["unique_restaurants"] = len(df)

    # missing numeric values -> median (flag kept for transparency)
    df["rate_missing"] = df["rate_num"].isna().astype(int)
    df["rate_num"] = df["rate_num"].fillna(df["rate_num"].median())
    df["cost_num"] = df["cost_num"].fillna(df["cost_num"].median())
    df["votes_num"] = df["votes_num"].fillna(0)
    log["rate_imputed"] = int(df["rate_missing"].sum())

    # Min-Max normalisation of numeric attributes
    for c in ["rate_num", "cost_num", "votes_num"]:
        v = df[c].astype(float)
        if c == "votes_num":
            v = np.log1p(v)
        df[c + "_mm"] = (v - v.min()) / (v.max() - v.min() + 1e-12)

    df["cost_band"] = pd.cut(df["cost_num"], config.COST_BAND_EDGES, labels=False,
                             include_lowest=True).astype(int)
    df["location"] = df["location"].str.strip().str.lower()
    df["listed_in(city)"] = df["listed_in(city)"].fillna("unknown").str.strip().str.lower()
    df["phone_digits"] = df["phone"].fillna("").str.replace(r"[^0-9 ]", " ", regex=True)
    df = df.reset_index(drop=True)
    df["rid"] = np.arange(len(df))
    return df, log


ZOMATO_SCHEMA = Schema(
    blocks=[
        Block("location", "location", "onehot"),
        Block("city_area", "listed_in(city)", "onehot"),
        Block("rest_type", "rest_type_list", "multihot"),
        Block("cuisines", "cuisines_list", "multihot"),
        Block("cost", "cost_num_mm", "angle"),
        Block("rating", "rate_num_mm", "angle"),
        Block("votes", "votes_num_mm", "angle"),
        Block("online_order", "online_order", "onehot"),
        Block("book_table", "book_table", "onehot"),
        Block("listing_type", "listed_in(type)_list", "multihot"),
        Block("dish_liked", "dish_liked", "tfidf"),
        Block("name", "name_clean", "tfidf"),
        Block("address", "address_clean", "tfidf"),
        Block("phone", "phone_digits", "char_tfidf"),
    ],
    prepare=zomato_clean,
    usecols=ZOMATO_COLUMNS,
    id_column="name",
    show_columns=["name", "location", "cuisines", "approx_cost(for two people)"],
)


class ZomatoRelevance(Relevance):
    """grade(q, d) = [same location] + [cuisine Jaccard >= tau] + [same cost band]   (0..3)"""

    def __init__(self, df):
        super().__init__(df)
        self.C = MultiLabelBinarizer().fit_transform(df["cuisines_list"]).astype(np.float32)
        self.size = self.C.sum(1)
        self.loc = df["location"].to_numpy()
        self.band = df["cost_band"].to_numpy()

    def grades(self, q_idx):
        q_idx = np.asarray(q_idx)
        inter = self.C[q_idx] @ self.C.T
        union = self.size[q_idx][:, None] + self.size[None, :] - inter
        jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        g = ((self.loc[q_idx][:, None] == self.loc[None, :]).astype(np.int8)
             + (jac >= config.CUISINE_JACCARD).astype(np.int8)
             + (self.band[q_idx][:, None] == self.band[None, :]).astype(np.int8))
        g[np.arange(len(q_idx)), q_idx] = -1
        return g


def zomato_relevance(df):
    """Factory used by FSCRS: builds the relevance rule from the cleaned data."""
    return ZomatoRelevance(df)


def zomato_bm25_texts(df):
    """Text used by the BM25 baseline for the Zomato data."""
    cols = ["name_clean", "location", "rest_type", "cuisines", "dish_liked", "listed_in(city)"]
    return (df[cols].fillna("").astype(str).agg(" ".join, axis=1)
            + " costband" + df["cost_band"].astype(str)).str.lower().tolist()


PRESETS = {"zomato": (ZOMATO_SCHEMA, zomato_relevance, zomato_bm25_texts)}
