"""Data loading and preprocessing for the Zomato restaurant dataset.

Steps (each step's record count is logged for the paper's preprocessing table):
  1. load raw CSV (or MongoDB collection)
  2. drop malformed rows (review text spilled into new rows by broken CSV quoting)
  3. clean fields (rating, cost, votes, lists)
  4. merge duplicate listings of the same restaurant (same name + address)
"""
import re
import numpy as np
import pandas as pd

import config

USECOLS = ["url", "address", "name", "online_order", "book_table", "rate", "votes",
           "phone", "location", "rest_type", "dish_liked", "cuisines",
           "approx_cost(for two people)", "listed_in(type)", "listed_in(city)"]


def load_raw(name="zomato_10k", nrows=None):
    path = config.DATASETS[name]
    return pd.read_csv(path, usecols=lambda c: c in USECOLS, nrows=nrows,
                       dtype=str, keep_default_na=True, on_bad_lines="skip",
                       engine="python")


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


def clean(df, log=None):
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

    # Min-Max normalisation of numeric attributes (Eq. 2 of the paper)
    for c in ["rate_num", "cost_num", "votes_num"]:
        v = df[c].astype(float)
        if c == "votes_num":
            v = np.log1p(v)
        df[c + "_mm"] = (v - v.min()) / (v.max() - v.min() + 1e-12)

    df["cost_band"] = pd.cut(df["cost_num"], config.COST_BAND_EDGES, labels=False,
                             include_lowest=True).astype(int)
    df["location"] = df["location"].str.strip().str.lower()
    df["listed_in(city)"] = df["listed_in(city)"].fillna("unknown").str.strip().str.lower()
    df = df.reset_index(drop=True)
    df["rid"] = np.arange(len(df))
    return df, log


def load_clean(name="zomato_10k", prefer_mongo=None):
    """Load from MongoDB if available (paper setting), else from CSV."""
    prefer_mongo = config.USE_MONGO if prefer_mongo is None else prefer_mongo
    raw, source = None, "csv"
    if prefer_mongo:
        try:
            from fscrs import mongo
            raw = mongo.read_raw(name)
            source = "mongodb" if raw is not None else "csv"
        except Exception:
            raw = None
    if raw is None:
        raw = load_raw(name)
    df, log = clean(raw)
    log["source"] = source
    return df, log
