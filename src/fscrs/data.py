"""Reading a dataset from CSV or MongoDB and cleaning it with a Schema."""
import os

import numpy as np
import pandas as pd

from fscrs import config


def dataset_name(source):
    """'data/zomato_10k.csv' -> 'zomato_10k'; a plain name is returned unchanged."""
    return os.path.splitext(os.path.basename(str(source)))[0]


def resolve_path(source):
    """Accept a CSV path, or a dataset name looked up as data/<name>.csv."""
    if os.path.exists(str(source)):
        return str(source)
    cand = os.path.join(config.DATA_DIR, f"{source}.csv")
    if os.path.exists(cand):
        return cand
    raise FileNotFoundError(f"dataset not found: {source} (also looked for {cand})")


def read_csv(path, usecols=None, nrows=None):
    """Read every column as text; rows that break the CSV format are skipped."""
    cols = (lambda c: c in usecols) if usecols else None
    return pd.read_csv(path, usecols=cols, nrows=nrows, dtype=str, keep_default_na=True,
                       on_bad_lines="skip", engine="python")


def load_raw(source, schema=None, prefer_mongo=None):
    """Return (raw DataFrame, source label). MongoDB collection <name>_raw is
    used when it exists and MongoDB is reachable; otherwise the CSV file."""
    prefer_mongo = config.USE_MONGO if prefer_mongo is None else prefer_mongo
    name = dataset_name(source)
    if prefer_mongo:
        try:
            from fscrs import mongo
            raw = mongo.read_raw(name)
            if raw is not None:
                return raw, "mongodb"
        except Exception:
            pass
    return read_csv(resolve_path(source), schema.usecols if schema else None), "csv"


def prepare(raw, schema):
    """Clean raw data with the schema's prepare function and add a record id."""
    if schema.prepare is not None:
        df, log = schema.prepare(raw)
    else:
        df, log = raw.reset_index(drop=True).copy(), {"raw_rows": len(raw)}
    if "rid" not in df.columns:
        df = df.reset_index(drop=True)
        df["rid"] = np.arange(len(df))
    return df, log


def load_clean(source, schema, prefer_mongo=None):
    raw, src = load_raw(source, schema, prefer_mongo)
    df, log = prepare(raw, schema)
    log["source"] = src
    return df, log
