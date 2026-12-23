"""MongoDB helpers: raw restaurant collection and the cluster database (CDB)."""
import datetime as dt

from fscrs import config


def _db(timeout_ms=1500):
    from pymongo import MongoClient
    client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=timeout_ms)
    client.admin.command("ping")
    return client[config.MONGO_DB]


def available():
    try:
        _db()
        return True
    except Exception:
        return False


def write_raw(name, df):
    db = _db()
    coll = db[f"{name}_raw"]
    coll.drop()
    docs = df.where(df.notna(), None).to_dict(orient="records")
    for i in range(0, len(docs), 2000):
        coll.insert_many(docs[i:i + 2000])
    return coll.count_documents({})


def read_raw(name):
    db = _db()
    coll = db[f"{name}_raw"]
    if coll.estimated_document_count() == 0:
        return None
    import pandas as pd
    return pd.DataFrame(list(coll.find({}, {"_id": 0})))


def write_clusters(name, run_id, method, clusters, feature_blocks):
    """Store the cluster database CDB = {(C_k, mu_k, I_k, R_k, M_k)} (paper Eq. 7)."""
    db = _db()
    coll = db[f"{name}_clusters"]
    coll.delete_many({"run_id": run_id, "method": method})
    now = dt.datetime.now(dt.timezone.utc)
    docs = []
    for k, c in clusters.items():
        docs.append({
            "run_id": run_id, "method": method, "cluster_id": int(k),
            "centroid": [float(x) for x in c["centroid"]],
            "feature_subset": list(feature_blocks),
            "record_ids": [int(r) for r in c["members"]],
            "metadata": {"created_at": now, "version": 1, "n_records": len(c["members"])},
        })
    if docs:
        coll.insert_many(docs)
    return len(docs)
