"""The FSCRS class: the Python interface to the whole pipeline.

    from fscrs import FSCRS, presets

    model = FSCRS(schema=presets.ZOMATO_SCHEMA, relevance=presets.zomato_relevance)
    model.load("data/zomato_10k.csv")
    model.select_attributes(optimiser="fossa", seed=1)
    model.build_index()
    hits = model.query(record_id=1024, k=10)
"""
import time

import numpy as np
import pandas as pd

from fscrs import config, features, metrics, optimizers, retrieval
from fscrs.data import dataset_name, load_raw, prepare

_OPT_NAMES = {"fossa": "Fossa", "ga": "GA", "genetic": "GA", "pso": "PSO"}


class FSCRS:
    """Attribute selection + DBSCAN cluster index for query-by-example retrieval.

    schema    : fscrs.features.Schema describing cleaning and attribute blocks
    relevance : function(clean DataFrame) -> Relevance object (see fscrs.relevance)
    mongo_uri, database : MongoDB connection. Use mongo_uri=None to work from CSV only.
    **settings: any value from fscrs.config, e.g. N_PROBE=5, PARSIMONY=0.02
    """

    def __init__(self, schema, relevance, mongo_uri=config.MONGO_URI,
                 database=config.MONGO_DB, **settings):
        self.schema = schema
        self.relevance_factory = relevance
        config.update(**settings)
        if mongo_uri is None:
            config.update(USE_MONGO=False)
        else:
            config.update(MONGO_URI=mongo_uri, MONGO_DB=database, USE_MONGO=True)
        self.df = self.blocks = self.nonempty = self.rel = None
        self.mask = self.index = self.X = None
        self.val_queries = self.fitness = None
        self.log = {}

    # ------------------------------------------------------------------ data
    def load(self, source, store_in_mongo=True):
        """Read a CSV file (or an existing MongoDB collection), clean it with the
        schema, and build the attribute blocks. With MongoDB available, the raw
        rows are stored in <database>.<name>_raw so later runs read from there."""
        self.name = dataset_name(source)
        raw, src = load_raw(source, self.schema)
        if src == "csv" and store_in_mongo and config.USE_MONGO:
            try:
                from fscrs import mongo
                if mongo.available():
                    mongo.write_raw(self.name, raw)
                    src = "csv (stored in MongoDB)"
            except Exception as e:                       # MongoDB is optional
                print("MongoDB storage skipped:", e)
        self.df, self.log = prepare(raw, self.schema)
        self.log["source"] = src
        self.blocks, self.nonempty = features.build_blocks(self.df, self.schema)
        self.rel = self.relevance_factory(self.df)
        return self

    def _need(self, attr, step):
        if getattr(self, attr) is None:
            raise RuntimeError(f"call {step} first")

    # ------------------------------------------------------------------ selection
    def select_attributes(self, optimiser="fossa", population=None, iterations=None,
                          seed=0, n_validation=None):
        """Search for the attribute blocks that give the best nDCG@k on
        validation queries. Returns the list of selected block names."""
        self._need("df", "load()")
        key = _OPT_NAMES.get(optimiser.lower())
        if key is None:
            raise ValueError(f"optimiser must be one of {sorted(set(_OPT_NAMES))}")
        if population is not None:
            config.update(POP_SIZE=population)
        if iterations is not None:
            config.update(MAX_ITER=iterations)
        rng = np.random.default_rng(seed)
        n_val = n_validation or config.N_VAL_QUERIES
        perm = rng.permutation(len(self.df))
        n_test = int(config.TEST_FRACTION * len(self.df))
        self.test_pool, train_pool = perm[:n_test], perm[n_test:]
        usable = self.rel.usable_queries(train_pool)
        self.val_queries = rng.choice(usable, min(n_val, len(usable)), replace=False)
        self.fitness = optimizers.BlockFitness(self.blocks, self.nonempty, self.val_queries,
                                               self.rel.grades(self.val_queries))
        self.mask, self.best_fitness = optimizers.OPTIMISERS[key](self.fitness, rng)
        self.optimiser = key
        return self.selected_blocks

    def use_attributes(self, names):
        """Skip the search and use a given list of block names."""
        self._need("df", "load()")
        unknown = set(names) - set(self.schema.names)
        if unknown:
            raise ValueError(f"unknown blocks: {sorted(unknown)}")
        self.mask = np.array([n in names for n in self.schema.names], dtype=int)
        return self.selected_blocks

    @property
    def selected_blocks(self):
        if self.mask is None:
            return []
        return [n for n, m in zip(self.schema.names, self.mask) if m]

    # ------------------------------------------------------------------ index
    def build_index(self, seed=0, store_in_mongo=True):
        """Cluster the records on the selected blocks with DBSCAN (parameters
        chosen automatically) and, if MongoDB is available, store the clusters
        in <database>.<name>_clusters."""
        self._need("mask", "select_attributes() or use_attributes()")
        self.X = features.select(self.blocks, self.mask)
        res = retrieval.tune_dbscan(self.X, np.random.default_rng(seed))
        if res is None:
            raise RuntimeError("no DBSCAN setting met the noise/cluster limits; "
                               "try other attributes or widen config.DBSCAN_EPS")
        labels, self.cluster_quality = res
        self.index = retrieval.ClusterIndex(self.X, labels)
        if store_in_mongo and config.USE_MONGO:
            try:
                from fscrs import mongo
                if mongo.available():
                    run_id = time.strftime("%Y%m%d_%H%M%S")
                    n = mongo.write_clusters(self.name, run_id, "FSCRS", self.index.as_documents(),
                                             self.selected_blocks)
                    self.cluster_quality["stored_in_mongodb"] = n
            except Exception as e:
                print("MongoDB cluster storage skipped:", e)
        return self.cluster_quality

    # ------------------------------------------------------------------ query
    def query(self, record_id, k=config.TOP_K, n_probe=None):
        """Return the k records most similar to record_id as a DataFrame."""
        self._need("index", "build_index()")
        n_probe = n_probe or config.N_PROBE
        q = int(record_id)
        idx, _ = self.index.query(q, k, n_probe=n_probe)
        sims = np.asarray(self.X[idx] @ self.X[q].T.toarray()).ravel()
        cols = [c for c in self.schema.show_columns if c in self.df.columns]
        out = self.df.iloc[idx][["rid"] + cols].copy()
        out.insert(1, "similarity", np.round(sims, 4))
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, queries=None, k=config.TOP_K):
        """Mean P@k, R@k, F1@k, MAP@k, nDCG@k, query time and records scored on
        test queries (by default: the held-out records not used for selection)."""
        self._need("index", "build_index()")
        if queries is None:
            queries = self.rel.usable_queries(getattr(self, "test_pool", np.arange(len(self.df))))
        queries = np.asarray(queries)
        grades = self.rel.grades(queries)
        ranked, times, cand = retrieval.time_queries(self.index, queries, k)
        rows = [metrics.per_query(r, g, k) for r, g in zip(ranked, grades)]
        res = pd.DataFrame(rows).mean().rename({"AP@k": "MAP@k"}).to_dict()
        res.update({"queries": len(queries), "time_ms": float(times.mean() * 1000),
                    "records_scored": float(cand.mean())})
        return res
