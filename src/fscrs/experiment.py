"""The full benchmark of the paper: all methods, several seeded runs.

Command line:  fscrs run --dataset data/zomato_10k.csv --runs 10

Outputs (results/<dataset>_<timestamp>/):
    per_query.csv        one row per (run, method, query): all metrics + query time
    summary.csv          mean +- SD per method over runs
    clustering.csv       cluster-quality scores per run and clustered method
    selection.csv        blocks selected by each optimiser per run
    convergence.csv      best fitness after every fitness evaluation (per optimiser, run)
    preprocessing.json   record counts after each preprocessing step
    environment.json     Python and library versions, machine info, settings
"""
import datetime as dt
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

from fscrs import config, features, metrics, optimizers, retrieval
from fscrs.data import dataset_name, load_clean


def environment():
    import scipy
    import sklearn
    info = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
            "os": platform.platform(), "processor": platform.processor(),
            "machine": platform.machine()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    return info


def _evaluate(method, index, queries, grade_rows, run, rows, k):
    ranked, times, cand = retrieval.time_queries(index, queries, k)
    for q, r, t, c, g in zip(queries, ranked, times, cand, grade_rows):
        m = metrics.per_query(r, g, k)
        m.update({"run": run, "method": method, "query": int(q), "time_ms": t * 1000,
                  "candidates_scored": int(c)})
        rows.append(m)


def split_queries(rel, n, run):
    """Seeded split used by every command, so runs are comparable."""
    rng = np.random.default_rng(1000 + run)
    perm = rng.permutation(n)
    n_test = int(config.TEST_FRACTION * n)
    test_pool, train_pool = perm[:n_test], perm[n_test:]
    test_q = rel.usable_queries(test_pool)
    val_q = rng.choice(rel.usable_queries(train_pool),
                       min(config.N_VAL_QUERIES, len(train_pool)), replace=False)
    return rng, test_q, val_q


def run_benchmark(source, schema, relevance, bm25_texts=None, runs=None, use_mongo=True,
                  run_ids=None):
    """Run every method for the given runs and write all results. Returns the folder."""
    runs = config.N_RUNS if runs is None else runs
    run_ids = list(range(runs)) if run_ids is None else list(run_ids)
    name = dataset_name(source)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(config.RESULTS_DIR, f"{name}_{stamp}")
    os.makedirs(out, exist_ok=True)
    print(f"Results folder: {out}")

    df, prep_log = load_clean(source, schema, prefer_mongo=use_mongo)
    print("Preprocessing:", prep_log)
    blocks, nonempty = features.build_blocks(df, schema)
    names = schema.names
    prep_log["block_dims"] = features.block_dims(blocks, names)
    json.dump(prep_log, open(os.path.join(out, "preprocessing.json"), "w"), indent=2)
    settings = {k: getattr(config, k) for k in dir(config) if k.isupper() and not k.endswith("DIR")}
    json.dump({**environment(), "config": settings},
              open(os.path.join(out, "environment.json"), "w"), indent=2, default=str)

    rel = relevance(df)
    all_mask = np.ones(len(blocks), dtype=int)
    X_all = features.select(blocks, all_mask)
    bm25 = retrieval.BM25(bm25_texts(df)) if bm25_texts else None
    k = config.TOP_K

    rows, clus_rows, sel_rows, conv_rows = [], [], [], []
    for run in run_ids:
        t_run = time.time()
        rng, test_q, val_q = split_queries(rel, len(df), run)
        test_grades = rel.grades(test_q)
        print(f"\n=== Run {run + 1}: {len(test_q)} test queries, {len(val_q)} validation queries")

        # ---------- attribute-block selection (equal NFE budget) ----------
        fit = optimizers.BlockFitness(blocks, nonempty, val_q, rel.grades(val_q))
        masks = {}
        for oname, opt in optimizers.OPTIMISERS.items():
            fit.reset_counters()
            t0 = time.time()
            mask, f = opt(fit, np.random.default_rng(rng.integers(1e9)))
            masks[oname] = mask
            chosen = [b for b, m in zip(names, mask) if m]
            sel_rows.append({"run": run, "optimiser": oname, "fitness": f, "n_blocks": int(mask.sum()),
                             "blocks": ";".join(chosen), "nfe": fit.nfe,
                             "time_s": time.time() - t0})
            conv_rows += [{"run": run, "optimiser": oname, "nfe": i + 1, "best_fitness": v}
                          for i, v in enumerate(fit.history)]
            print(f"  {oname:5s} fitness={f:.4f} blocks={chosen}")

        # ---------- methods ----------
        X_fossa = features.select(blocks, masks["Fossa"])
        _evaluate("FullScan-All", retrieval.FullScan(X_all), test_q, test_grades, run, rows, k)
        _evaluate("FullScan-Fossa", retrieval.FullScan(X_fossa), test_q, test_grades, run, rows, k)
        if bm25 is not None:
            _evaluate("BM25", bm25, test_q, test_grades, run, rows, k)

        lab, q = retrieval.tune_kmeans(X_all, rng)
        clus_rows.append({"run": run, "method": "KMeans-All", **q})
        _evaluate("KMeans-All", retrieval.ClusterIndex(X_all, lab), test_q, test_grades, run, rows, k)

        for method, mask in [("DBSCAN-All", all_mask), ("GA-DBSCAN", masks["GA"]),
                             ("PSO-DBSCAN", masks["PSO"]), ("FSCRS (Fossa-DBSCAN)", masks["Fossa"])]:
            X = features.select(blocks, mask)
            res = retrieval.tune_dbscan(X, rng)
            if res is None:
                print(f"  {method}: no DBSCAN setting met the constraints -> skipped")
                clus_rows.append({"run": run, "method": method, "n_clusters": 0})
                continue
            lab, q = res
            clus_rows.append({"run": run, "method": method, **q})
            idx = retrieval.ClusterIndex(X, lab)
            _evaluate(method, idx, test_q, test_grades, run, rows, k)
            if method.startswith("FSCRS") and run == run_ids[0] and use_mongo:
                try:
                    from fscrs import mongo
                    if mongo.available():
                        n = mongo.write_clusters(name, stamp, method, idx.as_documents(),
                                                 [b for b, m in zip(names, mask) if m])
                        print(f"  stored {n} clusters in MongoDB ({config.MONGO_DB}.{name}_clusters)")
                except Exception as e:
                    print("  MongoDB cluster storage skipped:", e)
        print(f"  run time {time.time() - t_run:.1f}s")

        # save after every run so nothing is lost if interrupted
        pd.DataFrame(rows).to_csv(os.path.join(out, "per_query.csv"), index=False)
        pd.DataFrame(clus_rows).to_csv(os.path.join(out, "clustering.csv"), index=False)
        pd.DataFrame(sel_rows).to_csv(os.path.join(out, "selection.csv"), index=False)
        pd.DataFrame(conv_rows).to_csv(os.path.join(out, "convergence.csv"), index=False)

    per_q = pd.DataFrame(rows)
    run_means = per_q.groupby(["method", "run"]).mean(numeric_only=True).drop(columns="query")
    summary = run_means.groupby("method").agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.sort_values("nDCG@k_mean", ascending=False)
    summary.to_csv(os.path.join(out, "summary.csv"))
    pd.set_option("display.width", 200)
    print("\n=== Summary (mean over runs) ===")
    print(summary[[c for c in summary.columns if c.endswith("_mean")]].round(4))
    print(f"\nAll results saved in {out}")
    return out
