"""Command-line tool.

    fscrs load       --dataset data/zomato_10k.csv          store raw rows in MongoDB
    fscrs run        --dataset data/zomato_10k.csv --runs 10 full benchmark of the paper
    fscrs figures    [results/<folder>]                     figures, tables and statistics
    fscrs exhaustive --dataset data/zomato_10k.csv --runs 0 1 2
    fscrs query      --dataset data/zomato_10k.csv --id 1024 select, index and answer one query

Add --no-mongo to any command to work from CSV only.
"""
import argparse
import sys

from fscrs import config, presets


def _common(p):
    p.add_argument("--dataset", default="data/zomato_10k.csv",
                   help="CSV path, or a name looked up as data/<name>.csv")
    p.add_argument("--preset", default="zomato", choices=sorted(presets.PRESETS))
    p.add_argument("--no-mongo", action="store_true", help="read CSV only; do not use MongoDB")
    p.add_argument("--mongo-uri", default=config.MONGO_URI)
    p.add_argument("--results", default=None, help="results folder (default: ./results)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fscrs", description="FSCRS: attribute selection and "
                                 "DBSCAN cluster indexing for MongoDB document collections")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("load", help="store a CSV dataset in MongoDB (<name>_raw)")
    _common(p)

    p = sub.add_parser("run", help="full benchmark: all methods, seeded runs")
    _common(p)
    p.add_argument("--runs", type=int, default=config.N_RUNS)
    p.add_argument("--run-ids", type=int, nargs="+", help="run only these run numbers (0-based)")
    p.add_argument("--quick", action="store_true", help="2 short runs, for testing the setup")

    p = sub.add_parser("figures", help="figures, tables and tests from a results folder")
    p.add_argument("folder", nargs="?", default=None)
    p.add_argument("--results", default=None)

    p = sub.add_parser("exhaustive", help="evaluate every attribute subset")
    _common(p)
    p.add_argument("--runs", type=int, nargs="+", default=[0], help="run numbers (0-based)")

    p = sub.add_parser("query", help="select attributes, build the index, answer one query")
    _common(p)
    p.add_argument("--id", type=int, required=True, help="record id (rid) of the query record")
    p.add_argument("-k", type=int, default=config.TOP_K)
    p.add_argument("--optimiser", default="fossa", choices=["fossa", "ga", "pso"])
    p.add_argument("--seed", type=int, default=1)

    a = ap.parse_args(argv)
    if a.results:
        config.update(RESULTS_DIR=a.results)
    if a.cmd == "figures":
        from fscrs.figures import make_figures
        make_figures(a.folder)
        return 0

    config.update(MONGO_URI=a.mongo_uri, USE_MONGO=not a.no_mongo)
    schema, relevance, bm25_texts = presets.PRESETS[a.preset]

    if a.cmd == "load":
        from fscrs import mongo
        from fscrs.data import dataset_name, read_csv, resolve_path
        if not mongo.available():
            raise SystemExit(f"MongoDB is not reachable at {config.MONGO_URI} - start the MongoDB service.")
        name = dataset_name(a.dataset)
        n = mongo.write_raw(name, read_csv(resolve_path(a.dataset), schema.usecols))
        print(f"Stored {n} raw records in {config.MONGO_DB}.{name}_raw")
    elif a.cmd == "run":
        from fscrs.experiment import run_benchmark
        runs = a.runs
        if a.quick:
            config.update(MAX_ITER=8, POP_SIZE=8)
            runs = 2
        run_benchmark(a.dataset, schema, relevance, bm25_texts, runs=runs,
                      use_mongo=not a.no_mongo, run_ids=a.run_ids)
    elif a.cmd == "exhaustive":
        from fscrs.exhaustive import run_exhaustive
        run_exhaustive(a.dataset, schema, relevance, run_ids=a.runs, use_mongo=not a.no_mongo)
    elif a.cmd == "query":
        from fscrs.api import FSCRS
        m = FSCRS(schema=schema, relevance=relevance,
                  mongo_uri=None if a.no_mongo else a.mongo_uri)
        m.load(a.dataset)
        print("selected blocks:", m.select_attributes(optimiser=a.optimiser, seed=a.seed))
        q = m.build_index()
        print(f"index: {q['n_clusters']} clusters (eps={q['eps']}, MinPts={q['min_samples']})")
        print(m.query(a.id, k=a.k).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
