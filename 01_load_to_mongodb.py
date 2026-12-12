"""Load a raw dataset CSV into MongoDB (database fscrs_db, collection <dataset>_raw).

Usage:  python 01_load_to_mongodb.py                 (zomato_10k)
        python 01_load_to_mongodb.py --dataset zomato_full

Raw rows are stored exactly as read, so the preprocessing counts reported by
02_run_experiments.py are identical whether data comes from MongoDB or CSV.
"""
import argparse

from fscrs import mongo
from fscrs.data import load_raw

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="zomato_10k")
args = ap.parse_args()

if not mongo.available():
    raise SystemExit("MongoDB is not reachable at mongodb://localhost:27017 - start the MongoDB service.")
df = load_raw(args.dataset)
n = mongo.write_raw(args.dataset, df)
print(f"Stored {n} raw records in fscrs_db.{args.dataset}_raw")
