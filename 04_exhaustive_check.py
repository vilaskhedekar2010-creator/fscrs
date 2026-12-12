"""Exhaustive check of the feature-block search space.

With 14 feature blocks there are 2^14 - 1 = 16,383 non-empty subsets, so the
true optimum of the fitness function can be found by enumerating all of them.
This verifies whether Fossa / GA / PSO reached the global optimum and lets the
paper report what fraction of the search space each optimiser needed.

Usage:  python 04_exhaustive_check.py --runs 0 1 2      (run indices, same seeds as 02)
Output: results/exhaustive_<dataset>.csv
"""
import argparse, itertools, os, time

import numpy as np
import pandas as pd

import config
from fscrs import features, optimizers
from fscrs.data import load_clean
from fscrs.relevance import Relevance

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="zomato_10k")
ap.add_argument("--runs", type=int, nargs="+", default=[0])
ap.add_argument("--no-mongo", action="store_true")
args = ap.parse_args()

df, _ = load_clean(args.dataset, prefer_mongo=not args.no_mongo)
blocks, nonempty = features.build_blocks(df)
rel = Relevance(df)
D = len(blocks)
rows = []
for run in args.runs:
    # identical query sampling to 02_run_experiments.py
    rng = np.random.default_rng(1000 + run)
    perm = rng.permutation(len(df))
    n_test = int(config.TEST_FRACTION * len(df))
    test_pool, train_pool = perm[:n_test], perm[n_test:]
    rel.usable_queries(test_pool)
    val_q = rng.choice(rel.usable_queries(train_pool),
                       min(config.N_VAL_QUERIES, len(train_pool)), replace=False)
    fit = optimizers.BlockFitness(blocks, nonempty, val_q, rel.grades(val_q))
    t0 = time.time()
    results = []
    for mask in itertools.product([0, 1], repeat=D):
        if sum(mask) == 0:
            continue
        results.append((fit(np.array(mask)), mask))
    results.sort(key=lambda r: r[0])
    best_f, best_mask = results[0]
    rank_of = lambda f: 1 + sum(1 for r in results if r[0] < f - 1e-12)
    chosen = [b for b, m in zip(features.BLOCK_NAMES, best_mask) if m]
    rows.append({"run": run, "subsets_evaluated": len(results), "global_best_fitness": best_f,
                 "global_best_blocks": ";".join(chosen),
                 "second_best_fitness": results[1][0],
                 "second_best_blocks": ";".join(b for b, m in zip(features.BLOCK_NAMES, results[1][1]) if m),
                 "time_s": time.time() - t0})
    print(f"run {run}: global optimum {best_f:.4f} {chosen}  ({time.time() - t0:.0f}s)")

out = os.path.join(config.RESULTS_DIR, f"exhaustive_{args.dataset}.csv")
os.makedirs(config.RESULTS_DIR, exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print("saved", out)
