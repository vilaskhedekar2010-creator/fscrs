"""Exhaustive check of the attribute-block search space.

With D blocks there are 2^D - 1 non-empty subsets. For small D (14 in the
paper: 16,383 subsets) all of them can be evaluated, which shows whether the
optimisers reached the true optimum of the fitness function.

Command line:  fscrs exhaustive --dataset data/zomato_10k.csv --runs 0 1 2
Output:        results/exhaustive_<dataset>.csv
"""
import itertools
import os
import time

import numpy as np
import pandas as pd

from fscrs import config, features, optimizers
from fscrs.data import dataset_name, load_clean
from fscrs.experiment import split_queries

MAX_BLOCKS = 20          # 2^20 subsets is already about a million evaluations


def run_exhaustive(source, schema, relevance, run_ids=(0,), use_mongo=True):
    df, _ = load_clean(source, schema, prefer_mongo=use_mongo)
    blocks, nonempty = features.build_blocks(df, schema)
    names = schema.names
    rel = relevance(df)
    D = len(blocks)
    if D > MAX_BLOCKS:
        raise SystemExit(f"{D} blocks give {2 ** D - 1:,} subsets: too many to enumerate")
    rows = []
    for run in run_ids:
        _, _, val_q = split_queries(rel, len(df), run)      # identical to `fscrs run`
        fit = optimizers.BlockFitness(blocks, nonempty, val_q, rel.grades(val_q))
        t0 = time.time()
        results = []
        for mask in itertools.product([0, 1], repeat=D):
            if sum(mask) == 0:
                continue
            results.append((fit(np.array(mask)), mask))
        results.sort(key=lambda r: r[0])
        best_f, best_mask = results[0]
        chosen = [b for b, m in zip(names, best_mask) if m]
        rows.append({"run": run, "subsets_evaluated": len(results), "global_best_fitness": best_f,
                     "global_best_blocks": ";".join(chosen),
                     "second_best_fitness": results[1][0],
                     "second_best_blocks": ";".join(b for b, m in zip(names, results[1][1]) if m),
                     "time_s": time.time() - t0})
        print(f"run {run}: global optimum {best_f:.4f} {chosen}  ({time.time() - t0:.0f}s)")

    out = os.path.join(config.RESULTS_DIR, f"exhaustive_{dataset_name(source)}.csv")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)
    return out
