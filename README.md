# FSCRS – Fossa-optimised Spatial Clustering Retrieval System

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25561584.svg)](https://doi.org/10.5281/zenodo.25561584)

FSCRS is a Python package for **"find records like this one"** retrieval over document
collections stored in MongoDB. It

1. encodes every attribute of a record as a separate, normalised **attribute block**,
2. uses the **Fossa optimisation algorithm** (or a genetic algorithm / binary PSO) to choose the
   blocks that actually define similarity for your data,
3. builds a **DBSCAN cluster index** on the chosen blocks (parameters found automatically) and
   stores the clusters back in MongoDB, and
4. answers each query by ranking only the members of its nearest clusters.

It also contains the complete, seeded benchmark used in our papers: baselines, retrieval
metrics, significance tests and publication figures.

> **PhD research.** This software is part of the PhD work of **Vilas Baburao Khedekar**
> ([ORCID 0000-0003-4229-1937](https://orcid.org/0000-0003-4229-1937)), Department of Computer
> Science and Engineering, MIT School of Computing, MIT Art, Design and Technology University,
> Pune, India, under the guidance of **Dr. Nitin More**.
> Thesis title: *A Clustering Algorithm for Pattern Retrieval Leveraging Machine Learning and
> Not Only Structured Query Language for Redundancy Reduction*.

## Installation

Python 3.10 or newer. From the repository root:

```
pip install .
```

This installs the `fscrs` Python package and the `fscrs` command. MongoDB Community Server is
optional: when it is not running, FSCRS reads and writes CSV files and gives identical results.

## Quick start (Python)

```python
from fscrs import FSCRS, presets

model = FSCRS(schema=presets.ZOMATO_SCHEMA, relevance=presets.zomato_relevance,
              mongo_uri="mongodb://localhost:27017", database="fscrs_db")
model.load("data/zomato_10k.csv")        # clean, merge duplicates, store raw rows
model.select_attributes(optimiser="fossa", population=20, iterations=50, seed=1)
print(model.selected_blocks)              # ['location', 'cuisines', 'cost']
model.build_index()                       # DBSCAN grid search, writes clusters
hits = model.query(record_id=1024, k=10)  # ten most similar restaurants
print(model.evaluate())                   # P@10, R@10, MAP@10, nDCG@10, time, records scored
```

Get the data first (it is not redistributed here): see [`data/README.md`](data/README.md).

## Command line

| Command | What it does |
|---|---|
| `fscrs load --dataset data/zomato_10k.csv` | store the raw rows in MongoDB (`fscrs_db.zomato_10k_raw`) |
| `fscrs run --dataset data/zomato_10k.csv --runs 10` | full benchmark: 8 methods, 10 seeded runs |
| `fscrs run --quick` | 2 short runs, to test the installation |
| `fscrs figures results/zomato_10k_<run-id>` | figures, tables and significance tests |
| `fscrs exhaustive --runs 0 1 2` | evaluate all 2^D − 1 attribute subsets (global-optimum check) |
| `fscrs query --id 1024` | select attributes, build the index and answer one query |

Add `--no-mongo` to any command to work from CSV only. `fscrs <command> --help` lists all options.

## Using your own data

Describe how each column is encoded and what a relevant answer is:

```python
from fscrs import FSCRS, Block, Schema, SameValueRelevance

schema = Schema(blocks=[
    Block("brand", "brand", "onehot"),        # one category per record
    Block("tags", "tags", "multihot"),        # comma-separated list
    Block("rating", "rating", "angle"),       # number scaled to [0, 1]
    Block("title", "title", "tfidf"),         # free text
    Block("sku", "sku", "char_tfidf"),        # short codes
])
model = FSCRS(schema=schema,
              relevance=lambda df: SameValueRelevance(df, ["brand", "category"]),
              RELEVANT_GRADE=2)
model.load("products.csv")
model.select_attributes()
model.build_index()
```

For a more detailed rule, subclass `fscrs.Relevance` and implement `grades()`; the Zomato rule
in `src/fscrs/presets.py` is a complete example. A runnable version is in
[`examples/own_dataset_example.py`](examples/own_dataset_example.py).

## Repository layout

```
src/fscrs/
  api.py           FSCRS class (load, select_attributes, build_index, query, evaluate)
  cli.py           the `fscrs` command
  config.py        all default settings (budget, DBSCAN grid, k, ...)
  data.py          reading CSV / MongoDB
  features.py      Block, Schema and the five block encoders
  relevance.py     Relevance base class, SameValueRelevance
  presets.py       Zomato schema, cleaning steps and relevance rule
  optimizers.py    Fossa, genetic algorithm, binary PSO (equal evaluation budget)
  retrieval.py     full scan, BM25, K-Means and DBSCAN cluster index
  metrics.py       P@k, R@k, F1@k, MAP@k, nDCG@k
  mongo.py         raw collection and cluster database in MongoDB
  experiment.py    the seeded benchmark (`fscrs run`)
  exhaustive.py    global-optimum check (`fscrs exhaustive`)
  figures.py       figures, tables and statistics (`fscrs figures`)
tests/             pytest tests on a small synthetic dataset
examples/          zomato_example.py, own_dataset_example.py
results/           one time-stamped folder per benchmark run
01_...04_*.py      the original commands, kept working (they call `fscrs`)
```

## Results used in the papers

| Folder | What it is |
|---|---|
| `results/zomato_10k_20261211_144159/` | final 10-run benchmark (9,582 test queries); figures and tables in `paper/` |
| `results/zomato_10k_20261211_133326/` | 2-run check of the pipeline before the full run (not reported) |
| `results/exhaustive_zomato_10k.csv` | all 16,383 attribute subsets for the 10 runs (global-optimum check) |

These results were produced with the code tagged **`paper1-submission`** in this repository.
Version 1.0.0 reorganised the code into an installable package without changing any algorithm;
a seeded run gives the same numbers with both versions.

## Tests

```
pip install .[test]
pytest -q
```

## Rules we follow

- No result is typed into code; every number is read from a file in `results/`.
- Results folders are never deleted; if a run is repeated, the reason is noted in `results/RUN_LOG.txt`.

## Citation and licence

Please cite the software using [`CITATION.cff`](CITATION.cff). Version 1.0.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.25561584. Released under the MIT licence
([`LICENSE.txt`](LICENSE.txt)).
