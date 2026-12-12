# FSCRS v2 – Fossa-optimised Spatial Clustering Retrieval System

> **PhD Research – Paper 1**
>
> This repository contains the code and experimental results for the first research paper of the PhD work of
> **Vilas Baburao Khedekar** ([ORCID 0000-0003-4229-1937](https://orcid.org/0000-0003-4229-1937)),
> Department of Computer Science and Engineering, MIT School of Computing,
> MIT Art, Design and Technology University, Pune, India,
> under the guidance of **Dr. Nitin More**.
>
> **PhD thesis title:** *A Clustering Algorithm for Pattern Retrieval Leveraging Machine Learning and Not Only Structured Query Language for Redundancy Reduction*
>
> **Paper:** FSCRS: Fossa-Optimised Attribute Selection and Density-Based Cluster Indexing for Efficient Pattern Retrieval in NoSQL Document Databases (under review)


Clean, reproducible implementation for Paper 1. Every number reported in the
paper must come from a file in `results/` produced by these scripts.

## Results used in the paper

| Folder | What it is |
|---|---|
| `results/zomato_10k_20261211_144159/` | **Final results reported in Paper 1** (10 runs, 9,582 test queries). Figures and tables are in its `paper/` subfolder. |
| `results/zomato_10k_20261211_133326/` | 2-run quick test used to check the pipeline before the full run (not reported). |
| `results/exhaustive_zomato_10k.csv` | Exhaustive enumeration of all 16,383 attribute-block subsets (global-optimum check). |

## Folder layout
```
fscrs_v2/
  config.py                 all experiment settings (copy into the paper's setup table)
  01_load_to_mongodb.py     load raw CSV into MongoDB (fscrs_db)
  02_run_experiments.py     run all methods, N runs, save results
  03_make_figures.py        publication figures, tables, significance tests
  fscrs/
    data.py                 cleaning, malformed-row removal, duplicate merging, Min-Max
    features.py             14 feature blocks (location, cuisines, cost, ...)
    relevance.py            ground-truth relevance (fixed before running methods)
    optimizers.py           Fossa (FOA), GA, binary PSO – equal evaluation budget
    retrieval.py            FullScan, BM25, K-Means, DBSCAN cluster index
    metrics.py              P@k, R@k, F1@k, AP@k, nDCG@k
    mongo.py                MongoDB raw data + cluster database (CDB)
  data/                     zomato_10k.csv, zomato_full.csv
  results/                  one time-stamped folder per experiment run
```

## How to run (VS Code terminal)
```
.venv\Scripts\activate
pip install -r requirements.txt
python 01_load_to_mongodb.py                       # once per dataset
python 02_run_experiments.py --quick               # 2-3 min test
python 02_run_experiments.py                       # full: 10 runs (~20-30 min)
python 02_run_experiments.py --dataset zomato_full # scalability
python 03_make_figures.py                          # figures + tables for the latest results
```

## Methods compared
| Method | Feature selection | Index |
|---|---|---|
| FullScan-All | none | exhaustive cosine |
| FullScan-Fossa | Fossa | exhaustive cosine (ablation: no clustering) |
| BM25 | – | Okapi BM25 text ranking |
| KMeans-All | none | K-Means cluster index |
| DBSCAN-All | none | DBSCAN cluster index (ablation: no selection) |
| GA-DBSCAN | Genetic Algorithm | DBSCAN cluster index |
| PSO-DBSCAN | Binary PSO | DBSCAN cluster index |
| **FSCRS** | **Fossa** | **DBSCAN cluster index** |

## Rules
- Never type a result into code. Results are read only from `results/`.
- Never delete a results folder; note in `results/RUN_LOG.txt` why a run was repeated.
