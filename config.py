"""Central configuration for FSCRS v2 experiments.

Every experiment setting lives here so the paper's "Experimental Setup"
table can be copied directly from this file.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")

DATASETS = {
    "zomato_10k": os.path.join(DATA_DIR, "zomato_10k.csv"),
    "zomato_full": os.path.join(DATA_DIR, "zomato_full.csv"),
}

# ---------------- MongoDB ----------------
MONGO_URI = "mongodb://localhost:27017"
MONGO_DB = "fscrs_db"
USE_MONGO = True          # falls back to CSV automatically if MongoDB is not reachable

# ---------------- Experiment protocol ----------------
N_RUNS = 10               # independent runs (different random seeds)
TEST_FRACTION = 0.20      # 80% of restaurants -> optimisation queries, 20% -> test queries
N_VAL_QUERIES = 300       # queries (from the 80% part) used inside the fitness function
TOP_K = 10                # evaluation cut-off (P@10, R@10, nDCG@10, MAP@10)

# ---------------- Ground-truth relevance (defined before running any method) ----------------
# grade = [same location] + [cuisine Jaccard >= CUISINE_JACCARD] + [same cost band (COST_BAND_EDGES)]
# a candidate is "relevant" (binary metrics) if grade >= RELEVANT_GRADE
CUISINE_JACCARD = 0.5
COST_BAND_EDGES = [0, 300, 500, 800, 1500, 100000]   # cost for two (INR): budget ... premium
RELEVANT_GRADE = 3

# ---------------- Metaheuristic feature selection (same budget for every optimiser) ----------------
POP_SIZE = 20
MAX_ITER = 50
PARSIMONY = 0.01          # fitness penalty per fraction of feature blocks kept

# ---------------- DBSCAN grid (cosine distance) ----------------
DBSCAN_EPS = [round(0.05 * i, 2) for i in range(1, 13)]   # 0.05 ... 0.60
DBSCAN_MIN_SAMPLES = [2, 3, 4, 5]
MAX_NOISE_FRACTION = 0.40
MIN_CLUSTERS = 5
N_PROBE = 3               # clusters searched per query

# ---------------- K-Means baseline ----------------
KMEANS_K = [20, 40, 60, 80, 100]

# Text vectoriser sizes
TFIDF_MAX_FEATURES = 300
