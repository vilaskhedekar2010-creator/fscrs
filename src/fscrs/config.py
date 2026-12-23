"""Default settings for FSCRS.

These are the values used for every result in the paper. They can be changed
for one session through the FSCRS class (keyword arguments) or the command-line
options; the modules read them at call time.
"""
import os

# ---------------- Folders (relative to the working directory) ----------------
DATA_DIR = os.path.join(os.getcwd(), "data")
RESULTS_DIR = os.path.join(os.getcwd(), "results")

# ---------------- MongoDB ----------------
MONGO_URI = "mongodb://localhost:27017"
MONGO_DB = "fscrs_db"
USE_MONGO = True          # falls back to CSV automatically if MongoDB is not reachable

# ---------------- Experiment protocol ----------------
N_RUNS = 10               # independent runs (different random seeds)
TEST_FRACTION = 0.20      # 80% of records -> optimisation queries, 20% -> test queries
N_VAL_QUERIES = 300       # queries (from the 80% part) used inside the fitness function
TOP_K = 10                # evaluation cut-off (P@10, R@10, nDCG@10, MAP@10)
RELEVANT_GRADE = 3        # a record is "relevant" (binary metrics) if grade >= this value

# ---------------- Zomato preset: ground-truth relevance ----------------
# grade = [same location] + [cuisine Jaccard >= CUISINE_JACCARD] + [same cost band (COST_BAND_EDGES)]
CUISINE_JACCARD = 0.5
COST_BAND_EDGES = [0, 300, 500, 800, 1500, 100000]   # cost for two (INR): budget ... premium

# ---------------- Metaheuristic attribute selection (same budget for every optimiser) ----------------
POP_SIZE = 20
MAX_ITER = 50
PARSIMONY = 0.01          # fitness penalty per fraction of attribute blocks kept

# ---------------- DBSCAN grid (cosine distance) ----------------
DBSCAN_EPS = [round(0.05 * i, 2) for i in range(1, 13)]   # 0.05 ... 0.60
DBSCAN_MIN_SAMPLES = [2, 3, 4, 5]
MAX_NOISE_FRACTION = 0.40
MIN_CLUSTERS = 5
N_PROBE = 3               # clusters searched per query

# ---------------- K-Means baseline ----------------
KMEANS_K = [20, 40, 60, 80, 100]

# ---------------- Text vectoriser size ----------------
TFIDF_MAX_FEATURES = 300


def update(**settings):
    """Change settings for the current session, e.g. update(POP_SIZE=30)."""
    g = globals()
    for k, v in settings.items():
        if k not in g or not k.isupper():
            raise KeyError(f"unknown FSCRS setting: {k}")
        g[k] = v
