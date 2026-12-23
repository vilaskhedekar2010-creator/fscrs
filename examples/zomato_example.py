"""The workflow shown in the paper (Section 2.3), on the Zomato data.

Before running: place data/zomato_10k.csv as described in data/README.md and
install the package with `pip install .` from the repository root.
MongoDB is used if it is running on localhost; otherwise everything works from CSV.

    python examples/zomato_example.py
"""
from fscrs import FSCRS, presets

model = FSCRS(schema=presets.ZOMATO_SCHEMA, relevance=presets.zomato_relevance,
              mongo_uri="mongodb://localhost:27017", database="fscrs_db")
model.load("data/zomato_10k.csv")        # clean, merge duplicates, store raw rows
print("Preprocessing:", model.log)

model.select_attributes(optimiser="fossa", population=20, iterations=50, seed=1)
print("Selected blocks:", model.selected_blocks)          # ['location', 'cuisines', 'cost']

quality = model.build_index()                              # DBSCAN grid search, writes clusters
print(f"Index: {quality['n_clusters']} clusters, eps={quality['eps']}, "
      f"MinPts={quality['min_samples']}, noise={quality['noise_fraction']:.1%}")

hits = model.query(record_id=1024, k=10)                   # ten most similar restaurants
print(model.df.loc[1024, ["name", "location", "cuisines", "approx_cost(for two people)"]].to_string())
print(hits.to_string(index=False))

print("Evaluation on held-out queries:", {k: round(v, 3) for k, v in model.evaluate().items()})
