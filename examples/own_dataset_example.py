"""Using FSCRS on your own data: describe the columns, state what "relevant"
means, and let FSCRS choose the attributes.

This example builds a small product table in memory so it runs without any
download.     python examples/own_dataset_example.py
"""
import numpy as np
import pandas as pd

from fscrs import FSCRS, Block, Schema, SameValueRelevance

# 1. some data (in practice: your CSV file or MongoDB collection)
rng = np.random.default_rng(0)
n = 400
group = rng.integers(0, 8, n)
pd.DataFrame({
    "brand": [f"brand{g % 4}" for g in group],
    "category": [f"category{g}" for g in group],
    "tags": [f"tag{g}, tag{(g + 1) % 8}" for g in group],
    "rating": rng.random(n),                              # already scaled to [0, 1]
    "sku": [f"SKU-{i:06d}" for i in range(n)],            # unique code, should not matter
}).to_csv("products.csv", index=False)

# 2. how each column is encoded
schema = Schema(blocks=[
    Block("brand", "brand", "onehot"),
    Block("category", "category", "onehot"),
    Block("tags", "tags", "multihot"),
    Block("rating", "rating", "angle"),
    Block("sku", "sku", "char_tfidf"),
], show_columns=["brand", "category", "tags"])


# 3. what a relevant answer is: same brand and same category (grade 2 of 2)
def relevance(df):
    return SameValueRelevance(df, ["brand", "category"])


model = FSCRS(schema=schema, relevance=relevance, mongo_uri=None, RELEVANT_GRADE=2)
model.load("products.csv")
# The tag pair already identifies brand + category here, so FSCRS may keep tags alone.
print("Selected:", model.select_attributes(optimiser="fossa", population=10, iterations=10))
model.build_index()
print(model.query(record_id=0, k=5).to_string(index=False))
print({k: round(v, 3) for k, v in model.evaluate(k=5).items()})
