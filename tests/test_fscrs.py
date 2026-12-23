"""Quick tests on a small synthetic dataset (no download, no MongoDB needed).

Run with:  pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from fscrs import FSCRS, Block, Schema, SameValueRelevance, config, metrics
from fscrs.cli import main as cli_main

SETTINGS = {k: getattr(config, k) for k in dir(config) if k.isupper()}


@pytest.fixture(autouse=True)
def restore_config():
    yield
    config.update(**SETTINGS)


def synthetic(n=300, seed=0):
    """Records belong to 6 groups; city and category follow the group, while
    price (random) and code (unique per record) are noise fields."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 6, n)
    return pd.DataFrame({
        "city": [f"city{x % 3}" for x in g],
        "category": [f"cat{x}" for x in g],
        "price": rng.random(n),                      # unrelated to the group
        "code": [f"id{i:05d} {rng.integers(1e6)}" for i in range(n)],
    })


SCHEMA = Schema(blocks=[Block("city", "city", "onehot"),
                        Block("category", "category", "onehot"),
                        Block("price", "price", "angle"),
                        Block("code", "code", "char_tfidf")],
                show_columns=["city", "category"])


def relevance(df):
    return SameValueRelevance(df, ["city", "category"])


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "toy.csv"
    synthetic().to_csv(p, index=False)
    return str(p)


def test_full_pipeline(csv_path):
    m = FSCRS(schema=SCHEMA, relevance=relevance, mongo_uri=None, RELEVANT_GRADE=2)
    m.load(csv_path)
    assert len(m.df) == 300 and len(m.blocks) == 4
    chosen = m.select_attributes(optimiser="fossa", population=8, iterations=5,
                                 seed=1, n_validation=60)
    assert "category" in chosen and "code" not in chosen and "price" not in chosen
    q = m.build_index()
    assert q["n_clusters"] >= config.MIN_CLUSTERS
    hits = m.query(record_id=0, k=5)
    assert len(hits) == 5 and 0 not in hits["rid"].tolist()
    assert (hits["category"] == m.df.loc[0, "category"]).all()
    res = m.evaluate(k=5)
    assert res["nDCG@k"] > 0.9 and res["records_scored"] < len(m.df)


@pytest.mark.parametrize("opt", ["ga", "pso"])
def test_other_optimisers(csv_path, opt):
    m = FSCRS(schema=SCHEMA, relevance=relevance, mongo_uri=None, RELEVANT_GRADE=2)
    m.load(csv_path)
    chosen = m.select_attributes(optimiser=opt, population=8, iterations=5, seed=2, n_validation=60)
    assert "category" in chosen
    assert m.fitness.nfe <= 8 * (1 + 2 * 5)          # equal evaluation budget


def test_use_attributes_and_errors(csv_path):
    m = FSCRS(schema=SCHEMA, relevance=relevance, mongo_uri=None)
    with pytest.raises(RuntimeError):
        m.select_attributes()                         # load() not called yet
    m.load(csv_path)
    assert m.use_attributes(["city", "category"]) == ["city", "category"]
    with pytest.raises(ValueError):
        m.use_attributes(["colour"])
    with pytest.raises(ValueError):
        Block("x", "x", "unknown-kind")
    with pytest.raises(KeyError):
        config.update(NOT_A_SETTING=1)


def test_metrics_perfect_and_empty():
    grades = np.array([-1, 3, 3, 0, 0])               # record 0 is the query itself
    perfect = metrics.per_query([1, 2], grades, k=2)
    assert perfect["P@k"] == 1 and perfect["nDCG@k"] == pytest.approx(1.0)
    wrong = metrics.per_query([3, 4], grades, k=2)
    assert wrong["P@k"] == 0 and wrong["nDCG@k"] == 0


def test_cli_help(capsys):
    with pytest.raises(SystemExit):
        cli_main(["--help"])
    assert "exhaustive" in capsys.readouterr().out


def test_exhaustive_and_benchmark(csv_path, tmp_path):
    from fscrs.exhaustive import run_exhaustive
    from fscrs.experiment import run_benchmark
    import pandas as pd
    config.update(RESULTS_DIR=str(tmp_path / "results"), N_VAL_QUERIES=50, RELEVANT_GRADE=2,
                  POP_SIZE=6, MAX_ITER=3, KMEANS_K=[6, 8])
    out = run_exhaustive(csv_path, SCHEMA, relevance, run_ids=[0], use_mongo=False)
    ex = pd.read_csv(out)
    assert ex.loc[0, "subsets_evaluated"] == 2 ** 4 - 1
    folder = run_benchmark(csv_path, SCHEMA, relevance, runs=1, use_mongo=False)
    summary = pd.read_csv(f"{folder}/summary.csv", index_col=0)
    assert "FSCRS (Fossa-DBSCAN)" in summary.index
