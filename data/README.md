# Data

The datasets are not included in this repository. Download them from the original source:

**Zomato Bangalore Restaurants** – Kaggle
https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants

Place the files here with these names:

| File in this folder | Source |
|---|---|
| `zomato_full.csv` | `zomato.csv` from the Kaggle download (about 574 MB) |
| `zomato_10k.csv`  | the first 10,646 rows of `zomato.csv` (the subset used in Paper 1) |

To create `zomato_10k.csv` from the full file:

```python
import pandas as pd
pd.read_csv("data/zomato_full.csv", nrows=10646).to_csv("data/zomato_10k.csv", index=False)
```

Then load it into MongoDB (optional) and run the experiments:

```
python 01_load_to_mongodb.py
python 02_run_experiments.py
```
