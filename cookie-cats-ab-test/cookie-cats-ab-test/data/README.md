# Data

This project uses the **Cookie Cats** mobile-game A/B test dataset
(90,189 players randomly assigned to `gate_30` or `gate_40`).

## Schema

| Column | Type | Description |
|---|---|---|
| `userid` | int | Unique player ID (one row per player). |
| `version` | str | `gate_30` (control) or `gate_40` (treatment). |
| `sum_gamerounds` | int | Rounds played in the first 14 days. |
| `retention_1` | bool | Returned 1 day after install. |
| `retention_7` | bool | Returned 7 days after install (**primary metric**). |

## How to obtain it

The notebook loads the data directly from a public raw-CSV URL, so **no manual
download is required** and no data file is committed to this repo:

```python
import pandas as pd
url = ("https://raw.githubusercontent.com/ryanschaub/"
       "Mobile-Games-A-B-Testing-with-Cookie-Cats/master/cookie_cats.csv")
df = pd.read_csv(url)
```

The dataset is also available on Kaggle ("Mobile Games A/B Testing - Cookie Cats").
Raw data files are git-ignored by design (see `.gitignore`).
