# Stock Watch

Can what people say about companies predict which stocks go up or down, well enough to beat simply holding the S&P 500? This project builds the data and the tests to answer that honestly.

**So far, the answer is no.** After 31 logged attempts, no model has reliably beaten the S&P 500 fund (SPY), and none has shown skill that can be told apart from luck.

![Where each model ended among 1,000 random stock pickers](docs/img/random_pickers.png)

Each account starts with $500 on January 3, 2023 and runs to January 17, 2025, on data the models were not fitted to. The best model here ended at $751. It beat 95% of random pickers, but the S&P 500 fund reached $801.

## How the results are kept honest

- **The plan came first.** The periods, trading rules, costs and what counts as evidence were written down before any result ([docs/model_plan.md](docs/model_plan.md)).
- **No looking ahead.** Every timestamp is in UTC, and data is split by time, never shuffled.
- **A locked holdout.** Data from January 21, 2025 on is locked, and no model has earned a look at it.
- **Every attempt is logged**, including the failures (`stockwatch/model_runs.csv`).
- **Hard baselines.** Models must beat SPY, equal weighting and 95% of random stock pickers, after costs.

## What has been tried

| Inputs | Result |
| --- | --- |
| Recent returns, volatility and volume | Best so far, but behind SPY |
| Counts of SEC filings and earnings-day moves | Helped on the years fitted, not on new years |
| Words in 18,600 earnings releases | A faint signal in 2018 and 2019 that later disappeared |
| Boosted trees, overnight moves, market stress | Within luck |

These inputs are prices and text written by the companies. Readers for news and social media posts are built, but models using them are still to be tested.

## The code

Python, pandas, NumPy, PyArrow and scikit-learn. `stockwatch/` has one module per data source or step, and `tests/` has over 700 unit tests that run without a network connection.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m unittest
```

On Mac or Linux, use `.venv/bin/python`. To download data, copy `.env.example` to `.env` and add your own keys.

This is a snapshot of a private working repository. Downloaded prices, news and posts are left out, so the results cannot be rebuilt from this repository alone. Some comments and the plan mention files that are not included.

This is a research project, not investment advice.
