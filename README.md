# WTI Crude Oil Forecasting — econometrics vs machine learning

![Python](https://img.shields.io/badge/python-3-blue)
![Data](https://img.shields.io/badge/data-5%2C000%20trading%20days-lightgrey)
![Models](https://img.shields.io/badge/models-5%20vs%20naive%20benchmark-orange)

Can machine learning **beat a simple benchmark** on oil prices? This project compares ARIMA, Ridge,
Random Forest, XGBoost and an LSTM on 5,000 daily WTI observations, from January 1987 to December 2006.

**Short answer: no.** None of the models beats a naive forecast out of sample, which is consistent with
weak-form market efficiency.

| Family | Models | What they forecast |
|---|---|---|
| **Benchmark** | Last known price, zero return | Next-day price and return |
| **Econometrics** | ARIMA(1,1,0) | Next-day price |
| **Machine learning** | Ridge, Random Forest, XGBoost | Next-day log return |
| **Deep learning** | LSTM | Next-day log return |

> A forecast with an error below 2% looks impressive, until "tomorrow = today" gets the same score.

![ARIMA one-step-ahead forecast](images/arima_forecast.png)

---

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Results](#results)
- [Key takeaways](#key-takeaways)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Design choices and limitations](#design-choices-and-limitations)

## What it does

- **Data preparation** on real trading days only.
- **Time series analysis**: stationarity (ADF), seasonality, ACF and PACF.
- **ARIMA** fitted on the training set, then one-step-ahead forecasts.
- **Feature engineering**: 10 lagged returns, 5 and 20-day moving averages, 20-day volatility.
- **Out-of-sample evaluation** of every model against a naive benchmark.
- **Diagnosis** of the Random Forest failure, with and without price-level features.

## Quick start

```bash
git clone https://github.com/alexisgardy8-design/ML_price_modeling.git
cd ML_price_modeling
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook price_modeling.ipynb
```

The data comes from this [Kaggle dataset](https://www.kaggle.com/datasets/tarique7/daily-crude-price-dataset)
and is included in the repository. LSTM results may vary slightly with the hardware.

## Results

**Next-day price** (test: September 2000 to December 2006)

| Model | MAE ($) | RMSE ($) | MAPE |
|---|---|---|---|
| **Naive (last price)** | **0.685** | **0.907** | **1.76%** |
| ARIMA(1,1,0) | 0.686 | 0.908 | 1.76% |

**Next-day log return** (test: last 20% of the sample, from December 2002)

| Model | MAE | RMSE | Directional accuracy |
|---|---|---|---|
| **Naive (zero return)** | **0.0169** | **0.0217** | n/a |
| LSTM | 0.0172 | 0.0220 | 47.2% |
| Random Forest (no price levels) | 0.0174 | 0.0224 | 50.1% |
| Ridge | 0.0181 | 0.0229 | 47.5% |
| XGBoost | 0.0222 | 0.0282 | 47.8% |
| Random Forest | 0.0704 | 0.0817 | 48.1% |

## Key takeaways

- **Always use a benchmark.** A MAPE of 1.76% means nothing until the naive forecast is measured too.
- **Tree-based models cannot extrapolate.** On 65% of the test days, the 20-day average price was above
  its training maximum. Removing the two price-level features cut the Random Forest error by about 75%.
- **Complexity did not pay off** with past prices as the only information.

## Architecture

```mermaid
flowchart LR
    A[WTI prices<br/>1987-2006] --> B[Cleaning]
    B --> C[Stationarity,<br/>ACF and PACF]
    C --> D[ARIMA on log prices]
    B --> E[Lagged returns, moving<br/>averages, volatility]
    E --> F[Ridge, Random Forest,<br/>XGBoost, LSTM]
    D --> G[Out-of-sample<br/>comparison]
    F --> G
    N[Naive benchmarks] --> G
```

## Project structure

```text
price_modeling.ipynb   full study, from the raw data to the conclusion
data/                  daily WTI prices
images/                figure used in this README
requirements.txt       Python dependencies
```

## Design choices and limitations

Choices a reviewer is likely to ask about:

- **Trading days only.** Filling weekends would create artificial zero returns and flatter the scores.
- **Chronological split.** Scalers are fitted on the training set only, so nothing leaks from the test.
- **No MAPE on returns.** It explodes when the true return is close to zero.
- **One asset, one period, one split.** The conclusion should not be generalised to every market.
- **No external variables**, such as inventories, the US dollar or the futures curve.
- **Single time step for the LSTM**, so it does not fully use its sequential structure.

Possible next steps: forecast volatility instead of returns, add external variables and use walk-forward validation.

---

*Project by Alexis Gardy and Rayan Garch, ESILV. Educational project, not investment advice.*
