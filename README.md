# WTI Crude Oil Forecasting: Econometrics vs Machine Learning

Can machine learning beat a simple benchmark on oil prices? This project compares ARIMA, Ridge, Random Forest, XGBoost and an LSTM on 5,000 daily WTI observations (January 1987 to December 2006).

**Short answer: no.** None of the models beats a naive forecast out of sample, which is consistent with weak-form market efficiency.

![ARIMA one-step-ahead forecast](images/arima_forecast.png)

The forecast above looks accurate, but it is almost identical to repeating the last known price. That is why every model is compared with a benchmark.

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

- **Always use a benchmark.** A MAPE of 1.76% looks impressive until the naive forecast gets the same score.
- **Tree-based models cannot extrapolate.** On 65% of the test days, the 20-day average price was above its training maximum. Removing the two price-level features cut the Random Forest error by about 75%.
- **Complexity did not pay off** with past prices as the only information.

## Method

1. Data cleaning, on trading days only
2. Stationarity (ADF), seasonality, ACF and PACF
3. ARIMA fitted on the training set, then one-step-ahead forecasts
4. Features: 10 lagged returns, 5 and 20-day moving averages, 20-day volatility
5. Chronological train / test split, scalers fitted on the training set only
6. Comparison with naive benchmarks

## Run it

```bash
git clone https://github.com/alexisgardy8-design/ML_price_modeling.git
cd ML_price_modeling
pip install -r requirements.txt
jupyter notebook price_modeling.ipynb
```

The data comes from this [Kaggle dataset](https://www.kaggle.com/datasets/tarique7/daily-crude-price-dataset) and is included in the repository. LSTM results may vary slightly with the hardware.

## Limitations

- One asset, one period and a single train / test split.
- No external variables such as inventories, the US dollar or the futures curve.
- The LSTM receives a single time step, so it does not fully use its sequential structure.

## Authors

Alexis Gardy and Rayan Garch, ESILV. Educational project, not investment advice.
