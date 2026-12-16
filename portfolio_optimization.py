import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

TICKERS = ["AAPL", "JPM", "XOM", "JNJ", "WMT", "CAT", "NEE", "PLD", "GOOGL", "LIN", "GLD", "TLT"]
START_DATE = "2005-01-01" # early enough to have 10 years of history before the backtest
SHRINKAGE = 0.5 # delta in Brandt eq. 3.23 (0 = pure GMV, 1 = pure equal weight)
VOL_DAYS = 30 # days used for the volatility filter
BACKTEST_MONTHS = 60

# Experiment A: 3 years vs 10 years
# Experiment B: 200-day vs 50-day EMA
EXPERIMENTS = {
    "A: 3yr vs 10yr window (200 EMA)": {"3 years": (756, 200), "10 years": (2520, 200)},
    "B: 200 vs 50 EMA (3yr window)": {"200 EMA": (756, 200), "50 EMA": (756, 50)},
}

# ---- Data ----
prices = yf.download(TICKERS, start=START_DATE, auto_adjust=True, progress=False)["Close"]
prices = prices.dropna()
returns = prices.pct_change().dropna()
print("Data from", prices.index[0].date(), "to", prices.index[-1].date())


def gmv_weights(returns_window):
    """Long-only global minimum variance weights (Markowitz eq. 2.1, no return target)."""
    cov = returns_window.cov().values * 252
    n = len(cov)
    result = minimize(
        lambda w: w @ cov @ w,                       # portfolio variance
        np.ones(n) / n,                              # start from equal weights
        method="SLSQP",
        bounds=[(0, 1)] * n,                         # no short selling
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},  # fully invested
    )
    return result.x


def shrink(gmv):
    """w_shrunk = delta * w0 + (1 - delta) * w_hat, with w0 = 1/N."""
    equal = np.ones(len(gmv)) / len(gmv)
    return SHRINKAGE * equal + (1 - SHRINKAGE) * gmv


def select_assets(date, ema_days):
    past_prices = prices.loc[:date]
    vol = returns.loc[:date].tail(VOL_DAYS).std() * np.sqrt(252)
    low_vol = vol[vol <= vol.median()].index
    ema = past_prices.ewm(span=ema_days, adjust=False).mean().iloc[-1]
    last_price = past_prices.iloc[-1]
    return [t for t in low_vol if last_price[t] > ema[t]]


def get_weights(date, chosen, lookback_days):
    window = returns.loc[:date, chosen].tail(lookback_days)
    gmv = gmv_weights(window)
    equal = np.ones(len(chosen)) / len(chosen)
    return equal, gmv, shrink(gmv)


month_ends = prices.groupby(prices.index.to_period("M")).tail(1).index[:-1]


def backtest(lookback_days, ema_days):
    dates = month_ends[-(BACKTEST_MONTHS + 1):]
    rows = []
    for start, end in zip(dates[:-1], dates[1:]):
        chosen = select_assets(start, ema_days)
        if len(chosen) == 0:   # nothing passed the filters: hold cash
            rows.append({"Equal weight": 0.0, "GMV": 0.0, "Shrunk GMV": 0.0, "Assets": 0})
            continue
        equal, gmv, shrunk = get_weights(start, chosen, lookback_days)
        month = returns.loc[(returns.index > start) & (returns.index <= end), chosen].values
        rows.append({
            "Equal weight": np.prod(1 + month @ equal) - 1,
            "GMV": np.prod(1 + month @ gmv) - 1,
            "Shrunk GMV": np.prod(1 + month @ shrunk) - 1,
            "Assets": len(chosen),
        })
    return pd.DataFrame(rows, index=dates[1:])


def summarize(r):
    ann_return = (1 + r).prod() ** (12 / len(r)) - 1
    ann_vol = r.std() * np.sqrt(12)
    sharpe = r.mean() * 12 / ann_vol
    wealth = (1 + r).cumprod()
    max_drawdown = (wealth / wealth.cummax().clip(lower=1) - 1).min()
    return [f"{ann_return:.2%}", f"{ann_vol:.2%}", f"{sharpe:.2f}", f"{max_drawdown:.2%}"]


# ---- Run both experiments ----
today = prices.index[-1]
for name, variants in EXPERIMENTS.items():
    print("\n" + "=" * 70)
    print("Experiment", name)
    print("=" * 70)
    table = {}
    for label, (lookback_days, ema_days) in variants.items():
        # Current portfolio
        chosen = select_assets(today, ema_days)
        print(f"\n{label}: assets passing filters today: {chosen if chosen else 'none (cash)'}")
        if chosen:
            equal, gmv, shrunk = get_weights(today, chosen, lookback_days)
            weights = pd.DataFrame({"Equal": equal, "GMV": gmv, "Shrunk GMV": shrunk}, index=chosen)
            print((weights * 100).round(1).astype(str) + "%")

        # Backtest
        results = backtest(lookback_days, ema_days)
        for strategy in ["Equal weight", "GMV", "Shrunk GMV"]:
            table[(label, strategy)] = summarize(results[strategy])
        print(f"{label}: average assets held {results['Assets'].mean():.1f}, "
              f"months in cash {(results['Assets'] == 0).sum()} of {len(results)}")

    summary = pd.DataFrame(table, index=["Ann. return", "Ann. volatility", "Sharpe", "Max drawdown"]).T
    print(f"\nBacktest results, last {BACKTEST_MONTHS} months:")
    print(summary)
