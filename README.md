# Shrinkage in Mean-Variance Optimization

A Python backtest that tests whether **shrinkage** makes minimum-variance portfolios more reliable.

Built by Rachan Korada for the Independent Study and Mentorship (ISM) program at Wakeland High School, mentored by Dr. Christoph Frey.

## The idea

Markowitz's mean-variance optimization needs inputs that nobody actually knows, so they get estimated from noisy historical data. The optimizer then treats that noise as real information and makes extreme bets. Shrinkage pulls those extreme weights back toward a simple, stable target, here an equal-weight portfolio (Brandt, "Portfolio Choice Problems").

## What the program does

1. Downloads daily prices since 2005 for 12 assets (10 stocks, gold, and long-term Treasury bonds) using `yfinance`.
2. Each month, keeps only assets with below-median 30-day volatility whose price is above their exponential moving average (EMA).
3. Builds three portfolios:
   - **Equal weight:** 1/N in each asset
   - **GMV:** long-only global minimum variance, solved with SciPy's SLSQP
   - **Shrunk GMV:** `w = δ · (1/N) + (1 − δ) · w_GMV`, with δ = 0.5
4. Backtests all three over the last 60 months with monthly rebalancing and no look-ahead.
5. Runs two experiments:
   - **A:** 3-year vs. 10-year estimation window (200-day EMA)
   - **B:** 200-day vs. 50-day EMA filter (3-year window)

For each setup it prints today's weights and the annual return, volatility, Sharpe ratio, and maximum drawdown.

## How to run

```bash
pip install -r requirements.txt
python portfolio_optimization.py
```

## References

- Brandt, M. W. (2010). Portfolio choice problems. *Handbook of Financial Econometrics*, Vol. 1, 269–336.
- Ledoit, O., & Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *Journal of Portfolio Management*, 30(4), 110–119.
- Jagannathan, R., & Ma, T. (2003). Risk reduction in large portfolios: Why imposing the wrong constraints helps. *Journal of Finance*, 58(4), 1651–1683.
- Scheuch, C., Voigt, S., Weiss, P., & Frey, C. (2024). *Tidy Finance with Python*.

*For research and education only. Not investment advice.*
