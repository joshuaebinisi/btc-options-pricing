# BTC options: Black-Scholes, then Heston

Prices Bitcoin options two ways and checks both against the live Deribit option chain.

1. **Black-Scholes** with Greeks and an implied volatility solver. One volatility number per expiry.
2. **Heston** stochastic volatility, priced from its characteristic function and fit to the whole chain with five parameters.

The point is the one a mentor put to me. Black-Scholes assumes volatility is constant, but the market's implied volatility changes with strike and expiry, so one number cannot price the whole chain. Heston lets variance move and correlate with price, which produces a smile.

![Implied volatility smile, market against Black-Scholes and Heston](docs/smile_fit.png)

## Result (Dec 4 2026 chain, 133 out-of-the-money quotes, 4 expiries)

| Expiry | Days | Black-Scholes RMSE | Heston RMSE |
| --- | --- | --- | --- |
| 2026-12-25 | 21 | 12.97 vol pts | 8.33 |
| 2027-01-29 | 56 | 9.39 | 2.93 |
| 2027-02-26 | 84 | 8.57 | 0.72 |
| 2027-03-26 | 112 | 7.41 | 2.71 |

Fitted Heston parameters: v0 0.672 (82% vol), kappa 3.06, theta 0.136 (37% vol), xi 3.00, rho -0.61. Full table in [docs/results.md](docs/results.md).

## What it shows, and what it does not

- Heston cuts the error a lot for 2 to 4 month expiries, and the negative rho reproduces the downside skew (puts cost more than calls).
- It does worst on the 21-day expiry, where Bitcoin's wings are steeper than a smooth diffusion allows. The fit also pushes xi (vol of vol) to its upper bound of 3, which means the model is stretching to match. Loosening the bound to 6 drops the 21-day error to about 3.9 points but sends kappa to 9, which is not believable. Jumps (a Bates model) are the usual next step.
- The Feller condition fails (2 kappa theta 0.83 against xi squared 9.00), so simulated variance can touch zero. Pricing by characteristic function is not affected, but a Monte Carlo would need care.
- Errors are in-sample, on mid quotes, with zero rates. This is a pricing exercise, not a trading signal or advice.

## Conventions

Deribit quotes BTC option premiums as a fraction of the underlying, so everything is priced per 1 unit of the expiry's forward with zero rates. Strike is k = K / F and time is in years.

## Run it

```
pip install -r requirements.txt
python scripts/run.py                                   # live chain, saves data/snapshot_<date>.json
python scripts/run.py --snapshot data/snapshot_2026-12-04.json
python -m pytest
```

Data comes from Deribit's public API. No account, key or order endpoint is used.

## Tests

Put-call parity, implied volatility round trips, Greeks against finite differences, Heston collapsing to Black-Scholes when volatility of variance is near zero, Heston against a Monte Carlo with a skew, and parameter recovery from the model's own prices.

## Layout

```
btcopt/bs.py        Black-Scholes, Greeks, implied volatility
btcopt/heston.py    characteristic function, Lewis pricing formula, least squares fit
btcopt/deribit.py   public chain fetch and quote selection
scripts/run.py      fetch, fit, chart, results table
```

## Next

Add jumps (Bates), fit by day to see how the parameters move, and compare Heston to a local volatility surface.
