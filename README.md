# BTC options: Black-Scholes, then Heston

Prices Bitcoin options two ways and checks both against the live Deribit option chain.

1. **Black-Scholes** with Greeks and an implied volatility solver. One volatility number per expiry.
2. **Heston** stochastic volatility, priced from its characteristic function and fit to the whole chain with five parameters.
3. **Bates**, which is Heston plus Merton jumps in the price (three more parameters), fit the same way.

The point is the one a mentor put to me. Black-Scholes assumes volatility is constant, but the market's implied volatility changes with strike and expiry, so one number cannot price the whole chain. Heston lets variance move and correlate with price, which produces a smile.

![Implied volatility smile, market against Black-Scholes and Heston](docs/smile_fit.png)

## Result (Dec 4 2026 chain, 133 out-of-the-money quotes, 4 expiries)

In-sample error against the market, in implied volatility points (RMSE):

| Expiry | Days | Black-Scholes | Heston | Bates |
| --- | --- | --- | --- | --- |
| 2026-12-25 | 21 | 12.97 | 8.33 | 1.92 |
| 2027-01-29 | 56 | 9.39 | 2.93 | 0.80 |
| 2027-02-26 | 84 | 8.57 | 0.72 | 0.86 |
| 2027-03-26 | 112 | 7.41 | 2.71 | 1.40 |

Out of sample, fitting on three expiries and pricing the fourth the model never saw:

| Held-out expiry | Days | Heston | Bates |
| --- | --- | --- | --- |
| 2026-12-25 | 21 | 12.83 | 3.78 |
| 2027-01-29 | 56 | 4.08 | 1.11 |
| 2027-02-26 | 84 | 1.03 | 1.15 |
| 2027-03-26 | 112 | 5.07 | 1.82 |

Heston fit: v0 0.672 (82% vol), kappa 3.06, theta 0.136 (37% vol), xi 3.00, rho -0.61. Bates fit: jumps about 1.2 a year with a mean of -0.35 (a 30% drop) and spread 0.44, rho -0.68. Full tables in [docs/results.md](docs/results.md).

## What it shows, and what it does not

- Heston cuts the error a lot for 2 to 4 month expiries, and the negative rho reproduces the downside skew (puts cost more than calls).
- Heston does worst on the 21-day expiry, where Bitcoin's wings are steeper than a smooth diffusion allows. Adding jumps fixes most of that, 8.3 to 1.9 in-sample and 12.8 to 3.8 out of sample. Jumps matter most at short expiries, which fits how a jump is a large move over a short window.
- Bates is not better everywhere. At 84 days Heston is as good or slightly better, and extra parameters always fit better in-sample, which is why the held-out table is the one to trust.
- Some fitted parameters sit on their bounds. Heston's xi (vol of vol) is at 3, and Bates also has kappa at 20 and xi at 3, so the fit is stretching and the individual parameters are not well pinned down. The prices are more reliable than the parameters.
- The Feller condition fails (2 kappa theta 0.83 against xi squared 9.00), so simulated variance can touch zero. Pricing by characteristic function is not affected, but a Monte Carlo would need care.
- One chain on one day, mid quotes, zero rates. A pricing exercise, not a trading signal or advice.

## Conventions

Deribit quotes BTC option premiums as a fraction of the underlying, so everything is priced per 1 unit of the expiry's forward with zero rates. Strike is k = K / F and time is in years.

## Run it

```
pip install -r requirements.txt
python scripts/run.py                                   # live chain, saves data/snapshot_<date>.json
python scripts/run.py --snapshot data/snapshot_2026-12-04.json
python -m pytest
```

The fit runs the least squares for Heston and Bates and then repeats it with each expiry held out, so a full run takes about five minutes. The tests take about twenty seconds.

Data comes from Deribit's public API. No account, key or order endpoint is used.

## Tests

Put-call parity, implied volatility round trips, Greeks against finite differences, Heston collapsing to Black-Scholes when volatility of variance is near zero, Heston and Bates against Monte Carlo simulations, Bates with no jumps equal to Heston and keeping the forward a martingale, and parameter recovery from the model's own prices.

## Layout

```
btcopt/bs.py        Black-Scholes, Greeks, implied volatility
btcopt/heston.py    Heston and Bates characteristic function, Lewis pricing formula, least squares fit
btcopt/deribit.py   public chain fetch and quote selection
scripts/run.py      fetch, fit, chart, results table
```

## Next

Fit by day to see how the parameters move, and compare Heston to a local volatility surface.
