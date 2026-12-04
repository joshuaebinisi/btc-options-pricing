# BTC options, Black-Scholes against Heston (2026-12-04 15:37 UTC)

Deribit public chain, 133 out-of-the-money quotes (puts below the forward, calls above), mid prices. Rates are zero, prices are fractions of the forward.

## Heston fit

| v0 | kappa | theta | xi | rho |
| --- | --- | --- | --- | --- |
| 0.672 (vol 82%) | 3.06 | 0.136 (vol 37%) | 3.00 | -0.61 |

Feller condition (2 kappa theta >= xi^2): 0.83 vs 9.00, does not hold, so variance can touch zero.

## Implied volatility error against the market (volatility points)

| Expiry | Days | Quotes | Black-Scholes RMSE | Heston RMSE | Black-Scholes worst | Heston worst |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-25 | 21 | 32 | 12.97 | 8.33 | 41.25 | 21.83 |
| 2027-01-29 | 56 | 40 | 9.39 | 2.93 | 27.78 | 4.13 |
| 2027-02-26 | 84 | 38 | 8.57 | 0.72 | 22.38 | 1.75 |
| 2027-03-26 | 112 | 23 | 7.41 | 2.71 | 19.89 | 3.25 |

Black-Scholes uses one flat volatility per expiry, set at the money. Heston uses one set of five parameters for every expiry. Both are fit to mid quotes, so the errors are in-sample. This is a pricing exercise, not a trading signal.
