# BTC options, Black-Scholes against Heston (2026-12-04 15:37 UTC)

Deribit public chain, 133 out-of-the-money quotes (puts below the forward, calls above), mid prices. Rates are zero, prices are fractions of the forward.

## Heston fit

| v0 | kappa | theta | xi | rho |
| --- | --- | --- | --- | --- |
| 0.672 (vol 82%) | 3.06 | 0.136 (vol 37%) | 3.00 | -0.61 |

Feller condition (2 kappa theta >= xi^2): 0.83 vs 9.00, does not hold, so variance can touch zero.

## Bates fit (Heston plus jumps)

| v0 | kappa | theta | xi | rho | jumps a year | mean jump | jump spread |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.739 | 20.00 | 0.069 | 3.00 | -0.68 | 1.2 | -0.35 | 0.44 |

## Implied volatility error against the market (volatility points)

| Expiry | Days | Quotes | Black-Scholes RMSE | Heston RMSE | Bates RMSE | Black-Scholes worst | Heston worst | Bates worst |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-25 | 21 | 32 | 12.97 | 8.33 | 1.92 | 41.25 | 21.83 | 5.27 |
| 2027-01-29 | 56 | 40 | 9.39 | 2.93 | 0.80 | 27.78 | 4.13 | 1.36 |
| 2027-02-26 | 84 | 38 | 8.57 | 0.72 | 0.86 | 22.38 | 1.75 | 1.38 |
| 2027-03-26 | 112 | 23 | 7.41 | 2.71 | 1.40 | 19.89 | 3.25 | 2.11 |

## Out of sample: leave one expiry out (RMSE, volatility points)

Each model is fit on the other three expiries and priced on the fourth, which it never saw.

| Held-out expiry | Days | Heston | Bates |
| --- | --- | --- | --- |
| 2026-12-25 | 21 | 12.83 | 3.78 |
| 2027-01-29 | 56 | 4.08 | 1.11 |
| 2027-02-26 | 84 | 1.03 | 1.15 |
| 2027-03-26 | 112 | 5.07 | 1.82 |

Black-Scholes uses one flat volatility per expiry, set at the money. Heston uses one set of five parameters for every expiry, and Bates adds three jump parameters (eight in all). More parameters fit better in-sample by construction, so compare out of sample before believing it. Both are fit to mid quotes, so the errors are in-sample. This is a pricing exercise, not a trading signal.
