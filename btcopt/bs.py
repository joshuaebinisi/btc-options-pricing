"""Black-Scholes (Black-76 form) in forward-normalized units.

Everything is priced per 1 unit of the forward F, with zero rates and no dividends, which is how Deribit quotes BTC options
(the premium is a fraction of the underlying). Moneyness is k = K / F and time is in years.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1d2(k, tau, sigma):
    sd = sigma * np.sqrt(tau)
    d1 = (-np.log(k) + 0.5 * sd * sd) / sd
    return d1, d1 - sd


def bs_price(k, tau, sigma, is_call=True):
    """Option price as a fraction of the forward."""
    k, tau, sigma = np.asarray(k, float), np.asarray(tau, float), np.asarray(sigma, float)
    d1, d2 = _d1d2(k, tau, sigma)
    call = norm.cdf(d1) - k * norm.cdf(d2)
    return call if is_call else call - 1.0 + k  # put-call parity with zero rates


def bs_vega(k, tau, sigma):
    """Price change per 1.00 (100 points) of volatility, as a fraction of the forward."""
    d1, _ = _d1d2(np.asarray(k, float), np.asarray(tau, float), np.asarray(sigma, float))
    return norm.pdf(d1) * np.sqrt(tau)


def greeks(k, tau, sigma, is_call=True):
    """Delta, gamma, vega and theta per year, all in forward-normalized units (multiply by F for dollars)."""
    d1, d2 = _d1d2(np.asarray(k, float), np.asarray(tau, float), np.asarray(sigma, float))
    delta = norm.cdf(d1) if is_call else norm.cdf(d1) - 1.0
    gamma = norm.pdf(d1) / (sigma * np.sqrt(tau))  # per unit of F, normalized by F
    vega = norm.pdf(d1) * np.sqrt(tau)
    theta = -norm.pdf(d1) * sigma / (2 * np.sqrt(tau))
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def implied_vol(price, k, tau, is_call=True, lo=1e-4, hi=10.0):
    """The volatility that reproduces `price`, or nan when the price is outside the no-arbitrage range."""
    intrinsic = max((1.0 - k) if is_call else (k - 1.0), 0.0)
    if not (intrinsic + 1e-12 < price < (1.0 if is_call else k) - 1e-12):
        return float("nan")
    f = lambda s: float(bs_price(k, tau, s, is_call)) - price
    if f(lo) > 0 or f(hi) < 0:
        return float("nan")
    return brentq(f, lo, hi, xtol=1e-10)
