"""Heston stochastic volatility model, priced from its characteristic function.

    dS/S = sqrt(v) dW1,   dv = kappa (theta - v) dt + xi sqrt(v) dW2,   corr(dW1, dW2) = rho

Zero rates, so S is the forward. Constant volatility (Black-Scholes) cannot match a smile because real implied volatility moves
with strike and time. Here v0 is today's variance, theta the long-run variance, kappa how fast it reverts, xi the volatility of
variance and rho the link between price and variance (negative rho tilts the smile down to the left).
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .bs import bs_price, bs_vega, implied_vol

_U = np.linspace(1e-6, 200.0, 8001)  # integration grid for the Lewis formula


@dataclass
class HestonParams:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def as_array(self):
        return np.array([self.v0, self.kappa, self.theta, self.xi, self.rho])

    @classmethod
    def from_array(cls, a):
        return cls(*[float(x) for x in a])


@dataclass
class BatesParams(HestonParams):
    """Heston plus Merton jumps in the price. lam is the expected number of jumps a year, and each jump multiplies the price by
    exp(J) with J normal(mu_j, sig_j squared). The jump drift is compensated so the forward stays a martingale."""
    lam: float = 0.0
    mu_j: float = 0.0
    sig_j: float = 0.1

    def as_array(self):
        return np.array([self.v0, self.kappa, self.theta, self.xi, self.rho, self.lam, self.mu_j, self.sig_j])


def char_fn(u, tau, p):
    """E[exp(i u ln(S_T / S_0))] using the 'little trap' form, which stays stable for long maturities."""
    u = np.asarray(u, complex)
    b = p.kappa - p.rho * p.xi * 1j * u
    d = np.sqrt(b * b + p.xi**2 * (1j * u + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * tau)
    c = (p.kappa * p.theta / p.xi**2) * ((b - d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
    dd = ((b - d) / p.xi**2) * (1 - e) / (1 - g * e)
    out = np.exp(c + dd * p.v0)
    lam = getattr(p, "lam", 0.0)
    if lam:
        kbar = np.exp(p.mu_j + 0.5 * p.sig_j**2) - 1.0
        out = out * np.exp(lam * tau * (np.exp(1j * u * p.mu_j - 0.5 * p.sig_j**2 * u * u) - 1.0 - 1j * u * kbar))
    return out


def heston_call(k, tau, p):
    """Call price as a fraction of the forward (Lewis 2000 formula), vectorized over the strikes in `k` = K / F."""
    k = np.atleast_1d(np.asarray(k, float))
    phi = char_fn(_U - 0.5j, tau, p)
    x = -np.log(k)[:, None]  # ln(F / K)
    integrand = np.real(np.exp(1j * _U[None, :] * x) * phi[None, :]) / (_U[None, :] ** 2 + 0.25)
    return 1.0 - np.sqrt(k) / np.pi * np.trapezoid(integrand, _U, axis=1)


def heston_price(k, tau, p, is_call=True):
    c = heston_call(k, tau, p)
    return c if is_call else c - 1.0 + np.atleast_1d(np.asarray(k, float))


def heston_iv(k, tau, p, is_call=True):
    """Heston prices expressed as Black-Scholes implied volatilities, so the two models can be compared on one scale."""
    k = np.atleast_1d(np.asarray(k, float))
    px = np.atleast_1d(heston_price(k, tau, p, is_call))
    return np.array([implied_vol(x, kk, tau, bool(is_call)) for x, kk in zip(px, k)])


BOUNDS = ([1e-4, 0.05, 1e-4, 0.05, -0.99], [4.0, 20.0, 4.0, 3.0, 0.99])
BATES_BOUNDS = ([1e-4, 0.05, 1e-4, 0.05, -0.99, 0.0, -0.6, 0.01], [4.0, 20.0, 4.0, 3.0, 0.99, 20.0, 0.3, 0.8])


def fit(options, start=None, jumps=False):
    """Fit the five Heston parameters to every option at once.

    `options` is a list of dicts with k (K / F), tau (years), is_call, price (fraction of F). The error is the price gap divided
    by Black-Scholes vega at the market implied volatility, which is close to an implied volatility gap, so deep out-of-the-money
    quotes do not drown the ones near the money. Returns (params, result) where result is the scipy result."""
    k = np.array([o["k"] for o in options])
    tau = np.array([o["tau"] for o in options])
    call = np.array([o["is_call"] for o in options])
    px = np.array([o["price"] for o in options])
    iv = np.array([o["iv"] for o in options])
    w = 1.0 / np.maximum(bs_vega(k, tau, iv), 1e-6)

    def resid(a):
        p = (BatesParams if jumps else HestonParams).from_array(a)
        out = np.empty(len(px))
        for t in np.unique(tau):
            m = tau == t
            out[m] = heston_price_mixed(k[m], t, p, call[m])
        return (out - px) * w

    cls, bounds = (BatesParams, BATES_BOUNDS) if jumps else (HestonParams, BOUNDS)
    extra = [[2.0, -0.1, 0.15], [0.5, -0.2, 0.3], [5.0, -0.05, 0.1]] if jumps else [[], [], []]
    starts = [start.as_array()] if start is not None else [
        [0.4, 2.0, 0.4, 1.0, -0.3] + extra[0], [0.2, 1.0, 0.3, 0.6, -0.5] + extra[1], [0.6, 4.0, 0.5, 1.5, 0.0] + extra[2]]
    scale = [0.2, 1.0, 0.2, 0.5, 0.3] + ([2.0, 0.1, 0.1] if jumps else [])
    best = None
    for s in starts:
        r = least_squares(resid, np.clip(s, bounds[0], bounds[1]), bounds=bounds, x_scale=scale, max_nfev=300)
        if best is None or r.cost < best.cost:
            best = r
    return cls.from_array(best.x), best


def heston_price_mixed(k, tau, p, is_call):
    c = heston_call(k, tau, p)
    return np.where(is_call, c, c - 1.0 + k)
