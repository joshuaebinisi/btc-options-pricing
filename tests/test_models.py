import numpy as np

from btcopt import bs, heston as h


def test_put_call_parity_and_bounds():
    k, tau, s = 0.9, 0.25, 0.6
    c, p = bs.bs_price(k, tau, s, True), bs.bs_price(k, tau, s, False)
    assert abs((c - p) - (1 - k)) < 1e-12
    assert 0 < p < k and 0 < c < 1


def test_implied_vol_round_trips_and_rejects_impossible_prices():
    for k, tau, s, call in [(0.8, 0.3, 0.55, False), (1.2, 0.1, 0.9, True), (1.0, 1.0, 0.4, True)]:
        px = float(bs.bs_price(k, tau, s, call))
        assert abs(bs.implied_vol(px, k, tau, call) - s) < 1e-7
    assert np.isnan(bs.implied_vol(0.0, 1.2, 0.2, True))  # worth nothing: no volatility reproduces it
    assert np.isnan(bs.implied_vol(1.5, 1.2, 0.2, True))  # a call can never cost more than the forward


def test_greeks_match_finite_differences():
    k, tau, s = 1.05, 0.2, 0.7
    g = bs.greeks(k, tau, s)
    eps = 1e-5
    assert abs(g["vega"] - (bs.bs_price(k, tau, s + eps) - bs.bs_price(k, tau, s - eps)) / (2 * eps)) < 1e-6
    assert abs(g["theta"] - (bs.bs_price(k, tau - eps, s) - bs.bs_price(k, tau + eps, s)) / (2 * eps)) < 1e-4


def test_heston_collapses_to_black_scholes_when_variance_is_constant():
    p = h.HestonParams(v0=0.36, kappa=2.0, theta=0.36, xi=0.05, rho=0.0)
    k = np.array([0.8, 0.95, 1.0, 1.1, 1.3])
    assert np.max(np.abs(h.heston_call(k, 0.5, p) - bs.bs_price(k, 0.5, 0.6))) < 2e-4


def test_heston_matches_monte_carlo_with_a_smile():
    p = h.HestonParams(v0=0.3, kappa=2.0, theta=0.3, xi=0.8, rho=-0.6)
    tau, n, steps = 0.5, 40000, 200
    rng = np.random.default_rng(3)
    dt = tau / steps
    x, v = np.zeros(n), np.full(n, p.v0)
    for _ in range(steps):
        z1 = rng.standard_normal(n)
        z2 = p.rho * z1 + np.sqrt(1 - p.rho**2) * rng.standard_normal(n)
        vp = np.maximum(v, 0)
        x += -0.5 * vp * dt + np.sqrt(vp * dt) * z1
        v += p.kappa * (p.theta - vp) * dt + p.xi * np.sqrt(vp * dt) * z2
    s = np.exp(x)
    for k in (0.8, 1.0, 1.2):
        mc = np.maximum(s - k, 0).mean()
        assert abs(h.heston_call(k, tau, p)[0] - mc) < 0.01


def test_negative_rho_skews_the_smile_down_to_the_left():
    p = h.HestonParams(v0=0.3, kappa=2.0, theta=0.3, xi=1.0, rho=-0.7)
    iv = h.heston_iv(np.array([0.8, 1.0, 1.2]), 0.5, p, True)
    assert iv[0] > iv[1] > iv[2]


def test_fit_recovers_parameters_from_its_own_prices():
    true = h.HestonParams(v0=0.25, kappa=3.0, theta=0.35, xi=0.9, rho=-0.5)
    opts = []
    for tau in (0.15, 0.4):
        for k in np.linspace(0.75, 1.3, 9):
            call = bool(k >= 1)
            px = float(h.heston_price(k, tau, true, call)[0])
            opts.append({"k": float(k), "tau": tau, "is_call": call, "price": px, "iv": bs.implied_vol(px, k, tau, call)})
    p, res = h.fit(opts)
    assert res.cost < 1e-9
    assert abs(p.rho - true.rho) < 0.1 and abs(p.v0 - true.v0) < 0.05


def test_bates_with_no_jumps_is_heston_and_keeps_the_forward_a_martingale():
    base = h.HestonParams(v0=0.3, kappa=2.0, theta=0.3, xi=0.8, rho=-0.6)
    nojump = h.BatesParams(**base.__dict__, lam=0.0, mu_j=-0.1, sig_j=0.2)
    k = np.array([0.8, 1.0, 1.2])
    assert np.max(np.abs(h.heston_call(k, 0.4, nojump) - h.heston_call(k, 0.4, base))) < 1e-12
    jump = h.BatesParams(**base.__dict__, lam=3.0, mu_j=-0.15, sig_j=0.25)
    assert abs(h.char_fn(-1j, 0.4, jump) - 1.0) < 1e-9  # E[S_T / F] = 1
    assert h.heston_call(np.array([1e-6]), 0.4, jump)[0] > 0.999  # a call that is nearly free to exercise is worth the forward


def test_bates_matches_monte_carlo_with_jumps():
    p = h.BatesParams(v0=0.2, kappa=2.0, theta=0.2, xi=0.5, rho=-0.5, lam=2.0, mu_j=-0.12, sig_j=0.2)
    tau, n, steps = 0.4, 60000, 160
    rng = np.random.default_rng(5)
    dt = tau / steps
    kbar = np.exp(p.mu_j + 0.5 * p.sig_j**2) - 1.0
    x, v = np.zeros(n), np.full(n, p.v0)
    for _ in range(steps):
        z1 = rng.standard_normal(n)
        z2 = p.rho * z1 + np.sqrt(1 - p.rho**2) * rng.standard_normal(n)
        vp = np.maximum(v, 0)
        nj = rng.poisson(p.lam * dt, n)
        jump = nj * p.mu_j + np.sqrt(nj) * p.sig_j * rng.standard_normal(n)
        x += (-0.5 * vp - p.lam * kbar) * dt + np.sqrt(vp * dt) * z1 + jump
        v += p.kappa * (p.theta - vp) * dt + p.xi * np.sqrt(vp * dt) * z2
    s = np.exp(x)
    for k in (0.8, 1.0, 1.25):
        assert abs(h.heston_call(k, tau, p)[0] - np.maximum(s - k, 0).mean()) < 0.008


def test_jump_fit_beats_heston_when_the_data_has_jumps():
    true = h.BatesParams(v0=0.15, kappa=2.0, theta=0.2, xi=0.5, rho=-0.4, lam=4.0, mu_j=-0.1, sig_j=0.2)
    opts = []
    for tau in (0.06, 0.25):
        for k in np.linspace(0.7, 1.4, 11):
            call = bool(k >= 1)
            px = float(h.heston_price(k, tau, true, call)[0])
            opts.append({"k": float(k), "tau": tau, "is_call": call, "price": px, "iv": bs.implied_vol(px, k, tau, call)})
    _, r_h = h.fit(opts)
    _, r_b = h.fit(opts, jumps=True)
    assert r_b.cost < r_h.cost * 0.5
