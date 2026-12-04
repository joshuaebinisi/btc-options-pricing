"""Fetch the live Deribit BTC option chain, fit Black-Scholes and Heston, print the errors and save a chart.

    python scripts/run.py            fetch live data, save data/snapshot_<date>.json
    python scripts/run.py --snapshot data/snapshot_2026-12-04.json     rerun on a saved chain
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from btcopt import deribit, heston as h  # noqa: E402
from btcopt.bs import bs_price, implied_vol  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot")
    a = ap.parse_args()
    if a.snapshot:
        snap = json.loads(Path(a.snapshot).read_text())
        now, opts = datetime.fromisoformat(snap["time"]), snap["options"]
    else:
        now, opts = deribit.select(deribit.fetch())
        snap = {"time": now.isoformat(), "options": opts}
        (ROOT / "data").mkdir(exist_ok=True)
        (ROOT / "data" / f"snapshot_{now:%Y-%m-%d}.json").write_text(json.dumps(snap, indent=1))
    expiries = sorted({o["expiry"] for o in opts})
    print(f"chain read {now:%Y-%m-%d %H:%M} UTC, {len(opts)} out-of-the-money quotes, expiries {', '.join(expiries)}")

    # Black-Scholes: one flat volatility per expiry (the best a constant-volatility model can do), vega-weighted like the Heston fit
    flat = {}
    for e in expiries:
        ivs = [o["iv"] for o in opts if o["expiry"] == e]
        atm = min((o for o in opts if o["expiry"] == e), key=lambda o: abs(np.log(o["k"])))
        flat[e] = atm["iv"]  # at-the-money volatility, the number a desk would quote
    p, res = h.fit(opts)
    pb, resb = h.fit(opts, jumps=True)
    print(f"Heston fit: v0={p.v0:.3f} (vol {np.sqrt(p.v0):.0%}), kappa={p.kappa:.2f}, theta={p.theta:.3f} (vol {np.sqrt(p.theta):.0%}), "
          f"xi={p.xi:.2f}, rho={p.rho:+.2f}; Feller 2*kappa*theta={2 * p.kappa * p.theta:.2f} vs xi^2={p.xi**2:.2f}")

    print(f"Bates fit:  v0={pb.v0:.3f}, kappa={pb.kappa:.2f}, theta={pb.theta:.3f}, xi={pb.xi:.2f}, rho={pb.rho:+.2f}; jumps {pb.lam:.1f} a year, "
          f"mean {pb.mu_j:+.2f}, spread {pb.sig_j:.2f}")
    # Out of sample: fit on three expiries, price the fourth. Each model is refit without it, so the held-out chain is never seen.
    hold = []
    for e in expiries:
        train, test = [o for o in opts if o["expiry"] != e], sorted((o for o in opts if o["expiry"] == e), key=lambda o: o["k"])
        tau, k, call = test[0]["tau"], np.array([o["k"] for o in test]), np.array([o["is_call"] for o in test])
        mk = np.array([o["iv"] for o in test])
        errs = []
        for jumps in (False, True):
            pj, _ = h.fit(train, jumps=jumps)
            iv = np.array([float(implied_vol(float(x), float(kk), tau, bool(c))) for x, kk, c in zip(h.heston_price_mixed(k, tau, pj, call), k, call)])
            okj = ~np.isnan(iv)
            errs.append(100 * np.sqrt(np.mean((iv[okj] - mk[okj]) ** 2)))
        hold.append((e, test[0]["days"], errs[0], errs[1]))
        print(f"held out {e}: Heston {errs[0]:.2f}, Bates {errs[1]:.2f}")
    rows, fig = [], plt.figure(figsize=(4.2 * len(expiries), 3.8))
    for i, e in enumerate(expiries):
        os_ = sorted((o for o in opts if o["expiry"] == e), key=lambda o: o["k"])
        k = np.array([o["k"] for o in os_])
        tau = os_[0]["tau"]
        mk = np.array([o["iv"] for o in os_])
        bs_iv = np.full(len(k), flat[e])
        he_iv = np.array([float(implied_vol(float(x), float(kk), tau, o["is_call"]))
                          for x, kk, o in zip(h.heston_price_mixed(k, tau, p, np.array([o["is_call"] for o in os_])), k, os_)])
        ok = ~np.isnan(he_iv)
        ba_iv = np.array([float(implied_vol(float(x), float(kk), tau, o["is_call"]))
                          for x, kk, o in zip(h.heston_price_mixed(k, tau, pb, np.array([o["is_call"] for o in os_])), k, os_)])
        okb = ~np.isnan(ba_iv)
        rms = lambda m, o: 100 * np.sqrt(np.mean((m[o] - mk[o]) ** 2))
        rows.append((e, os_[0]["days"], len(os_), rms(bs_iv, np.ones(len(k), bool)), rms(he_iv, ok), rms(ba_iv, okb),
                     100 * np.max(np.abs(bs_iv - mk)), 100 * np.max(np.abs(he_iv[ok] - mk[ok])), 100 * np.max(np.abs(ba_iv[okb] - mk[okb]))))
        ax = fig.add_subplot(1, len(expiries), i + 1)
        ax.plot(k, 100 * mk, "o", ms=4, color="#444", label="market")
        ax.plot(k, 100 * bs_iv, "--", color="#d55", label="Black-Scholes (flat)")
        ax.plot(k[ok], 100 * he_iv[ok], "-", color="#27a", label="Heston")
        ax.plot(k[okb], 100 * ba_iv[okb], "-", color="#2a7", label="Bates (jumps)")
        ax.set_title(f"{e} ({os_[0]['days']:.0f} days)", fontsize=10)
        ax.set_xlabel("strike / forward")
        if i == 0:
            ax.set_ylabel("implied volatility (%)")
            ax.legend(fontsize=8)
    fig.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs" / "smile_fit.png", dpi=130)

    lines = [f"# BTC options, Black-Scholes against Heston ({now:%Y-%m-%d %H:%M} UTC)", "",
             f"Deribit public chain, {len(opts)} out-of-the-money quotes (puts below the forward, calls above), mid prices. Rates are zero, "
             "prices are fractions of the forward.", "", "## Heston fit", "",
             "| v0 | kappa | theta | xi | rho |", "| --- | --- | --- | --- | --- |",
             f"| {p.v0:.3f} (vol {np.sqrt(p.v0):.0%}) | {p.kappa:.2f} | {p.theta:.3f} (vol {np.sqrt(p.theta):.0%}) | {p.xi:.2f} | {p.rho:+.2f} |", "",
             f"Feller condition (2 kappa theta >= xi^2): {2 * p.kappa * p.theta:.2f} vs {p.xi**2:.2f}, "
             f"{'holds' if 2 * p.kappa * p.theta >= p.xi**2 else 'does not hold, so variance can touch zero'}.", "",
             "## Bates fit (Heston plus jumps)", "",
             "| v0 | kappa | theta | xi | rho | jumps a year | mean jump | jump spread |", "| --- | --- | --- | --- | --- | --- | --- | --- |",
             f"| {pb.v0:.3f} | {pb.kappa:.2f} | {pb.theta:.3f} | {pb.xi:.2f} | {pb.rho:+.2f} | {pb.lam:.1f} | {pb.mu_j:+.2f} | {pb.sig_j:.2f} |", "",
             "## Implied volatility error against the market (volatility points)", "",
             "| Expiry | Days | Quotes | Black-Scholes RMSE | Heston RMSE | Bates RMSE | Black-Scholes worst | Heston worst | Bates worst |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for e, d, n, r1, r2, r3, m1, m2, m3 in rows:
        lines.append(f"| {e} | {d:.0f} | {n} | {r1:.2f} | {r2:.2f} | {r3:.2f} | {m1:.2f} | {m2:.2f} | {m3:.2f} |")
    lines += ["", "## Out of sample: leave one expiry out (RMSE, volatility points)", "",
              "Each model is fit on the other three expiries and priced on the fourth, which it never saw.", "",
              "| Held-out expiry | Days | Heston | Bates |", "| --- | --- | --- | --- |"]
    lines += [f"| {e} | {d:.0f} | {a:.2f} | {b:.2f} |" for e, d, a, b in hold]
    lines += ["", "Black-Scholes uses one flat volatility per expiry, set at the money. Heston uses one set of five parameters for every expiry, and Bates adds three jump parameters (eight in all). More parameters fit better in-sample by construction, so compare out of sample before believing it. "
              "Both are fit to mid quotes, so the errors are in-sample. This is a pricing exercise, not a trading signal.", ""]
    (ROOT / "docs" / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[8:]))


if __name__ == "__main__":
    main()
