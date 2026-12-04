"""Read-only Deribit public API: the BTC option chain. No account and no key."""
import json
import re
import urllib.request
from datetime import datetime, timezone

URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option"
MONTHS = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def fetch():
    req = urllib.request.Request(URL, headers={"User-Agent": "btc-options-pricing"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["result"]


def parse_name(name):
    """'BTC-26MAR27-40000-C' -> (expiry datetime at 08:00 UTC, strike, is_call)."""
    m = re.fullmatch(r"BTC-(\d{1,2})([A-Z]{3})(\d{2})-(\d+)-([CP])", name)
    if not m:
        return None
    day, mon, yr, strike, cp = m.groups()
    return datetime(2000 + int(yr), MONTHS[mon], int(day), 8, tzinfo=timezone.utc), float(strike), cp == "C"


def select(rows, min_days=20, max_days=130, max_expiries=4, max_logm=0.45):
    """Out-of-the-money quotes (puts below the forward, calls above) with a two-sided market, for the most-traded expiries.

    Each option is returned with k = K / F, tau in years, the mid price as a fraction of F (Deribit quotes premiums in BTC, so
    that is the quoted number itself) and the Black-Scholes implied volatility of that mid."""
    from .bs import implied_vol
    now = datetime.fromtimestamp(max(r["creation_timestamp"] for r in rows) / 1000, timezone.utc)
    by_exp = {}
    for r in rows:
        info = parse_name(r["instrument_name"])
        if not info or not r.get("bid_price") or not r.get("ask_price"):
            continue
        exp, strike, is_call = info
        days = (exp - now).total_seconds() / 86400
        if not (min_days <= days <= max_days):
            continue
        by_exp.setdefault(exp, []).append((r, strike, is_call, days))
    keep = sorted(by_exp, key=lambda e: -sum(x[0].get("open_interest") or 0 for x in by_exp[e]))[:max_expiries]
    out = []
    for exp in sorted(keep):
        for r, strike, is_call, days in by_exp[exp]:
            fwd = r["underlying_price"]
            k = strike / fwd
            if abs(__import__("math").log(k)) > max_logm or (is_call != (k >= 1.0)):
                continue
            mid = (r["bid_price"] + r["ask_price"]) / 2
            tau = days / 365.25
            iv = implied_vol(mid, k, tau, is_call)
            if iv != iv:
                continue
            out.append({"name": r["instrument_name"], "expiry": exp.strftime("%Y-%m-%d"), "days": days, "tau": tau, "strike": strike,
                        "forward": fwd, "k": k, "is_call": is_call, "price": mid, "iv": iv, "deribit_mark_iv": r.get("mark_iv"),
                        "open_interest": r.get("open_interest")})
    return now, out
