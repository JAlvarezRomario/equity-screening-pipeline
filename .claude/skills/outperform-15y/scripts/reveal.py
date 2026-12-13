"""Step 2 of outperform-15y: the price, once the appraisal is written. Refuses to run before.

    uv run python .claude/skills/outperform-15y/scripts/reveal.py TICKER [--set benchmark]

Reads output/analyses/.work/<TICKER>_appraisal.json (written blind, from the dossier), fetches the latest live price
in US dollars from Yahoo Finance (falling back to the pipeline's stored price if offline, or with `--stored-price`),
and works out the 15-year IRR of each case against the S&P 500's (`returns.py`, one engine), the
chance of beating the index by the bar (`bar()`: MARGIN points plus the country spread; the bear case against the
index's bear case), the highest price that still does, and a verdict. The pipeline's
own AI values and margin of safety are shown last, as a cross-check only. Saves <TICKER>_reveal.json beside it.
The appraisal is never to be edited after this has run (the reveal records its hash).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger  # noqa: E402
import returns  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
SKILL = Path(__file__).resolve().parents[1]
WORK = ROOT / "output" / "analyses" / ".work"
MARGIN = 4.0  # points a year over the S&P 500 base case (user, Dec 10, 2026)
MIN_TARGET = 10.0  # absolute floors under the bar, should the index ever be priced for a low return (user, Dec 11, 2026)
MIN_FLOOR = 4.0  # the bear case is held to the S&P 500's bear case, P10 against P10 (user, Dec 11, 2026)
# The Year-10 gate became a durability gate (1.0x / 0.7x, from 1.5x / 0.85x) at this time; a "fail" written before it
# was judged on the old rule, and `--regate` recomputes it from the same locked figures (user, Dec 11, 2026).
DURABILITY_GATE_AT = pd.Timestamp("2026-12-11T07:44:25Z")
STALE_DAYS = 7
SP_STALE_DAYS = 92
CROSS = ["Ticker", "IV", "IV_Low", "IV_High", "IV_Rate", "MoS", "MoS_Low", "IV_Trap", "IV_Trap_Reason", "On_Lists",
         "IV_1", "IV_2", "IV_Data_1", "IV_Data_2"]  # fmt: skip
PASS_NAMES = {1: "Appraiser", 2: "Sceptic"}
MIN_PEERS = 15
PRICE_JUMP = 0.25  # live against stored price: beyond this, suspect a split or a change of basis


def _num(v) -> float:
    out = pd.to_numeric(v, errors="coerce")
    return float(out) if pd.notna(out) else math.nan


def _q(s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {"p10": math.nan, "p50": math.nan, "p90": math.nan, "n": 0}
    q = s.quantile([0.1, 0.5, 0.9])
    return {"p10": float(q.iloc[0]), "p50": float(q.iloc[1]), "p90": float(q.iloc[2]), "n": int(len(s))}


def peer_multiples(row: pd.Series, universe: pd.DataFrame) -> dict:
    """Today's price / owner earnings (100 / `Owner_Yield`) and price / NAV (100 / `NAV_to_Price`) across the peers:
    the company's industry in its scoring group, or its sector below `MIN_PEERS`. Loss-makers and negative NAVs are
    left out (no multiple). A check on the exit multiple chosen blind; it never changes it."""
    same = universe[universe["Rank_Group"] == row.get("Rank_Group")]
    group, label = same, f"scoring group {row.get('Rank_Group')}"
    for col in ("industry", "sector"):
        v = row.get(col)
        if isinstance(v, str):
            hit = same[same[col] == v]
            if len(hit) >= MIN_PEERS:
                group, label = hit, f"{col} {v}"
                break
    oy = pd.to_numeric(group["Owner_Yield"], errors="coerce")
    nav = pd.to_numeric(group["NAV_to_Price"], errors="coerce")
    return {"peers": label, "p_oe": _q(100 / oy[oy > 0]), "p_nav": _q(100 / nav[nav > 0])}  # both stored in %


def _saved_treasury_yield() -> float:
    """Saved 10-year US Treasury yield (%) from `data/treasury_yield.json`, or NaN when absent."""
    path = ROOT / "data" / "treasury_yield.json"
    if not path.is_file():
        return math.nan
    try:
        return _num(json.loads(path.read_text(encoding="utf-8")).get("yield"))
    except (OSError, ValueError, AttributeError):
        return math.nan


def _pass_base_inputs(data: dict, then: float, rate_then: float, rate_now: float, intrinsic) -> dict:
    """Base-case OE/sh, ROIC 1-5 / 6-10, surplus/sh and growth rates from one pass's JSON assumptions."""
    base = ((data.get("cases") or {}).get("base") or {}) if isinstance(data, dict) else {}
    scale_ps = (lambda v: intrinsic.today(v / then, rate_then, rate_now)) if then > 0 else (lambda _: math.nan)
    oe, surplus = _num(base.get("owner_earnings")), _num(base.get("surplus_net"))
    return {
        "oe_ps": scale_ps(oe) if not math.isnan(oe) else math.nan,
        "surplus_ps": scale_ps(surplus) if not math.isnan(surplus) else math.nan,
        "roic_1_5": _num(base.get("roic_1_5")),
        "roic_6_10": _num(base.get("roic_6_10")),
        "growth": {k: _num(base.get(k)) for k in ("growth_1_5", "growth_6_10", "growth_terminal")},
    }


def ai_passes(
    ticker: str,
    cross: dict,
    rate_now: float,
    price: float,
    row: pd.Series | None = None,
    grade=None,
    checks: dict | None = None,
    spread: float = 0.0,
) -> list[dict]:
    """Each AI value pass at today's exchange rate: its own low / base / high per share (`data/intrinsic.parquet`,
    before the pipeline's guards), the base after the guards (`IV_1`, `IV_2` from `full_analysis.csv`, or computed via
    `intrinsic.guarded_pass` as a fallback when `full_analysis.csv` is stale), its rate, price over each, and its
    base-case assumptions (OE/sh, ROIC, surplus/sh, growth)."""
    path = ROOT / "data" / "intrinsic.parquet"
    if not path.exists():
        return []
    from fq import intrinsic

    hit = pd.read_parquet(path, filters=[("Ticker", "==", ticker)])
    if hit.empty:
        return []
    s = hit.iloc[-1]
    rate_then = _num(s.get("Fin_Rate"))
    then = _num(s.get("Shares_M"))
    shares_now = intrinsic.newest_shares(row) if row is not None else math.nan
    can_guard = (
        row is not None
        and shares_now > 0
        and then > 0
        and abs(shares_now / then - 1) <= intrinsic.SPLIT_JUMP
    )
    facts_then = None
    if can_guard:
        import dossier

        full = dossier.with_findings(row, grade, checks or {})
        full = pd.concat([full, pd.Series({"Treasury_Yield": _saved_treasury_yield(), "Sovereign_Spread": spread})])
        facts_then = intrinsic.facts(full, intrinsic.today(1.0, rate_now, rate_then))

    out = []
    for n, name in PASS_NAMES.items():
        own = {k: intrinsic.today(_num(s.get(f"{k}_{n}")), rate_then, rate_now) for k in ("Low", "Base", "High")}
        guarded = _num(cross.get(f"IV_{n}"))
        rate_used = _num(s.get(f"Rate_{n}"))
        try:
            raw_data = json.loads(s.get(f"Data_{n}") or "{}")
        except (TypeError, ValueError):
            raw_data = {}
        try:
            data = json.loads(cross.get(f"IV_Data_{n}") or "") if cross.get(f"IV_Data_{n}") else raw_data
        except (TypeError, ValueError):
            data = raw_data
        guarded_source = "csv" if not math.isnan(guarded) else "none"
        if math.isnan(guarded) and facts_then is not None and isinstance(raw_data, dict) and raw_data:
            try:
                done = intrinsic.guarded_pass(raw_data, then, facts_then)
                guarded = intrinsic.today(done["Base"], rate_then, rate_now)
                rate_used = done["Rate"]
                data = done["Data"]
                guarded_source = "computed"
            except (TypeError, ValueError, AttributeError):
                pass
        inputs = _pass_base_inputs(data, then, rate_then, rate_now, intrinsic)
        out.append({"pass": name, **{k.lower(): v for k, v in own.items()}, "base_guarded": guarded,
                    "guarded_source": guarded_source, "rate": rate_used,
                    "price_to": {k: price / v if v > 0 else math.nan for k, v in {**own, "Guarded": guarded}.items()},
                    **inputs})  # fmt: skip
    return out


def cross_check(ticker: str, set_name: str) -> dict:
    """The pipeline's own AI values, margin of safety and lists for `ticker` (blank when not there)."""
    path = ROOT / "output" / set_name / "full_analysis.csv"
    if not path.exists():
        return {}
    from pyarrow import csv  # the file has text cells spanning lines

    head = pd.read_csv(path, nrows=0).columns
    cols = [c for c in CROSS if c in head]
    df = csv.read_csv(path, parse_options=csv.ParseOptions(newlines_in_values=True),
                      convert_options=csv.ConvertOptions(include_columns=cols)).to_pandas()  # fmt: skip
    hit = df[df["Ticker"] == ticker]
    return {} if hit.empty else {k: (None if pd.isna(v) else v) for k, v in hit.iloc[0].to_dict().items()}


def _fx_to_usd(currency: str | None) -> float | None:
    """Live USD value of one unit of `currency` (handling minor units like GBp), falling back to saved/table rates."""
    if not currency or currency == "USD":
        return 1.0
    from fq import fx

    base, units = fx.MINOR_UNITS.get(currency, (currency, 1))
    if base == "USD":
        return 1.0 / units
    try:
        import yfinance as yf

        hist = yf.Ticker(f"{base}=X").history(period="5d", interval="1d", auto_adjust=False)
        close = hist["Close"].dropna() if not hist.empty and "Close" in hist else pd.Series(dtype=float)
        if not close.empty and float(close.iloc[-1]) > 0:
            return (1.0 / float(close.iloc[-1])) / units
    except Exception:
        pass
    cache_path = ROOT / "data" / "fx_rates.json"
    if cache_path.is_file():
        try:
            saved = json.loads(cache_path.read_text(encoding="utf-8")).get("rates", {})
            if base in saved and saved[base] > 0:
                return float(saved[base]) / units
        except (OSError, ValueError):
            pass
    rate = fx.FALLBACK_RATES.get(base)
    return (rate / units) if rate else None


def live_price_usd(ticker: str, currency: str | None) -> tuple[float | None, pd.Timestamp | None]:
    """Fetch the latest closing/last price for `ticker` from Yahoo Finance, converted to USD."""
    try:
        import logging

        import yfinance as yf

        logging.getLogger("yfinance").setLevel(logging.ERROR)
        tk = yf.Ticker(ticker)
        hist = tk.history(period="5d", interval="1d", auto_adjust=False)
        quote, quote_at = None, None
        if not hist.empty and "Close" in hist:
            close = hist["Close"].dropna()
            if not close.empty and float(close.iloc[-1]) > 0:
                quote = float(close.iloc[-1])
                quote_at = pd.Timestamp(close.index[-1]).tz_localize(None)
        if quote is None:
            last = tk.fast_info.get("lastPrice")
            if last is not None and float(last) > 0:
                quote = float(last)
                quote_at = pd.Timestamp.now()
        if quote is None:
            return None, None
        rate = _fx_to_usd(currency)
        if rate is None:
            return None, None
        return quote * rate, quote_at
    except Exception:
        return None, None


def _finite(v):
    """JSON without Infinity or NaN (invalid JSON): non-finite floats become null."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    return v


def bar(sp_base: float, sp_bear: float, spread: float) -> tuple[float, float]:
    """The target for the base case and the floor for the bear case, % a year: S&P base + MARGIN (at least
    MIN_TARGET) and the S&P 500's own bear case (at least MIN_FLOOR), each plus the country's sovereign spread over
    the US (`fq.universe.sovereign_spread`, the hurdle the Margin of safety list also adds). The bear case is the
    stock's P10, so it is held to the index's P10, not to its median (user, Dec 11, 2026)."""
    return max(sp_base + MARGIN, MIN_TARGET) + spread, max(sp_bear, MIN_FLOOR) + spread


def regatable(app: dict) -> bool:
    """An appraisal written before the durability gate, with its Year-10 gate written as a fail: that fail was judged
    against 1.5x / 0.85x, so `--regate` may replace it with the gate computed from the same locked figures."""
    at = pd.to_datetime(app.get("written_at"), errors="coerce", utc=True)
    return app["gates"].get("year10") == "fail" and pd.notna(at) and at < DURABILITY_GATE_AT


def lock(prev: dict | None, sha: str, reappraise: bool) -> dict:
    """The appraisal lock. A first reveal records the hash. A later reveal of the same appraisal (a price refresh)
    keeps the first hash and verdict. A changed appraisal stops the reveal unless `reappraise`, which is recorded.
    Returns the fields to store; raises SystemExit on a changed appraisal without `reappraise`."""
    if not prev:
        return {"original_sha256": sha, "original_verdict": None, "edited_after_reveal": False}
    first = prev.get("original_sha256") or prev.get("appraisal_sha256")
    out = {"original_sha256": first, "original_verdict": prev.get("original_verdict") or prev.get("verdict"),
           "edited_after_reveal": bool(prev.get("edited_after_reveal"))}  # fmt: skip
    if first and first != sha and prev.get("appraisal_sha256") != sha:
        if not reappraise:
            sys.exit("The appraisal changed after its reveal (hash differs from the stored one). An appraisal is never "
                     "edited after the price is seen. If this is a deliberate new appraisal, run again with "
                     "--reappraise: the reveal will record edited_after_reveal.")  # fmt: skip
        out["edited_after_reveal"] = True
    return out


def year10_checks(app: dict, gov: list[str], regate: bool = False) -> tuple[str, list[str], dict]:
    """The Year-10 gate as computed on each governing lens, against the one written. A computed "fail" overrides a
    written "pass"; within the tolerance ("near") the written gate stands. With `regate` and an appraisal written
    under the old rule (`regatable`), the written fail is set aside and "near" counts as a pass (the rule's "about").
    Returns (gate, warnings, detail)."""
    written = app["gates"].get("year10")
    if regate and regatable(app):
        written = "pass"
    detail, warns, failed = {}, [], False
    for name in gov:
        status, m = returns.year10_gate(returns.lens(app, name), app["us_inflation_pct"])
        detail[name] = {"status": status, **{k: round(v, 3) for k, v in m.items()}}
        if status == "fail":
            failed = True
            if written == "pass":
                warns.append(f"{name} lens: Year-10 base {m['base']:.2f}x, bear {m['bear']:.2f}x, short of about "
                             f"{returns.YEAR10_BASE:g}x / {returns.YEAR10_BEAR:g}x: the written pass is overridden")  # fmt: skip
    return ("fail" if failed or written == "fail" else "pass"), warns, detail


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ticker")
    ap.add_argument("--set", default="benchmark", choices=["benchmark", "portfolio", "test", "custom"])
    ap.add_argument(
        "--stored-price", action="store_true", help="Use the stored parquet price instead of fetching live."
    )
    ap.add_argument("--reappraise", action="store_true",
                    help="Accept an appraisal that changed after its reveal; recorded as edited_after_reveal.")  # fmt: skip
    ap.add_argument("--reason", choices=["research", "new-report", "user"], default="user",
                    help="Why an appraisal is redone after its reveal (with --reappraise): the pipeline's research "
                         "arrived (`research.py`), a new annual report, or the user's request. Recorded.")  # fmt: skip
    ap.add_argument("--regate", action="store_true",
                    help="For an appraisal written before the durability gate whose Year-10 was written as a fail: "
                         "recompute that gate from the same locked figures under today's rule; recorded as regated.")  # fmt: skip
    a = ap.parse_args()
    t = a.ticker.strip().upper()
    path = WORK / f"{t}_appraisal.json"
    if not path.exists():
        sys.exit(f"No appraisal at {path}. Write it from the dossier first: the price stays hidden until then.")
    raw = path.read_bytes()
    app = json.loads(raw)
    bad = returns.validate(app)
    if bad:
        sys.exit("Appraisal not usable:\n- " + "\n- ".join(bad))
    sha = hashlib.sha256(raw).hexdigest()
    rev_path = WORK / f"{t}_reveal.json"
    try:
        prev = json.loads(rev_path.read_text(encoding="utf-8")) if rev_path.exists() else None
    except (OSError, ValueError):
        prev = None
    locked = lock(prev, sha, a.reappraise)
    if locked["edited_after_reveal"]:  # the latest reason a re-appraisal was made; kept through refreshes
        changed = bool(prev) and prev.get("appraisal_sha256") != sha
        locked["reappraise_reason"] = a.reason if changed else (prev or {}).get("reappraise_reason", "user")

    sp = json.loads((SKILL / "sp500.json").read_text(encoding="utf-8"))
    sp_age = (pd.Timestamp.now() - pd.Timestamp(sp["as_of"])).days
    rows = pd.read_parquet(ROOT / "data" / f"ranked_{a.set}.parquet", filters=[("Ticker", "==", t)])
    if rows.empty:
        sys.exit(f"{t} not in data/ranked_{a.set}.parquet")
    row = rows.iloc[0]
    stored_price = _num(row["currentPrice"])
    dates = [pd.to_datetime(row.get(c), errors="coerce") for c in ("Price_At", "Fetched_At")]
    stored_at = max((d for d in dates if pd.notna(d)), default=pd.NaT)
    price, price_at, price_source = stored_price, stored_at, "stored"
    if not a.stored_price:
        live_p, live_at = live_price_usd(t, row.get("currency"))
        if live_p is not None and not math.isnan(live_p):
            price, price_at, price_source = live_p, live_at, "live"
    age = (pd.Timestamp.now() - price_at).days if pd.notna(price_at) else None

    sp_irr = {k: returns.sp500_irr(sp, k) for k in returns.CASES}
    from fq.universe import sovereign_spread

    spread = sovereign_spread(row.get("country"))
    target, floor = bar(sp_irr["base"], sp_irr["bear"], spread)
    edge = target - sp_irr["base"]  # the simulated edge is the bar: 4 points plus the spread (or more at the floor)
    res = {}
    for name in returns.LENSES:
        view = returns.lens(app, name)
        if view is None:
            continue
        p_base = returns.max_price(view, target, "base")
        p_bear = returns.max_price(view, floor, "bear")
        prices = [x for x in (p_base, p_bear) if not math.isnan(x)]
        res[name] = {"irr": {k: returns.case_irr(view, k, price) for k in returns.CASES},
                     "simulation": returns.simulate(view, sp, price, edge, min_exit=0.2 if name == "nav" else 1.0),
                     "max_price_base_usd": p_base, "max_price_bear_usd": p_bear,
                     "max_buy_price_usd": min(prices) if len(prices) == 2 else math.nan,
                     "price_to_start": price / view["oe_ps0_usd"],
                     "exit_sensitivity": returns.exit_sensitivity(view, price),
                     "implied_growth": {"bar": returns.implied_growth(view, price, target),
                                        "sp500": returns.implied_growth(view, price, sp_irr["base"])}}  # fmt: skip
    gov = returns.governing(app)
    # The winner's curse (Dec 12, 2026): the top of many noisy appraisals is where the noise is most favourable. The
    # base IRR's excess over the bar is pulled toward the cohort's by the share of the cohort's spread that is noise.
    others = [r for r in ledger._reveals() if r.get("ticker") != t]
    nz = ledger.noise(others)
    med_x, sd_x, _ = ledger.cohort_excess(others)
    for name in gov:
        view = returns.lens(app, name)
        shr = ledger.shrink(view, price, res[name]["irr"]["base"], target, nz["sd_log_value_skill"], med_x, sd_x)
        pe = shr.get("price_equivalent", math.nan) if shr else math.nan
        if shr and pe == pe and pe > 0:
            sim = returns.simulate(view, sp, pe, edge, min_exit=0.2 if name == "nav" else 1.0)
            shr["p_edge"] = sim["p_edge"]
        res[name]["shrunk"] = shr
    co_irr = {k: min(res[n]["irr"][k] for n in gov) for k in returns.CASES}  # with both, the lower decides
    p_edge = min(res[n]["simulation"]["p_edge"] for n in gov)
    p_beat = min(res[n]["simulation"]["p_beat"] for n in gov)
    caps = [res[n]["max_buy_price_usd"] for n in gov]
    p_max = math.nan if any(math.isnan(c) for c in caps) else min(caps)  # a lens no price satisfies: none
    shrunk_all = [res[n].get("shrunk") or {} for n in gov]
    shrunk = ({"base_irr": min(s_["base_irr"] for s_ in shrunk_all), "p_edge": min(s_["p_edge"] for s_ in shrunk_all),
               "k": max(s_["k"] for s_ in shrunk_all), "sd_log_value": nz["sd_log_value_skill"]}
              if all("p_edge" in s_ for s_ in shrunk_all) else {})  # fmt: skip
    lead = gov[0]
    path = {"lens": lead, "anchor_end": str(row.get("PeriodEnd_TTM")),
            "cases": ledger.predicted_path(returns.lens(app, lead), price)}  # fmt: skip
    regated = bool(a.regate and regatable(app))
    y10, y10_warns, y10_detail = year10_checks(app, gov, regate=regated)
    gates = {**app["gates"], "year10": y10}
    gates_failed = [g for g, v in gates.items() if v == "fail"]

    if gates_failed:
        verdict = "REJECT"
        why = "failed gate: " + ", ".join(gates_failed)
    elif co_irr["base"] >= target and co_irr["bear"] >= floor:
        verdict = "OUTPERFORM CANDIDATE"
        why = f"base {co_irr['base']:.1f}% >= bar {target:.1f}%; bear {co_irr['bear']:.1f}% >= {floor:.1f}%"
    else:
        verdict = "WATCH"
        why = f"business passes; at ${price:,.4g} the price is above the most that still clears the bar (${p_max:,.4g})"

    cross = cross_check(t, a.set)
    uni_path = next((p for p in (ROOT / "data" / "ranked_benchmark.parquet", ROOT / "data" / f"ranked_{a.set}.parquet")
                     if p.exists()), None)  # fmt: skip
    universe = (pd.read_parquet(uni_path, columns=["Rank_Group", "industry", "sector", "Owner_Yield", "NAV_to_Price"])
                if uni_path else None)  # fmt: skip
    empty = {"p10": math.nan, "p50": math.nan, "p90": math.nan, "n": 0}
    multiples = peer_multiples(row, universe) if universe is not None else {"peers": "none", "p_oe": empty, "p_nav": empty}
    jump = price / stored_price - 1 if price_source == "live" and stored_price > 0 else math.nan
    split_suspected = bool(not math.isnan(jump) and abs(jump) > PRICE_JUMP)
    import dossier  # same folder; the pipeline's findings, to list what is still pending and compute guarded fallback

    grade, checks = dossier.findings(t)
    passes = ai_passes(t, cross, _num(row.get("Fin_Rate")), price, row=row, grade=grade, checks=checks, spread=spread)
    ranks = {k: _num(row.get(k)) for k in ("Value_Score", "Value_Rank", "Quality_Rank", "Rank")}
    thematic = [f for f in ("Compounder", "Asset_Play", "Cannibal", "Dislocation") if row.get(f) == True]  # noqa: E712
    book_ratios = {k: _num(row.get(k)) for k in ("BV_to_Price", "NAV_to_Price", "Dividend_Yield")}
    todo = dossier.pending(t, grade, checks, dossier.load_passes(), "nav" in app)
    after = {"ai_passes": passes, "peer_multiples": multiples, "ranks": ranks, "rank_group": row.get("Rank_Group"),
             "on_lists": cross.get("On_Lists"), "thematic_flags": thematic, "book_ratios": book_ratios}  # fmt: skip
    from fq import intrinsic

    shares_m = intrinsic.newest_shares(row)
    backing = dossier.asset_backing(row, shares_m)  # Graham's asset coverage, after the price (Dec 13, 2026)
    for k, v in (("Price_to_NCAV", backing["ncav_ps"]), ("Price_to_Tangible_Book", backing["tangible_ps"])):
        book_ratios[k] = price / v if v > 0 and price > 0 else math.nan
    excess_ps = _num(row.get("Excess_Cash")) / 1e6 / shares_m if shares_m > 0 and _num(row.get("Excess_Cash")) > 0 else 0.0
    locked["original_verdict"] = locked["original_verdict"] or verdict
    out = {"ticker": t, "set": a.set, "revealed_at": datetime.now().isoformat(timespec="seconds"),
           "appraisal_sha256": sha, **locked, "price_usd": price, "price_at": str(price_at),
           "price_jump_pct": None if math.isnan(jump) else round(jump * 100, 1), "split_suspected": split_suspected,
           "sovereign_spread_pct": spread, "year10": y10_detail, "year10_overridden": bool(y10_warns),
           "regated": regated, "year10_written": app["gates"].get("year10"),
           "price_source": price_source, "stored_price_usd": stored_price,
           "currency": row.get("currency"), "market_cap_usd_bn": _num(row.get("Market Cap")),
           "owner_yield_pipeline_pct": _num(row.get("Owner_Yield")),
           "epv_per_share_yield_pct": _num(row.get("EPV_Per_Share_Yield")),
           "excess_cash_ps_usd": round(excess_ps, 4),
           "surplus_cash_ps_usd_used": returns._surplus(app),
           "sp500_irr": sp_irr,
           "primary_lens": returns.primary(app), "lenses": res, "company_irr": co_irr, "p_edge": p_edge,
           "p_beat": p_beat, "target_irr": target, "bear_floor_irr": floor, "max_buy_price_usd": p_max,
           "price_to_max": price / p_max if p_max and not math.isnan(p_max) else None,
           "verdict": verdict, "why": why, "pending": todo, "shrunk": shrunk, "path": path,
           "method_version": ledger.method_version(), "pipeline_cross_check": {**cross, **after}}  # fmt: skip
    out["first_reveal"] = ledger.first_reveal(prev, out)
    out = _finite(out)
    rev_path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    ledger.append(out)  # append-only: every reveal, refreshes included, stays on record

    print(f"# {row.get('shortName')} ({t}): reveal")
    src_note = (
        f"{price_source}; stored ${stored_price:,.4g}"
        if price_source == "live" and not math.isnan(stored_price)
        else price_source
    )
    print(f"Price ${price:,.4g} (USD, {src_note}; listed in {row.get('currency')}), as of {price_at:%Y-%m-%d}"
          + (f"  ** {age} days old: live fetch unavailable; offer the user `run.bat` prices only, then reveal again **" if age and age > STALE_DAYS else ""))  # fmt: skip
    epv_share = _num(row.get("EPV_Per_Share_Yield"))
    epv_note = f"; share-price owner yield (after financing) {epv_share:.1f}%" if not math.isnan(epv_share) else ""
    cash_note = (
        f"; excess cash ${excess_ps:,.3g}/share ({excess_ps / price:.0%} of price)"
        if excess_ps > 0 and price > 0
        else ""
    )
    stored = " (stored, at the pipeline's price)" if price_source == "live" else ""
    print(
        f"Market cap ${_num(row.get('Market Cap')):,.2f} bn; pipeline owner yield (EV) {_num(row.get('Owner_Yield')):.1f}%{epv_note}{cash_note}{stored}"
    )
    if split_suspected:
        print(f"** Live price {jump:+.0%} from the stored one: check the dossier's data freshness block for a split "
              "or a change of basis before trusting the per-share figures (one search allowed) **")  # fmt: skip
    if sp_age > SP_STALE_DAYS:
        print(f"** sp500.json is {sp_age} days old: one web search to refresh it is allowed (see SKILL.md) **")
    print(f"Primary lens: {returns.primary(app)} (governing: {', '.join(gov)})")
    for name, r in res.items():
        unit = "owner earnings" if name == "earnings" else "NAV"
        sim = r["simulation"]
        print(
            f"\n## {name} lens{' (governs)' if name in gov else ' (shown only)'}: price / {unit} per share {r['price_to_start']:.2f}x"
        )
        print("| Case | Company 15Y IRR | S&P 500 15Y IRR | Difference |\n|---|---|---|---|")
        for k in returns.CASES:
            print(f"| {k} | {r['irr'][k]:.2f}% | {sp_irr[k]:.2f}% | {r['irr'][k] - sp_irr[k]:+.2f} |")
        print(
            f"P(beat by >= {edge:.3g}): {sim['p_edge']:.0%}; P(beat at all): {sim['p_beat']:.0%}; "
            f"difference P10/P50/P90: {sim['diff_p10']:+.1f} / {sim['diff_p50']:+.1f} / {sim['diff_p90']:+.1f} pts"
        )
        print(
            f"Max buy price ${r['max_buy_price_usd']:,.4g} (base up to ${r['max_price_base_usd']:,.4g}; bear up to ${r['max_price_bear_usd']:,.4g})"
        )
        print(
            "Base IRR with the exit multiple x0.75 / x1.5 / x2: "
            + " / ".join(f"{v:.1f}%" for v in r["exit_sensitivity"].values())
        )
        ig = r["implied_growth"]
        b = (app["cases"] if name == "earnings" else app["nav"]["cases"])["base"]
        mine = (b["g1_5"] + b["g6_10"] + b["g11_15"]) / 3
        print(f"Growth the price asks for (base payout and exit kept): {ig['bar']:.1f}%/yr to clear the bar, "
              f"{ig['sp500']:.1f}%/yr to match the S&P 500; this appraisal's base averages {mine:.1f}%/yr")  # fmt: skip
        sh = r.get("shrunk") or {}
        if "p_edge" in sh:
            print(f"Shrunk for the winner's curse (k {sh['k']:.2f}, noise {sh['sd_irr']:.1f} pts of IRR): "
                  f"base {sh['base_irr']:.2f}%, P(beat by >= {edge:.3g}) {sh['p_edge']:.0%}")  # fmt: skip
    print(f"\nBar: base >= {target:.2f}% (max(S&P base + {MARGIN:g}, {MIN_TARGET:g}) + country spread {spread:.2f}), "
          f"bear >= {floor:.2f}% (max(S&P bear, {MIN_FLOOR:g}) + spread)")  # fmt: skip
    for name, d in y10_detail.items():
        print(f"Year-10 ({name}, computed): base {d['base']:.2f}x, bear {d['bear']:.2f}x real USD: {d['status']}")
    for w in y10_warns:
        print(f"** {w} **")
    if regated:
        print(f"** Re-gated: the Year-10 fail was written under the old 1.5x / 0.85x rule; today's gives {y10} **")
    if locked["edited_after_reveal"]:
        print("** This appraisal was changed after an earlier reveal (--reappraise): recorded, and the memo must say so **")
    print(f"VERDICT: {verdict} ({why}); P(beat by >= {edge:.3g}) {p_edge:.0%}"
          + (f" (shrunk {shrunk['p_edge']:.0%})" if shrunk else "") + f", max buy price ${p_max:,.4g}")  # fmt: skip
    print(f"Method version {out['method_version']}; appended to {ledger.LEDGER}")
    if todo:
        print("Pending (the verdict stands; name these in the memo and re-check when they arrive):")
        print("\n".join(f"- {p}" for p in todo))
    print("\n## Cross-check (after the reveal; never changes the verdict or the appraisal)")
    shown = {k: v for k, v in cross.items() if k not in ("Ticker", "IV_Data_1", "IV_Data_2", "IV_1", "IV_2")
             and v not in (None, "")}  # fmt: skip
    if shown:
        print("Pipeline's values (lower of its two AI passes, after its guards): "
              + "; ".join(f"{k} {v}" for k, v in shown.items()))  # fmt: skip
    if passes:
        print(
            "\n| AI pass | Low | Base | High | Base after guards | Rate | Price / base after guards | OE/sh | ROIC 1-5 / 6-10 | Surplus/sh | Base growth 1-5 / 6-10 / term |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        computed_any = False
        for p in passes:
            g = p["growth"]
            src_mark = "*" if p.get("guarded_source") == "computed" else ""
            computed_any = computed_any or bool(src_mark)
            print(f"| {p['pass']} | ${p['low']:,.4g} | ${p['base']:,.4g} | ${p['high']:,.4g} | ${p['base_guarded']:,.4g}{src_mark} "
                  f"| {p['rate']:.1f}% | {p['price_to']['Guarded']:.2f}x "
                  f"| ${p['oe_ps']:,.4g} | {p['roic_1_5']:.1f} / {p['roic_6_10']:.1f}% | ${p['surplus_ps']:,.4g} "
                  f"| {g['growth_1_5']:.1f} / {g['growth_6_10']:.1f} / {g['growth_terminal']:.1f} |")  # fmt: skip
        if computed_any:
            print("*(Base after guards* computed live via `intrinsic.guarded_pass` because `full_analysis.csv` lacked `IV_1`/`IV_2`.)*")
        if "earnings" in res:
            b = app["cases"]["base"]
            print(f"This appraisal's base (earnings lens): OE/sh ${app['oe_ps0_usd']:,.4g}, "
                  f"surplus/sh ${returns._surplus(app):,.4g}, growth {b['g1_5']:g} / {b['g6_10']:g} / {b['g11_15']:g}")  # fmt: skip
    else:
        print("No AI value passes stored for this ticker.")
    m = multiples
    fq_ = lambda d: f"{d['p10']:.1f} / {d['p50']:.1f} / {d['p90']:.1f} (n {d['n']})"  # noqa: E731
    exits = []
    if "earnings" in res:
        exits.append(
            "earnings exit base "
            + f"{app['cases']['base']['exit_multiple']:g}x, bull {app['cases']['bull']['exit_multiple']:g}x"
        )
    if "nav" in res:
        exits.append(
            "NAV exit base "
            + f"{app['nav']['cases']['base']['exit_multiple']:g}x, bull {app['nav']['cases']['bull']['exit_multiple']:g}x"
        )
    print(
        f"\nPeers' multiples today ({m['peers']}), P10 / P50 / P90: price / owner earnings {fq_(m['p_oe'])}; "
        f"price / NAV {fq_(m['p_nav'])}. Exit chosen blind: {'; '.join(exits) or 'n/a'}"
    )
    print(f"Ranks ({row.get('Rank_Group')}): Value score {ranks['Value_Score']:.1f}, Value rank {ranks['Value_Rank']:.0f}, "
          f"Quality rank {ranks['Quality_Rank']:.0f}, combined rank {ranks['Rank']:.0f}; "
          f"on lists: {cross.get('On_Lists') or 'none'}")  # fmt: skip
    sig_parts = []
    if thematic:
        sig_parts.append("thematic flags: " + ", ".join(thematic))
    if not math.isnan(book_ratios["BV_to_Price"]):
        sig_parts.append(f"BV/Price {book_ratios['BV_to_Price']:.1f}%")
    if not math.isnan(book_ratios["NAV_to_Price"]):
        sig_parts.append(f"NAV/Price {book_ratios['NAV_to_Price']:.1f}%")
    for k, label in (("Price_to_NCAV", "price / net current assets"), ("Price_to_Tangible_Book", "price / tangible book")):
        if not math.isnan(book_ratios.get(k, math.nan)):
            sig_parts.append(f"{label} {book_ratios[k]:.2f}x")
    if not math.isnan(book_ratios["Dividend_Yield"]):
        sig_parts.append(f"stored dividend yield {book_ratios['Dividend_Yield']:.1f}%")
    if sig_parts:
        print("Pipeline signals: " + "; ".join(sig_parts))


if __name__ == "__main__":
    main()
