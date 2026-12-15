"""Accountability for outperform-15y (Dec 12, 2026): an append-only record of every reveal, the method version each one
was made under, and three diagnostics that need no price returns (the user judges the method by logic, not returns).

- `append` / `backfill`: `output/analyses/ledger.jsonl`, one line per reveal, never rewritten. A refresh adds a line; it
  never changes an earlier one, so what was claimed, at what price and under which method, stays on record.
- `method_version`: a short hash of what decides a verdict (the engine, the bar, the index's scenarios, SKILL.md and
  method.md). Verdicts are compared only within one version.
- `noise`: how far apart two blind appraisals of one company land, from the reveals already stored (the skill's value
  at the bar against the pipeline's two AI passes); it sets the winner's-curse shrinkage the reveal prints.
- `leak`: whether the blind numbers track the hidden price (partial correlation, controls for what the dossier shows).
- `calibrate`: per-share owner earnings (or NAV) reported since a reveal against the bands it predicted.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SKILL = Path(__file__).resolve().parents[1]
ANALYSES = ROOT / "output" / "analyses"
WORK = ANALYSES / ".work"
LEDGER = ANALYSES / "ledger.jsonl"
PATH_YEARS = 5  # the predicted per-share path stored at each reveal, for `calibrate`
MAX_SHRINK = 0.9


def method_version() -> str:
    """Twelve hex characters over the engine, the bar and the written method (line endings normalised)."""
    import reveal  # same folder

    h = hashlib.sha256()
    for f in (SKILL / "scripts" / "returns.py", SKILL / "SKILL.md", SKILL / "references" / "method.md"):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    sp = json.loads((SKILL / "sp500.json").read_text(encoding="utf-8"))
    h.update(json.dumps([reveal.MARGIN, reveal.MIN_TARGET, reveal.MIN_FLOOR, sp.get("scenarios"), sp.get("wht_pct")],
                        sort_keys=True).encode())  # fmt: skip
    return h.hexdigest()[:12]


def entry(rev: dict, source: str = "reveal") -> dict:
    """The ledger line for one reveal: what was claimed, at what price, under which method."""
    return {"ticker": rev.get("ticker"), "set": rev.get("set"), "logged_at": datetime.now().isoformat(timespec="seconds"),
            "source": source, "revealed_at": rev.get("revealed_at"), "method_version": rev.get("method_version"),
            "appraisal_sha256": rev.get("appraisal_sha256"), "edited_after_reveal": bool(rev.get("edited_after_reveal")),
        "reappraise_reason": rev.get("reappraise_reason"),
            "regated": bool(rev.get("regated")), "price_usd": rev.get("price_usd"), "price_at": rev.get("price_at"),
            "verdict": rev.get("verdict"), "company_irr": rev.get("company_irr"), "target_irr": rev.get("target_irr"),
            "bear_floor_irr": rev.get("bear_floor_irr"), "p_edge": rev.get("p_edge"),
            "p_edge_shrunk": (rev.get("shrunk") or {}).get("p_edge"), "max_buy_price_usd": rev.get("max_buy_price_usd"),
            "path": rev.get("path")}  # fmt: skip


def append(rev: dict, source: str = "reveal", path: Path | None = None) -> None:
    """Add one line. The file is only ever appended to."""
    path = path or LEDGER  # read at call time, so a patched `LEDGER` holds
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry(rev, source), default=str) + "\n")


def read(path: Path | None = None) -> list[dict]:
    path = path or LEDGER
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def backfill(path: Path | None = None) -> int:
    """Seed the ledger from the reveals on disk, once (lines marked `backfill`: the latest kept state of each reveal,
    which for a refreshed ticker is not its first price). Does nothing when the ledger already has lines."""
    path = path or LEDGER
    if read(path):
        return 0
    n = 0
    for p in sorted(WORK.glob("*_reveal.json")):
        try:
            append(json.loads(p.read_text(encoding="utf-8")), "backfill", path)
            n += 1
        except (OSError, ValueError):
            continue
    return n


def first_reveal(prev: dict | None, current: dict) -> dict:
    """The first claim on record for a ticker, kept through refreshes and re-appraisals. A reveal written before this
    field existed passes on its own figures, marked not exact (a refresh may already have replaced its price)."""
    if prev and isinstance(prev.get("first_reveal"), dict):
        return prev["first_reveal"]
    src = prev or current
    keep = ("revealed_at", "price_usd", "verdict", "company_irr", "target_irr", "p_edge", "max_buy_price_usd")
    return {**{k: src.get(k) for k in keep}, "exact": prev is None}


# ---- predicted per-share path ----


def predicted_path(view: dict, price_usd: float, years: int = PATH_YEARS) -> dict[str, list[float]]:
    """Owner earnings (or NAV) per share in USD for years 1..`years` under bear, base and bull, as the engine sees them
    at this price (buybacks included). The per-share figure is the cash flow before payout and withholding, recovered
    from `returns.flows` with payout 1 and no exit."""
    import returns

    paid = returns.effective_price(view, price_usd)
    out = {}
    for name in returns.CASES:
        c = {**view["cases"][name], "payout": 1.0}  # the exit lands in year 15, outside the stored years
        oe0 = c.get("oe_ps0_usd", view["oe_ps0_usd"])
        cash = returns.flows(c, oe0, view.get("fx_drift_pct", 0.0), 0.0, paid)
        out[name] = [round(x, 6) for x in cash[:years]]
    return out


# ---- noise and the winner's curse ----


def _mad_sd(xs: list[float]) -> float:
    """A robust standard deviation (1.4826 x the median absolute deviation)."""
    xs = sorted(x for x in xs if isinstance(x, (int, float)) and math.isfinite(x))
    if len(xs) < 8:
        return math.nan
    med = xs[len(xs) // 2]
    dev = sorted(abs(x - med) for x in xs)
    return 1.4826 * dev[len(dev) // 2]


def _reveals() -> list[dict]:
    out = []
    for p in sorted(WORK.glob("*_reveal.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


# The noise frozen on Dec 13, 2026 (user's choice), when the pipeline's AI value passes it was measured against were
# removed: `measured_noise` over the 43 reveals with both passes (86 skill-against-pass pairs) stored then. New reveals
# carry no AI pass, so the measure could only go stale; the shrinkage reads this constant.
NOISE = {"sd_log_value_skill": 0.1556, "sd_log_value_ai_pair": 0.0816, "n_pairs": 43, "n_skill": 86,
         "frozen_on": "2026-12-13"}  # fmt: skip


def noise() -> dict:
    """The winner's-curse noise the shrinkage uses (`NOISE`, frozen Dec 13, 2026)."""
    return dict(NOISE)


def measured_noise(reveals: list[dict] | None = None) -> dict:
    """How far one blind appraisal's value per share lands from another's, in log points, from the stored reveals.

    The skill's value is its base case's price at the bar (`max_price_base_usd`, earnings lens); the pipeline's two AI
    passes give a value each (`base_guarded`, or their own base). The disagreement between the skill and a pass,
    measured about its median (the two discount at different rates, a constant offset that drops out), is split
    equally between the two methods: sd_skill = sd(log skill / pass) / sqrt(2). The two AI passes agree far more
    closely with each other (`sd_log_value_ai_pair`), but they share their input, their model and their method, so that
    agreement says little about the error of either; it is reported, not used."""
    reveals = _reveals() if reveals is None else reveals
    ai_pairs, skill_vs = [], []
    for r in reveals:
        skill = ((r.get("lenses") or {}).get("earnings") or {}).get("max_price_base_usd")
        passes = (r.get("pipeline_cross_check") or {}).get("ai_passes") or []
        vals = []
        for p in passes:
            v = p.get("base_guarded") if isinstance(p.get("base_guarded"), (int, float)) else p.get("base")
            vals.append(v if isinstance(v, (int, float)) and v > 0 else None)
        if len(vals) == 2 and all(vals):
            ai_pairs.append(math.log(vals[0] / vals[1]))
        if isinstance(skill, (int, float)) and skill > 0:
            skill_vs += [math.log(skill / v) for v in vals if v]
    sd_skill_ai = _mad_sd(skill_vs)
    return {"sd_log_value_skill": sd_skill_ai / math.sqrt(2), "sd_log_value_ai_pair": _mad_sd(ai_pairs),
            "n_pairs": len(ai_pairs), "n_skill": len(skill_vs)}  # fmt: skip


# The cohort frozen on Dec 14, 2026 (user's choice), when the verdict moved onto the shrunk base IRR: measured live, the
# cohort moved with each batch, so a name's verdict could flip with no news about it or its price. This is
# `cohort_excess()` over the 238 stored non-REJECT reveals that day; the live measure stays for reference.
COHORT = {"median_excess": -2.6953, "sd_excess": 3.5408, "n": 238, "frozen_on": "2026-12-14"}


def cohort() -> dict:
    """The cohort the shrinkage uses (`COHORT`, frozen Dec 14, 2026)."""
    return dict(COHORT)


def cohort_excess(reveals: list[dict] | None = None) -> tuple[float, float, int]:
    """The median and the robust spread of (base IRR - bar) across the stored reveals that cleared their gates (the
    live measure; the shrinkage reads the frozen `COHORT`)."""
    reveals = _reveals() if reveals is None else reveals
    xs = []
    for r in reveals:
        co, t = r.get("company_irr") or {}, r.get("target_irr")
        if r.get("verdict") != "REJECT" and isinstance(co.get("base"), (int, float)) and isinstance(t, (int, float)):
            xs.append(co["base"] - t)
    xs = sorted(x for x in xs if math.isfinite(x))
    if len(xs) < 8:
        return math.nan, math.nan, len(xs)
    return xs[len(xs) // 2], _mad_sd(xs), len(xs)


def shrink(view: dict, price: float, base_irr: float, target: float, sd_log_value: float,
           median_excess: float, sd_excess: float) -> dict:  # fmt: skip
    """The winner's-curse correction. A value error of `sd_log_value` in log points moves the base IRR as a price error
    of the same size would; its square over the cohort's spread of (base - bar) is the share of that spread that is
    noise, and the base IRR's excess over the bar is pulled toward the cohort's median by that share. Returns the
    shrunk base IRR, the shrink factor and the price at which the base case returns it (for the shrunk P(beat))."""
    import returns

    if any(math.isnan(x) for x in (sd_log_value, median_excess, sd_excess, base_irr)) or sd_excess <= 0:
        return {}
    k, sd_irr, shrunk = _shrunk_base(view, price, base_irr, target, sd_log_value, median_excess, sd_excess)
    if not math.isfinite(shrunk):
        return {}
    return {"k": round(k, 3), "sd_irr": round(sd_irr, 2), "base_irr": shrunk,
            "price_equivalent": returns.max_price(view, shrunk, "base")}  # fmt: skip


def _shrunk_base(view: dict, price: float, base_irr: float, target: float, sd_log_value: float,
                 median_excess: float, sd_excess: float) -> tuple[float, float, float]:  # fmt: skip
    """The shrink factor, the noise in IRR points and the shrunk base IRR at `price` (NaN when it cannot be had)."""
    import returns

    up = returns.case_irr(view, "base", price * math.exp(-sd_log_value))
    down = returns.case_irr(view, "base", price * math.exp(sd_log_value))
    sd_irr = (up - down) / 2
    if not math.isfinite(sd_irr) or not math.isfinite(base_irr):
        return math.nan, math.nan, math.nan
    k = min(sd_irr**2 / sd_excess**2, MAX_SHRINK)
    return k, sd_irr, base_irr - k * ((base_irr - target) - median_excess)


ODDS_MIN = 0.5  # Dec 15, 2026: an OUTPERFORM CANDIDATE is more likely than not to clear the bar, after the correction


def shrunk_odds(view: dict, sp: dict, price: float, target: float, edge: float, sd_log_value: float,
                median_excess: float, sd_excess: float, min_exit: float = 1.0, n: int = 5000) -> float:  # fmt: skip
    """The shrunk P(beat the bar) at `price`: the base IRR shrunk toward the cohort (`shrink`), the price at which the
    unshrunk base returns that, and the simulation's P(stock - index >= edge) there. NaN when it cannot be had."""
    import returns

    shr = shrink(view, price, returns.case_irr(view, "base", price), target, sd_log_value, median_excess, sd_excess)
    pe = shr.get("price_equivalent", math.nan) if shr else math.nan
    if not (pe == pe and pe > 0):
        return math.nan
    return returns.simulate(view, sp, pe, edge, n=n, min_exit=min_exit)["p_edge"]


def odds_max_price(view: dict, sp: dict, target: float, edge: float, sd_log_value: float, median_excess: float,
                   sd_excess: float, min_exit: float = 1.0, n: int = 5000, p_min: float = ODDS_MIN) -> float:  # fmt: skip
    """The highest price (USD) at which the shrunk P(beat the bar) is still at least `p_min` (Dec 15, 2026). The odds
    fall as the price rises; the search starts at the price where the base case just returns the bar, steps by 5%
    toward the crossing, then bisects that step to about 0.2%. NaN when no price within a factor of 5 works."""
    import returns

    if any(math.isnan(x) for x in (sd_log_value, median_excess, sd_excess)) or sd_excess <= 0:
        return math.nan
    top = returns.max_price(view, target, "base")
    if not top > 0:
        return math.nan

    def ok(p: float) -> bool:
        q = shrunk_odds(view, sp, p, target, edge, sd_log_value, median_excess, sd_excess, min_exit, n)
        return q == q and q >= p_min

    if ok(top):
        lo, hi = top, top * 1.05
        while ok(hi):
            lo, hi = hi, hi * 1.05
            if hi > top * 5:
                return lo
    else:
        hi, lo = top, top / 1.05
        while not ok(lo):
            hi, lo = lo, lo / 1.05
            if lo < top / 5:
                return math.nan
    for _ in range(5):
        mid = math.sqrt(lo * hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


# ---- leak ----


def _partial_corr(y, x, controls) -> float:
    import numpy as np

    X = np.column_stack([np.ones(len(y)), controls])
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    return float(np.corrcoef(ry, rx)[0, 1])


# What the anonymous sheet shows (Dec 14, 2026): the leak test controls for all of it, since a market prices these too
# and an appraiser who reads them well will track the price without any leak. Numbers, then categories.
SHEET_NUMBERS = ("Quality_Score", "ROIC_Norm", "ROIC_Ex_Goodwill", "Incremental_ROIC", "Per_Share_Compounding",
                 "Revenue_Per_Share_CAGR", "Share_Reduction_Rate", "Owner_Smoothness", "Owner_Trend", "NetDebt_to_EBIT",
                 "FCF_Conversion", "Gross_Margin_StdDev", "Book_Per_Share_Compounding", "heldPercentInsiders")  # fmt: skip
SHEET_GROUPS = ("country", "sector")
MIN_GROUP = 8  # a country or sector with fewer appraisals joins "other"


def _design(d, numbers: list[str], groups: list[str]):
    """Controls as a matrix: numbers with a missing value at the median (plus a missing indicator where any is
    missing), groups as indicators (small groups pooled)."""
    import numpy as np
    import pandas as pd

    cols = []
    for c in numbers:
        x = pd.to_numeric(d[c], errors="coerce")
        if x.notna().sum() < 10:
            continue
        cols.append(x.fillna(x.median()).to_numpy(float))
        if x.isna().any():
            cols.append(x.isna().to_numpy(float))
    for g in groups:
        v = d[g].fillna("unknown").astype(str)
        if g == "country":
            v = v.replace({"Hong Kong": "China", "Macau": "China"})
        counts = v.value_counts()
        v = v.where(v.map(counts) >= MIN_GROUP, "other")
        cols += [(v == k).to_numpy(float) for k in sorted(v.unique())[1:]]  # one level left out
    return np.column_stack(cols) if cols else np.empty((len(d), 0))


def leak(only: str | None = None) -> dict:
    """Do the blind numbers track the hidden price? The partial correlation of the base exit multiple, and of the base
    growth, with log(price / start) at the reveal, holding constant what the appraiser could see. Near 0: blind. Well
    above 0: the price (or the fame that goes with it) reaches the numbers.

    Two sets of controls (Dec 14, 2026). `exit`/`growth`: the original four (moat, Quality score, normal ROIC,
    recorded per-share growth; for the exit also the growth chosen). `exit_full`/`growth_full`: everything the
    anonymous sheet shows (`SHEET_NUMBERS`, the grades, country and sector): a market prices those too, so a
    correlation the four leave unexplained is not by itself a leak. `exit_move`/`growth_move`: the named appraisal's
    move from its anonymous numbers against the price, with the full controls: the anonymous agent never knew the
    company, so a move that tracks the price is where the name brought it in. `only`: `anonymous` or `named` (by the
    appraisal's `anonymous_numbers`)."""
    import numpy as np
    import pandas as pd

    rows = []
    for r in _reveals():
        t = r.get("ticker")
        try:
            a = json.loads((WORK / f"{t}_appraisal.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        e = (r.get("lenses") or {}).get("earnings") or {}
        if not isinstance(a.get("cases"), dict) or not e.get("price_to_start"):
            continue
        anon = isinstance(a.get("anonymous_numbers"), dict)
        if (only == "anonymous" and not anon) or (only == "named" and anon):
            continue
        b = a["cases"]["base"]
        src = a["anonymous_numbers"]["cases"]["base"] if anon and only == "anonymous" else b
        row = {"Ticker": t, "lp": math.log(max(e["price_to_start"], 1e-3)), "exit": src["exit_multiple"],
               "g": (src["g1_5"] + src["g6_10"] + src["g11_15"]) / 3}  # fmt: skip
        ab = (a.get("anonymous_numbers") or {}).get("cases", {}).get("base") if anon else None
        try:
            row["exit_move"] = b["exit_multiple"] - ab["exit_multiple"]
            row["g_move"] = row["g"] - (ab["g1_5"] + ab["g6_10"] + ab["g11_15"]) / 3 if only != "anonymous" else \
                (b["g1_5"] + b["g6_10"] + b["g11_15"]) / 3 - row["g"]
        except (KeyError, TypeError):
            pass
        rows.append(row)
    empty = {"exit": math.nan, "growth": math.nan, "exit_full": math.nan, "growth_full": math.nan,
             "exit_move": math.nan, "growth_move": math.nan, "n_moves": 0}  # fmt: skip
    if len(rows) < 20:
        return {"n": len(rows), **empty}
    d = pd.DataFrame(rows)
    import pyarrow.parquet as pq

    path = ROOT / "data" / "ranked_benchmark.parquet"
    have = set(pq.read_schema(path).names)
    want = ["Ticker", *SHEET_GROUPS, *(c for c in SHEET_NUMBERS if c in have)]
    rk = pd.read_parquet(path, columns=[c for c in want if c in have])
    g = pd.read_parquet(ROOT / "data" / "grades.parquet", columns=["Ticker", "Moat", "Management"]).drop_duplicates(
        "Ticker", keep="last"
    )
    d = d.merge(rk, on="Ticker", how="left").merge(g, on="Ticker", how="left")
    for c in ("Moat", "Management"):
        d[c] = d[c].fillna(d[c].median())
    d = d.dropna(subset=["Quality_Score", "ROIC_Norm", "Per_Share_Compounding", "Moat"])
    four = d[["Quality_Score", "ROIC_Norm", "Per_Share_Compounding", "Moat"]].to_numpy(float)
    full = _design(d, [c for c in (*SHEET_NUMBERS, "Moat", "Management") if c in d], [c for c in SHEET_GROUPS if c in d])
    lp, ex, gr = (d[c].to_numpy(float) for c in ("lp", "exit", "g"))
    out = {"n": len(d),
           "exit": _partial_corr(ex, lp, np.column_stack([four, gr])), "growth": _partial_corr(gr, lp, four),
           "exit_full": _partial_corr(ex, lp, np.column_stack([full, gr])), "growth_full": _partial_corr(gr, lp, full),
           "exit_move": math.nan, "growth_move": math.nan, "n_moves": 0}  # fmt: skip
    if "exit_move" in d:
        m = d["exit_move"].notna().to_numpy()
        if m.sum() >= 20:
            fm = _design(d[m], [c for c in (*SHEET_NUMBERS, "Moat", "Management") if c in d],
                         [c for c in SHEET_GROUPS if c in d])  # fmt: skip
            out |= {"n_moves": int(m.sum()), "exit_move": _partial_corr(d.loc[m, "exit_move"].to_numpy(float), lp[m], fm),
                    "growth_move": _partial_corr(d.loc[m, "g_move"].to_numpy(float), lp[m], fm)}  # fmt: skip
    return out


# ---- calibration on fundamentals ----


def calibrate() -> dict:
    """Owner earnings (or NAV) per share reported since each reveal against the P10-P90 band it predicted. A reveal
    counts once the pipeline's latest TTM ends at least 0.9 years after the TTM the reveal stood on. Coverage should
    be about 80%; a base path that sits above most outcomes is optimism. Single years are noisier than the normal
    level the cases start from, so a cyclical will miss more often: read it by kind."""
    import pandas as pd

    led = [e for e in read() if isinstance(e.get("path"), dict) and e["path"].get("anchor_end")]
    first: dict[str, dict] = {}
    for e in led:
        first.setdefault(e["ticker"], e)  # the earliest prediction per ticker
    rows = []
    for t, e in first.items():
        p = e["path"]
        path = ROOT / "data" / f"ranked_{e.get('set') or 'benchmark'}.parquet"
        try:
            row = pd.read_parquet(path, filters=[("Ticker", "==", t)])
        except Exception:
            continue
        if row.empty:
            continue
        row = row.iloc[0]
        end, anchor = pd.to_datetime(row.get("PeriodEnd_TTM"), errors="coerce"), pd.to_datetime(p["anchor_end"])
        years = (end - anchor).days / 365.25 if pd.notna(end) else math.nan
        if not years >= 0.9:
            continue
        i = min(int(round(years)), PATH_YEARS) - 1
        if p.get("lens") == "nav":
            eq = pd.to_numeric(row.get("Common Stock Equity_TTM"), errors="coerce")
        else:
            eq = pd.to_numeric(row.get("Owner_Earnings_TTM"), errors="coerce")
        sh = pd.to_numeric(row.get("Ordinary Shares Number_TTM"), errors="coerce")
        if not (sh > 0) or pd.isna(eq):
            continue
        actual = float(eq / sh)
        lo, mid, hi = (p["cases"][k][i] for k in ("bear", "base", "bull"))
        rows.append({"ticker": t, "years": round(years, 1), "actual": actual, "bear": lo, "base": mid, "bull": hi,
                     "inside": lo <= actual <= hi, "above_base": actual >= mid})  # fmt: skip
    n = len(rows)
    return {"n": n, "coverage": sum(r["inside"] for r in rows) / n if n else math.nan,
            "share_above_base": sum(r["above_base"] for r in rows) / n if n else math.nan, "rows": rows}  # fmt: skip
