"""Intrinsic value per share, the arithmetic (user's design, Nov 29, 2026): an AI model gives assumptions
(`grading`, blind to the price), this module turns them into a value. Pure: no network, no model, no site.

One equation for every kind of company: the cash a business can pay its owners is its earnings less what its growth
needs, E x (1 - g / R), discounted at the hurdle (`hurdle`) plus up to 4 points set by five risk marks. Margin of safety (`margin_of_safety`)
is worked out from the lower of two passes at today's price, so a price refresh moves it with no model call. Nothing
here enters Value, Quality, a rank or a flag."""

from __future__ import annotations

import json
import math

import pandas as pd

from fq.metrics.common import _row_years
from fq.metrics.normalise import _normal_level, growth_profile
from fq.settings import GAINS_INSIDE_MODELS, Settings

RATE_MIN, RATE_MAX = 6.0, 10.0  # %, USD, nominal (user's choice); in `grading.value_hash`, so never edited lightly
# The one yield hurdle of the site (user's choice, Dec 4, 2026, replacing four bars): the 10-year Treasury, at least
# `HURDLE_FLOOR` (Greenblatt), plus the home country's sovereign spread. The lists named cheap, Boring businesses,
# Ascending ROIC and The List test their yield against it (`report.screens.hurdle`), and the discount rate starts from
# it, adding up to `RATE_MAX - RATE_MIN` points for the risk marks (`discount_rate`).
HURDLE_FLOOR = RATE_MIN
MARKS = ("earnings_stability", "moat_durability", "balance_sheet", "country_governance", "disruption")
MARK_MAX = 2  # 0 = low risk, 1 = some, 2 = high
CASES = ("low", "base", "high")
MAX_GROWTH_1_5, MAX_GROWTH_6_10, MAX_TERMINAL = 8.0, 4.0, 2.0  # %, nominal USD (15, 8, 2.5 at first)
MIN_GROWTH = -10.0
STRONG_MOAT = 4.0  # below this the return on new capital fades half-way to the discount rate for good
MAX_REINVEST = 0.9  # growth never takes more than this of earnings
WIDE_SPREAD = 30.0  # %, the two passes further apart than this carry a "wide range" pill
SPLIT_JUMP = 0.25  # a share count this far from the stored one is a split or a change of basis: value it again


def _num(v) -> float:
    out = pd.to_numeric(v, errors="coerce")
    return float(out) if pd.notna(out) else math.nan


def hurdle(treasury, spread):
    """The yield to beat, % (a number or a Series): the 10-year Treasury, at least `HURDLE_FLOOR` (a blank Treasury
    counts as the floor), plus the home country's sovereign spread (a blank or negative one counts as 0, the US)."""
    t = pd.to_numeric(treasury, errors="coerce")
    sp = pd.to_numeric(spread, errors="coerce")
    if isinstance(t, pd.Series) or isinstance(sp, pd.Series):
        t = t if isinstance(t, pd.Series) else pd.Series(t, index=sp.index, dtype=float)
        sp = sp if isinstance(sp, pd.Series) else pd.Series(sp, index=t.index, dtype=float)
        return t.astype(float).fillna(HURDLE_FLOOR).clip(lower=HURDLE_FLOOR) + sp.astype(float).fillna(0.0).clip(
            lower=0
        )
    t = HURDLE_FLOOR if pd.isna(t) else max(HURDLE_FLOOR, float(t))
    return t + (0.0 if pd.isna(sp) else max(0.0, float(sp)))


def discount_rate(marks: dict, base: float = RATE_MIN) -> float:
    """`base` (the hurdle, `hurdle`; `RATE_MIN` when not given) plus an equal step for each point of the five marks, up
    to `RATE_MAX - RATE_MIN` points: 6% to 10% at the floor with no country spread."""
    total = 0.0
    for name in MARKS:
        v = _num(marks.get(name))
        if math.isnan(v):
            raise ValueError(f"risk mark missing: {name}")
        total += min(max(v, 0.0), float(MARK_MAX))
    return base + (RATE_MAX - RATE_MIN) * total / (len(MARKS) * MARK_MAX)


def _reinvested(growth: float, roic: float) -> float:
    """The share of earnings growth `growth` takes at return `roic` (both %): none when nothing grows, at most
    `MAX_REINVEST`; a return of zero or less funds no growth that is worth anything."""
    if growth <= 0:
        return 0.0
    return MAX_REINVEST if roic <= 0 else min(growth / roic, MAX_REINVEST)


def equity_value(case: dict, rate: float, moat: float = math.nan, lender: bool = False) -> float:
    """What the common shares are worth in the units of `case["owner_earnings"]` (millions of USD): ten years of cash
    to owners, a terminal value, and the surplus assets net of claims (none for a lender or insurer, `lender`: its
    cash belongs to depositors and policyholders). Growth is capped (`MAX_GROWTH_*`) and, where the return cannot fund
    it, lowered to what `MAX_REINVEST` of earnings buys."""
    e = _num(case.get("owner_earnings"))
    r1, r2 = _num(case.get("roic_1_5")), _num(case.get("roic_6_10"))
    g1, g2, gt = (_num(case.get(k)) for k in ("growth_1_5", "growth_6_10", "growth_terminal"))
    if any(math.isnan(v) for v in (e, r1, r2, g1, g2, gt)):
        raise ValueError("an assumption is missing")
    g1 = min(max(g1, MIN_GROWTH), MAX_GROWTH_1_5)
    g2 = min(max(g2, MIN_GROWTH), MAX_GROWTH_6_10)
    gt = min(max(gt, MIN_GROWTH), MAX_TERMINAL)
    # Below a strong moat a return above the rate fades half-way to it for good. (`guarded` already zeroes terminal
    # growth below `FULL_MOAT`, so on the published value this acts only in `guarded_pass`'s `plain` comparison.)
    strong = not math.isnan(moat) and moat >= STRONG_MOAT
    rt = r2 if strong or r2 <= rate else (r2 + rate) / 2
    g1 = min(g1, MAX_REINVEST * r1) if g1 > 0 and r1 > 0 else (0.0 if g1 > 0 else g1)
    g2 = min(g2, MAX_REINVEST * r2) if g2 > 0 and r2 > 0 else (0.0 if g2 > 0 else g2)
    gt = min(gt, MAX_REINVEST * rt) if gt > 0 and rt > 0 else (0.0 if gt > 0 else gt)
    k, pv = rate / 100, 0.0
    for year in range(1, 11):
        g, r = (g1, r1) if year <= 5 else (g2, r2)
        e *= 1 + g / 100
        pv += e * (1 - _reinvested(g, r)) / (1 + k) ** year
    last = e * (1 + gt / 100) * (1 - _reinvested(gt, rt))
    pv += last / (k - gt / 100) / (1 + k) ** 10
    surplus = 0.0 if lender else _num(case.get("surplus_net"))
    return pv + (0.0 if math.isnan(surplus) else surplus)


def value_pass(
    data: dict, shares_m: float, moat: float = math.nan, lender: bool = False, base: float = RATE_MIN
) -> dict:
    """One pass's value per share in USD (`Low`, `Base`, `High`, in order) and `Rate`, from its assumptions
    (`{"marks": {...}, "cases": {"low": {...}, "base": {...}, "high": {...}}}`) and `shares_m` millions of shares.
    ValueError when anything is missing: the pass is then asked again, never guessed."""
    if not shares_m or math.isnan(shares_m) or shares_m <= 0:
        raise ValueError("no share count")
    rate = discount_rate(data.get("marks") or {}, base)
    cases = data.get("cases") or {}
    per = {c: equity_value(cases.get(c) or {}, rate, moat, lender) / shares_m for c in CASES}
    return {"Rate": rate, "Low": min(per["low"], per["base"]), "Base": per["base"],
            "High": max(per["high"], per["base"])}  # fmt: skip


def spread_pct(one: float, two: float) -> float:
    """How far apart two values are, %: higher over lower, less one; NaN unless both are above zero."""
    lo, hi = min(one, two), max(one, two)
    return (hi / lo - 1) * 100 if lo > 0 else math.nan


def today(value: float, rate_then: float, rate_now: float) -> float:
    """A value per share stored in USD at `rate_then` (USD per unit of the statements' currency), at today's rate: a
    price refresh moves the statements to it (`fetch._restate_fx`), so the value must move too."""
    return value * rate_now / rate_then if rate_then > 0 and rate_now > 0 else value


def margin_of_safety(price: float, value: float) -> float:
    """1 less price over value, %: 30 means the price is 30% below the value, negative above it; NaN without both."""
    price, value = _num(price), _num(value)
    return (1 - price / value) * 100 if price > 0 and value > 0 else math.nan


def newest_shares(row) -> float:
    """The newest statement share count (already on the quoted share's basis, `fetch._align_share_basis`), in
    millions. Never market cap over price."""
    for period in ("TTM", "Y0"):
        v = _num(row.get(f"Ordinary Shares Number_{period}"))
        if v > 0:
            return v / 1e6
    return math.nan


LENDERS = frozenset({"bank", "insurer"})
TRAPS = ("none", "possible", "likely")
# The guards (user's choice, Nov 29, 2026: a false bargain is the error to avoid, not a missed one). Read from findings
# already paid for (grades, checks, the record), never from a price; worked out at every report, so a rule can change
# without a model call. On the first 123 answers the model gave no mark of 2 for disruption and rates of 6.4 to 8.8%.
FULL_MOAT, GOOD_MGMT = 4.0, 3.5
SURPLUS_COUNTED = 0.5  # of a positive surplus, with management at least GOOD_MGMT; none below it


def facts(row, scale: float = 1.0) -> dict:
    """What the guards read from a prepared row: grades, the earnings check's topics and normal year, the country, the
    cycle, net debt / EBIT (operating companies), the record's normal earnings (millions, times `scale` to the exchange rate the answer was given at; Y0 out
    where the TTM covers most of it, Dec 6, 2026) and the
    hurdle the discount rate starts from (`hurdle`, from `Treasury_Yield` and `Sovereign_Spread`). A missing grade
    counts as an ordinary one that earns no benefit."""
    lender = row.get("Business_Model") in LENDERS
    moat, mgmt = _num(row.get("Grade_Moat")), _num(row.get("Grade_Mgmt"))
    concept = "Net_Income_Clean" if lender else "Owner_Earnings"
    # Y0 left out where the TTM shares most of its quarters (`_row_years`), so the latest year is not counted twice.
    # The record's normal level, as Value reads it (Dec 6, 2026, was the plain mean, which held a company rising every
    # year at its level of ~1.5 years ago): the latest for a steady climber, the median for a spike or a recovery, the
    # lower of median and mean for a cyclical or a model whose profit holds market gains (`normalise._pick_level`).
    profile = growth_profile(row, concept, _row_years(row, concept, ["Y3", "Y2", "Y1", "Y0", "TTM"], "Y0"))
    mid_cycle = row.get("Cyclical") == True or row.get("Business_Model") in GAINS_INSIDE_MODELS  # noqa: E712
    caps = [_normal_level(profile["vals"], profile["status"], mid_cycle) / 1e6 * scale] if profile["vals"] else []
    nd_ebit = _num(row.get("NetDebt_to_EBIT"))
    if lender or row.get("Financial_Mode") == True:  # noqa: E712  a lender's debt is its business
        nd_ebit = math.nan
    # In US dollars at the check's day rate, not today's: `scale` is then off by the move since the check (accepted).
    normal = _num(row.get("Check_Earnings_Normal_Owner_Earnings")) * scale
    if not lender and not math.isnan(normal):  # a lender's normal year there is after an inflation charge
        caps.append(normal)
    try:
        topics = {t["name"]: t["status"] for t in json.loads(row.get("Check_Earnings_Topics") or "[]")}
    except (TypeError, KeyError, ValueError):
        topics = {}
    return {"lender": lender, "moat": 3.0 if math.isnan(moat) else moat, "mgmt": 3.0 if math.isnan(mgmt) else mgmt,
            "hurdle": hurdle(row.get("Treasury_Yield"), row.get("Sovereign_Spread")),
            "cyclical": row.get("Cyclical") == True,  # noqa: E712
            "cycle": topics.get("Cycle"), "ai": topics.get("AI and robotics"), "net_debt_ebit": nd_ebit,
            "cap": min(caps) if caps else math.nan}  # fmt: skip


def _leverage_mark(net_debt_ebit: float) -> int:
    """The least balance-sheet mark an operating company's net debt / EBIT allows (Dec 6, 2026): 1 above Quality's
    moderate haircut, 2 above its severe one, else 0. Owner earnings are after interest, so the shares carry the debt;
    Quality's haircut moves the rank, not this value. Blank (a lender, no data) sets no floor."""
    if math.isnan(net_debt_ebit):
        return 0
    if net_debt_ebit > Settings.leverage_haircut_operating_severe:
        return 2
    return int(net_debt_ebit > Settings.leverage_haircut_operating_moderate)


def guarded(data: dict, f: dict) -> dict:
    """The assumptions as the arithmetic uses them: the model's, with each risk mark at least what the findings say
    (country risk: management under `GOOD_MGMT`; AI risk: the earnings check's AI topic; a lender's balance sheet; an
    operating company's net debt / EBIT, `_leverage_mark`), earnings at most the record's normal level and the
    earnings check's normal year, a positive surplus cut, and no growth for good
    below a strong moat (`FULL_MOAT`). One guard per risk (user's choice, Dec 4, 2026): the sovereign spread is in the
    hurdle the rate starts from, the earnings cap prices the cycle and the missing growth for good prices a weak moat,
    so none of them also floors its mark (they did: country, earnings stability, moat durability)."""
    m = {k: _num((data.get("marks") or {}).get(k)) for k in MARKS}
    floor = {
        "moat_durability": 0,
        "country_governance": int(f["mgmt"] < GOOD_MGMT),
        "earnings_stability": 0,
        "disruption": {"caution": 1, "fail": 2}.get(f["ai"], 0),
        "balance_sheet": max(int(f["lender"]), _leverage_mark(f.get("net_debt_ebit", math.nan))),
    }
    cases = {}
    for name in CASES:
        c = dict((data.get("cases") or {}).get(name) or {})
        e, surplus, gt = (_num(c.get(k)) for k in ("owner_earnings", "surplus_net", "growth_terminal"))
        if not math.isnan(f["cap"]) and e > f["cap"]:
            c["owner_earnings"] = f["cap"]
        if surplus > 0:
            c["surplus_net"] = surplus * (SURPLUS_COUNTED if f["mgmt"] >= GOOD_MGMT else 0.0)
        if f["moat"] < FULL_MOAT and gt > 0:
            c["growth_terminal"] = 0.0
        cases[name] = c
    return {**data, "marks": {k: max(m[k], floor[k]) for k in MARKS}, "cases": cases}


def guarded_pass(data: dict, shares_m: float, f: dict) -> dict:
    """`value_pass` on the guarded assumptions, and never above what the model's own figures give at the guarded rate:
    where growth costs more than it earns, dropping it would raise the value."""
    safe = guarded(data, f)
    base = f.get("hurdle", RATE_MIN)
    out = value_pass(safe, shares_m, f["moat"], f["lender"], base)
    plain = value_pass({**data, "marks": safe["marks"]}, shares_m, f["moat"], f["lender"], base)
    return {"Rate": out["Rate"], **{k: min(out[k], plain[k]) for k in ("Low", "Base", "High")}, "Data": safe}


TRAP_TOPICS = ("secular_decline", "flattered_earnings", "value_never_arrives", "debt_funding", "poor_reinvestment",
               "obsolescence", "accounting")  # fmt: skip


def trap_marks(data: dict) -> dict[str, str] | None:
    """A pass's mark on each of `TRAP_TOPICS`; None when one, or the pass's own verdict (`trap`, which `trap_of`
    reads), is missing or unreadable (the pass is asked again)."""
    given = data.get("trap_topics")
    if not isinstance(given, dict) or str(data.get("trap") or "").strip().lower() not in TRAPS:
        return None
    marks = {t: str(given.get(t) or "").strip().lower() for t in TRAP_TOPICS}
    return marks if all(v in TRAPS for v in marks.values()) else None


def trap_of(one: dict, two: dict) -> tuple[str | None, str]:
    """The trap verdict worked out from both passes' seven marks (user's choice, Nov 29, 2026: asked for one verdict the
    model said "possible" to 7 of 8, Want Want included). Likely: any topic, or a pass's own verdict, likely. Possible:
    any topic is. The reason is the worse pass's. None unless both passes gave every mark. Dec 4, 2026 (user's choice):
    "possible" marks no longer add up to likely (three in both passes, or decline with value kept from owners made 34
    of 122 likely, the low case and the guards already pricing the same doubts; 2 now). Dec 5, 2026 (user's choice):
    possible or none is each pass's own verdict, which weighs the seven points; a topic marked possible no longer
    makes the company possible (every one of 126 passes marked some point possible, so none was ever "none"). A
    likely topic still makes it likely. None also when a pass gives no readable verdict of its own."""
    marks = [trap_marks(d) for d in (one, two)]
    if any(m is None for m in marks):
        return None, ""
    said = [(str(d.get("trap") or "").strip().lower(), str(d.get("trap_reason") or "").strip()) for d in (one, two)]
    reason = max(said, key=lambda x: TRAPS.index(x[0]))[1]
    every = [v for m in marks for v in m.values()]
    if "likely" in every or any(v == "likely" for v, _ in said):
        return "likely", reason
    return ("possible" if any(v == "possible" for v, _ in said) else "none"), reason


def add_margin(df: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """`df` with `IV_1`, `IV_2` (the two passes' base values per share, after the guards), `IV` (the lower: the most
    conservative, user's choice), `IV_Low` (the lower of the two low cases), `IV_High`, `IV_Rate`, `IV_Growth`,
    `IV_Spread`, `MoS` and `MoS_Low` (over `IV`, over `IV_Low`) and `IV_Trap`, at today's exchange rate and price. Blank
    without a stored value or after a split (`SPLIT_JUMP`). `IV_Data_*` hold the assumptions as used."""
    cols = ["IV_1", "IV_2", "IV", "IV_Low", "IV_High", "IV_Rate", "IV_Growth", "IV_Spread", "MoS", "MoS_Low"]
    out = {c: [math.nan] * len(df) for c in cols}
    text: dict[str, list] = {
        c: [None] * len(df) for c in ("IV_Data_1", "IV_Data_2", "IV_Date", "IV_Trap", "IV_Trap_Reason")
    }
    rows = {} if stored.empty else stored.drop_duplicates("Ticker", keep="last").set_index("Ticker").to_dict("index")
    for i, ticker in enumerate(df["Ticker"]) if rows else ():
        s = rows.get(ticker)
        if s is None:
            continue
        row = df.iloc[i]
        shares, then = newest_shares(row), _num(s.get("Shares_M"))
        if not (shares > 0 and then > 0) or abs(shares / then - 1) > SPLIT_JUMP:
            continue
        rate_then, rate_now = _num(s.get("Fin_Rate")), _num(row.get("Fin_Rate"))
        f = facts(row, today(1.0, rate_now, rate_then))  # the record is at today's rate, the answer at its day's
        try:
            given = [json.loads(s.get(f"Data_{n}")) for n in (1, 2)]
            done = [guarded_pass(d, then, f) for d in given]
        except (TypeError, ValueError, AttributeError):
            continue
        base = [today(d["Base"], rate_then, rate_now) for d in done]
        lowest = 0 if base[0] <= base[1] else 1
        out["IV_1"][i], out["IV_2"][i], out["IV"][i] = base[0], base[1], base[lowest]
        out["IV_Low"][i] = today(min(d["Low"] for d in done), rate_then, rate_now)
        out["IV_High"][i] = today(done[lowest]["High"], rate_then, rate_now)
        out["IV_Rate"][i] = done[lowest]["Rate"]
        used = _num(done[lowest]["Data"]["cases"]["base"].get("growth_terminal"))
        out["IV_Growth"][i] = min(max(used, MIN_GROWTH), MAX_TERMINAL)
        out["IV_Spread"][i] = spread_pct(*base)
        out["MoS"][i] = margin_of_safety(row.get("currentPrice"), base[lowest])
        out["MoS_Low"][i] = margin_of_safety(row.get("currentPrice"), out["IV_Low"][i])
        at = pd.to_datetime(s.get("Valued_At"), errors="coerce")
        trap, reason = trap_of(*given)
        text["IV_Trap"][i], text["IV_Trap_Reason"][i] = trap, reason
        for n, d in enumerate(done, 1):
            breaks = list(d["Data"].get("breaks") or [])
            if trap in ("possible", "likely"):  # the page's card shows it first
                breaks = [f"Value trap ({trap}): {reason}", *breaks]
            text[f"IV_Data_{n}"][i] = json.dumps({**d["Data"], "breaks": breaks})
        text["IV_Date"][i] = f"{at:%Y-%m-%d}" if pd.notna(at) else None
    return df.assign(
        **{c: pd.Series(v, index=df.index, dtype=float) for c, v in out.items()},
        **{c: pd.Series(v, index=df.index, dtype=object) for c, v in text.items()},
    )
