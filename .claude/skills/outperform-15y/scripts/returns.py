"""15-year buy-and-hold arithmetic for the outperform-15y skill: a stock against the S&P 500, both through one engine.

Pure functions (no files, no network) plus a small command line:

    uv run python returns.py check <appraisal.json>   # price-free: Year-10 multiples, OE path (safe before the reveal)
    uv run python returns.py sp500 [<sp500.json>]     # the index's IRR per scenario

The engine, per share, in US dollars: owner earnings per share start at `oe_ps0_usd` (today's exchange rate) and grow
at the case's nominal local-currency rates (years 1-5, 6-10, 11-15), translated each year at `fx_drift_pct` (local
currency against the dollar, + = local currency gains). Each year pays `payout` of owner earnings as a dividend, less
`wht_pct` withholding; year 15 adds the exit, `exit_multiple` x year-15 owner earnings. The IRR of buying at the price
and receiving that stream is the annual total return (dividends reinvested at that same rate). The index is the same
engine with earnings per share = 1 / P/E per unit of price and payout = dividend yield x P/E.

Surplus cash (`surplus_cash_ps_usd`, earnings lens only, already haircut) is carried explicitly at the corporate cash
yield (`CASH_YIELD_PCT` after `CASH_TAX`) into the year-15 exit on full `price`, with the operating entry multiple
net of surplus (Dec 15, 2026, matching `portfolio-6y/scripts/horizon.py` and the retained-cash rule below, so cash-heavy
companies do not compound idle cash at their operating IRR).

Buybacks (Dec 12, 2026): a case may give `buyback`, the share of owner earnings spent on repurchases. `g*` is then
the growth of the business per share before buybacks, and the engine retires shares at each year's price: the entry
multiple (price / owner earnings, known only at the reveal) drifting geometrically to the exit multiple. Accretion
therefore depends on the price, which the appraiser never sees: a cannibal bought cheap retires more of itself. A case
without `buyback` keeps the old meaning (buybacks folded into `g*`), so locked appraisals reveal unchanged.

Ruin (Dec 12, 2026): optional `p_ruin_15y`, the chance over 15 years that the holder loses the business (bankruptcy,
delisting, expropriation, a VIE or fraud), and what is then recovered: `ruin_recovery_ps_usd`, USD per share from the
assets (Dec 13, 2026; capped at the price), or the older `ruin_recovery`, a share of the price. Only the simulation
draws it, as a jump at a uniform year; the bear, base and bull cases stay conditional on survival.

Exit (Dec 13, 2026): `check` prints the price / owner earnings that each case's years 11-15 justify (`implied_exit`)
and warns when the exit chosen is well above it. A warning, like the funding check; the engine is unchanged.

Retained cash (Dec 14, 2026): owner earnings neither paid out, nor spent on buybacks, nor needed for the case's growth
(g / ROIC of it) used to vanish. The identity OE = dividends + buybacks + reinvestment + change in cash now holds: with
`retained` (`{"roic_pct", "keep"}`, set by the reveal from the record's faded ROIC and the management grade, never
written by the appraiser) the rest piles up as cash at `CASH_YIELD_PCT` after `CASH_TAX`, and `keep` of it is added to
the exit, the haircut surplus cash takes (`intrinsic.SURPLUS_COUNTED` with management >= 3.5, none below it, none for
NAV models and lenders, whose retained earnings are inside NAV). Without `retained` nothing changes.

The cycle mix (Dec 15, 2026): a cyclical's appraisal writes `cycle` (trough, normal and boom owner earnings per share
at the record's capacity, their years in 15 for the base and the bear, and a capacity factor); `check` prints the
level the mix gives and warns when a start sits more than `CYCLE_TOL` from it. The engine is unchanged.

The index (Dec 14, 2026): its scenarios give growth per period and a faded ROE, and its exit P/E comes from the same
`implied_exit` the stocks' exits are checked against, so the two sides are valued on one rule (`sp500.json`).
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from datetime import date
from pathlib import Path

YEARS = 15
CASES = ("bear", "base", "bull")
CASE_KEYS = ("g1_5", "g6_10", "g11_15", "payout", "exit_multiple")
Z90 = 1.2815516  # bear and bull read as the 10th and 90th percentiles
# The Year-10 gate is a durability gate, not a growth gate (user, Dec 11, 2026): the base case keeps today's per-share
# earnings power after inflation, the bear case loses at most about 30% of it. Whether the price pays enough for the
# growth there is (or is not) is the reveal's question, against the bar: at a 12% owner yield, earnings flat in real
# terms return about 15% a year. It was 1.5x / 0.85x, which rejected such a business when it paid dividends and passed
# it when the same cash bought back shares (per-share growth).
YEAR10_BASE = 1.0  # base case at least this multiple of today's per-share figure, real USD
YEAR10_BEAR = 0.7  # and the bear case at least this
YEAR10_TOL = 0.05  # "about": within 5% short of either, the analyst's written gate stands
MIN_PRICE = 1e-6  # the effective price never falls to zero when surplus cash exceeds the price
# The stock's exit multiple and the index's share one market-wide valuation factor: in 15 years both sell in the same
# market. 0.5 is a judgement (a company's multiple moves with the market's but mostly with its own record); without it
# the simulation treated the two exits as independent and widened the spread of the difference.
EXIT_RHO = 0.5
MAX_RETIRE = 0.5  # at most half the shares retired in one year, whatever the multiple
RUIN_MAX = 0.5
FUNDING_TOL = 1.25  # required return on new capital this far above the record: name the runway
# The exit multiple tied to the year-15 economics (Dec 13, 2026, after the IRR framework: Williams's present worth,
# Graham's 8.5 + 2g, Marks on Malone's g >= r). A buyer in year 15 pays for the cash a holder can take out, (1 - g /
# ROIC) of owner earnings (which are before growth reinvestment), growing at g, at a normal required return: P/OE =
# (1 - g/ROIC)(1 + g) / (r - g). r is a long-run nominal equity return (about 4.5% risk-free plus 4.5% premium), not
# today's index multiple, which the blind exit must not lean on. ROIC fades halfway toward the median by year 15
# (Koller et al., `references/base-rates.md`). At 9%: flat earnings 11x; 2% growth on 10% ROIC 11.7x; 3% on a 20%
# record 13.7x; 4% on a 30% record 16.6x: the bands SKILL.md gives, now argued from the case.
EXIT_RATE = 9.0
ROIC_MEDIAN = 10.0
ROIC_FADE = 0.5  # share of the spread over the median kept by year 15
EXIT_TOL = 1.25  # an exit this far above the implied multiple needs a named reason
# Retained cash (Dec 14, 2026): what idle cash earns, nominal, in the statements' money (the FX drift applies), and the
# company's tax on it. 3% is about a long-run short rate; the share counted at the exit (`keep`) comes from the reveal.
CASH_YIELD_PCT = 3.0
CASH_TAX = 0.25


def growth_path(case: dict) -> list[float]:
    """The 15 yearly nominal local-currency growth rates, %."""
    return [case["g1_5"]] * 5 + [case["g6_10"]] * 5 + [case["g11_15"]] * 5


def multiple_path(entry: float, exit_multiple: float, years: int = YEARS) -> list[float]:
    """Price / owner earnings in years 1..`years`, drifting geometrically from `entry` (today) to `exit_multiple`."""
    if not (entry > 0 and exit_multiple > 0):
        return [exit_multiple] * years
    return [entry * (exit_multiple / entry) ** (t / years) for t in range(1, years + 1)]


def retained_share(case: dict, g_next: float, roic_pct: float, buyback_record: float = 0.0) -> float:
    """The share of a year's owner earnings that is neither paid out, nor spent on buybacks, nor needed to fund next
    year's growth (`g_next` / ROIC): it piles up as cash. 0 when the growth needs all of it or more. A case without a
    `buyback` field folded its buybacks into `g`; their cash is then the record's spend (`buyback_record`), so it is not
    counted twice, once as growth and again as cash."""
    need = max(g_next, 0.0) / roic_pct if roic_pct > 0 else 1.0
    spent = case["buyback"] if _is_num(case.get("buyback")) else buyback_record
    return max(0.0, 1.0 - case["payout"] - spent - need)


def retained_terms(retained: dict | None) -> tuple[float, float, float]:
    """(ROIC %, share kept at the exit, the record's buyback share) from the reveal's `retained`; (nan, 0, 0) when
    absent or unusable."""
    if not isinstance(retained, dict):
        return math.nan, 0.0, 0.0
    roic, keep, bb = retained.get("roic_pct"), retained.get("keep"), retained.get("buyback_record")
    if not (_is_num(roic) and roic > 0 and _is_num(keep) and keep > 0):
        return math.nan, 0.0, 0.0
    return float(roic), min(float(keep), 1.0), max(0.0, float(bb)) if _is_num(bb) else 0.0


def flows(
    case: dict,
    oe_ps0: float,
    fx_drift_pct: float = 0.0,
    wht_pct: float = 0.0,
    price0: float | None = None,
    retained: dict | None = None,
    surplus: float = 0.0,
) -> list[float]:
    """Cash per share received in years 1..15 (USD), the exit in year 15 included. With `buyback` in the
    case and the price paid (`price0`), each year retires `buyback` / that year's multiple of the shares; owner earnings
    per remaining share rise by as much. With `retained` (see the module's docstring), the owner earnings not paid,
    not bought back and not needed for growth pile up as cash, and `keep` of it is added to the exit. With `surplus`
    (`surplus_cash_ps_usd`, already haircut), the operating entry multiple is net of it while the surplus itself
    compounds at the corporate cash yield into the year-15 exit (Dec 15, 2026, matching `horizon.flows_h`)."""
    oe, shares, out, cash = oe_ps0, 1.0, [], 0.0
    b = case.get("buyback") or 0.0
    surplus_cash = max(0.0, float(surplus or 0.0))
    eff = max(price0 - surplus_cash, MIN_PRICE) if price0 and surplus_cash > 0 else price0
    path = multiple_path(eff / oe_ps0, case["exit_multiple"]) if b > 0 and eff and oe_ps0 > 0 else None
    roic, keep, bb_record = retained_terms(retained)
    gs = growth_path(case)
    cash_rate = CASH_YIELD_PCT * (1 - CASH_TAX) / 100
    for t, g in enumerate(gs):
        oe *= (1 + g / 100) * (1 + fx_drift_pct / 100)  # per original share, before buybacks
        out.append(case["payout"] * oe / shares * (1 - wht_pct / 100))
        if surplus_cash > 0:
            surplus_cash *= (1 + cash_rate) * (1 + fx_drift_pct / 100)
        if keep > 0:  # cash per original share, in dollars: last year's pile earns its yield, this year's adds
            g_next = gs[t + 1] if t + 1 < len(gs) else g
            cash = cash * (1 + cash_rate) * (1 + fx_drift_pct / 100) + oe * retained_share(case, g_next, roic, bb_record)
        if path:
            shares *= 1 - min(b / path[t], MAX_RETIRE)
    out[-1] += (case["exit_multiple"] * oe + keep * cash + surplus_cash) / shares
    return out


def effective_price(app: dict, price_usd: float) -> float:
    """The price less the surplus cash per share (earnings lens only; NaN stays NaN)."""
    if not price_usd > 0:
        return price_usd
    return max(price_usd - _surplus(app), MIN_PRICE)


def irr(price: float, cash: list[float]) -> float:
    """The annual rate, %, at which `cash` (years 1..n) is worth `price` today. Bisection between -99% and 200%:
    `math.inf` above that range, -100 below it (the cash never repays the price); NaN without a price."""
    if not price > 0:
        return math.nan

    rev = cash[::-1]

    def npv(r: float) -> float:  # Horner's rule on v = 1 / (1 + r): the same sum, without a power per term
        v, acc = 1 / (1 + r), 0.0
        for c in rev:
            acc = (acc + c) * v
        return acc - price

    def npv_d(r: float) -> tuple[float, float]:  # the value and its derivative in r, in one pass
        v, acc, dacc = 1 / (1 + r), 0.0, 0.0
        for c in rev:  # acc_k = (acc_{k-1} + c) v, so d acc_k / dv = (acc_{k-1} + c) + v d acc_{k-1} / dv
            dacc = (acc + c) + v * dacc
            acc = (acc + c) * v
        return acc - price, dacc * -(v * v)

    lo, hi = -0.99, 2.0
    if npv(hi) > 0:
        return math.inf
    if npv(lo) < 0:
        return -100.0
    if any(c < 0 for c in cash):  # several roots are possible: plain bisection, whose root the engine always took
        for _ in range(60):
            mid = (lo + hi) / 2
            if npv(mid) > 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2 * 100
    # Non-negative cash has one root: Newton inside the bracket, bisecting whenever a step would leave it (Dec 15,
    # 2026: the simulation's cost). The same root as the bisection, to about 1e-11 points.
    r = 0.1 if lo < 0.1 < hi else (lo + hi) / 2
    for _ in range(100):
        f, d = npv_d(r)
        if f > 0:
            lo = r
        else:
            hi = r
        step = f / d if d != 0 else math.nan
        nxt = r - step if math.isfinite(step) else math.nan
        if not (lo < nxt < hi):
            nxt = (lo + hi) / 2
        if abs(nxt - r) < 1e-13 or hi - lo < 1e-13:
            return nxt * 100
        r = nxt
    return (lo + hi) / 2 * 100


def _surplus(app: dict) -> float:
    v = app.get("surplus_cash_ps_usd")
    return max(0.0, float(v)) if _is_num(v) else 0.0


def _fx_sd(app: dict) -> float:
    v = app.get("fx_drift_sd_pct")
    return max(0.0, float(v)) if _is_num(v) else 0.0


def _is_num(v) -> bool:
    """A finite int or float, and not a bool (a subclass of int)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def case_irr(app: dict, name: str, price_usd: float) -> float:
    case = app["cases"][name]
    oe0 = case.get("oe_ps0_usd", app["oe_ps0_usd"])
    surplus = _surplus(app)
    return irr(price_usd, flows(case, oe0, app.get("fx_drift_pct", 0.0), app.get("wht_pct", 0.0), price_usd,
                                app.get("retained"), surplus))


def required_roiic(case: dict) -> float:
    """The return on new capital, %, that the case's growth needs if retained cash funds it: average nominal growth of
    the business / (1 - payout - buyback). NaN when nothing is retained (growth then has to come from pricing, margin or
    negative working capital, which the memo must name)."""
    kept = 1 - case["payout"] - (case.get("buyback") or 0.0)
    g = sum(growth_path(case)) / YEARS
    return g / kept if kept > 0.02 and g > 0 else (0.0 if g <= 0 else math.nan)


def funding_warnings(app: dict, record: dict[str, float]) -> list[str]:
    """Each case whose growth needs a return on new capital above `FUNDING_TOL` x the best of the record
    (`Incremental_ROIC`, `ROIC_Ex_Goodwill`, in %). A warning, not a rule: asset-light growth, pricing power and
    negative working capital grow without retained cash, and the memo must say which applies."""
    best = max((v for v in record.values() if _is_num(v) and v > 0), default=math.nan)
    out = []
    for name in CASES:
        need = required_roiic(app["cases"][name])
        if math.isnan(need):
            out.append(f"{name}: growth with nothing retained (payout + buyback near 1): name its source")
        elif not math.isnan(best) and need > best * FUNDING_TOL:
            out.append(f"{name}: growth needs {need:.0f}% on new capital; the record's best is {best:.0f}% "
                       "(name the runway, or lower g)")  # fmt: skip
    return out


def faded_roic(record: dict[str, float]) -> float:
    """The return on capital, %, a year-15 buyer can count on: the record's `ROIC_Ex_Goodwill` (the level; the
    incremental return is too noisy over five years, from -50% to 100% on real names), else `Incremental_ROIC`,
    keeping `ROIC_FADE` of its spread over `ROIC_MEDIAN`. NaN without a record."""
    v = record.get("ROIC_Ex_Goodwill", record.get("Incremental_ROIC"))
    return ROIC_MEDIAN + (v - ROIC_MEDIAN) * ROIC_FADE if _is_num(v) else math.nan


def implied_exit(case: dict, roic_pct: float, fx_drift_pct: float = 0.0, r_pct: float = EXIT_RATE) -> float:
    """The price / owner earnings in year 15 that the case's own years 11-15 justify (see `EXIT_RATE`): growth g =
    `g11_15` plus the FX drift (dollar terms), P/OE = (1 - g/ROIC)(1 + g) / (r - g). NaN without a ROIC, when g >= r
    (Malone's infinite value) or when g >= ROIC (no cash left for holders)."""
    g = (case["g11_15"] + fx_drift_pct) / 100
    r, roic = r_pct / 100, roic_pct / 100
    if not (_is_num(roic) and roic > 0) or g >= r or (g > 0 and g >= roic):
        return math.nan
    kept = 1 - g / roic if g > 0 else 1.0  # shrinking: nothing needs reinvesting
    return kept * (1 + g) / (r - g)


def exit_warnings(app: dict, record: dict[str, float]) -> list[str]:
    """Each case whose exit is above `EXIT_TOL` x the multiple its years 11-15 justify, or whose late growth reaches the
    required return. A warning, not a rule: name the reason (a ROIC that will not fade, a longer runway) or lower it."""
    roic, drift, out = faded_roic(record), app.get("fx_drift_pct", 0.0), []
    for name in CASES:
        c = app["cases"][name]
        if c["g11_15"] + drift >= EXIT_RATE:
            out.append(f"{name}: years 11-15 grow {c['g11_15'] + drift:.1f}% a year in USD, at or above the {EXIT_RATE:g}% "
                       "a buyer requires: no multiple is finite (Malone); lower g11_15")  # fmt: skip
            continue
        fair = implied_exit(c, roic, drift)
        if not math.isnan(fair) and c["exit_multiple"] > fair * EXIT_TOL:
            out.append(f"{name}: exit {c['exit_multiple']:g}x against {fair:.1f}x that g11_15 {c['g11_15']:g}% on a "
                       f"faded ROIC of {roic:.0f}% justifies (name the reason or lower it)")  # fmt: skip
    return out


def implied_growth(app: dict, price_usd: float, target_irr: float, case: str = "base") -> float:
    """The constant 15-year growth, %, at which `case` (its payout, buyback and exit kept) returns `target_irr` at
    `price_usd`: what the price already asks of the business. NaN outside -30..60%."""
    lo, hi = -30.0, 60.0

    def at(g: float) -> float:
        c = {**app["cases"][case], "g1_5": g, "g6_10": g, "g11_15": g}
        return case_irr({**app, "cases": {**app["cases"], case: c}}, case, price_usd)

    if not (at(lo) <= target_irr <= at(hi)):
        return math.nan
    for _ in range(80):
        mid = (lo + hi) / 2
        if at(mid) < target_irr:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def year10_multiple(app: dict, name: str, us_inflation_pct: float) -> float:
    """Year-10 owner earnings per share over today's, in real US dollars (the Year-10 durability gate)."""
    case = app["cases"][name]
    oe = case.get("oe_ps0_usd", app["oe_ps0_usd"])  # a case may start lower; measured against today's level
    for g in growth_path(case)[:10]:
        oe *= (1 + g / 100) * (1 + app.get("fx_drift_pct", 0.0) / 100)
    return oe / app["oe_ps0_usd"] / (1 + us_inflation_pct / 100) ** 10


def year10_gate(app: dict, us_inflation_pct: float) -> tuple[str, dict[str, float]]:
    """The Year-10 gate on one lens view: ("pass" | "near" | "fail", {bear, base multiples}). "pass": base >=
    YEAR10_BASE and bear >= YEAR10_BEAR. "near": short of one but within YEAR10_TOL of it (the rule says "about":
    the analyst's written gate stands). "fail": further short; the reveal overrides a written pass."""
    m = {k: year10_multiple(app, k, us_inflation_pct) for k in ("bear", "base")}
    if m["base"] >= YEAR10_BASE and m["bear"] >= YEAR10_BEAR:
        return "pass", m
    if m["base"] >= YEAR10_BASE * (1 - YEAR10_TOL) and m["bear"] >= YEAR10_BEAR * (1 - YEAR10_TOL):
        return "near", m
    return "fail", m


def sp500_exit(s: dict) -> float:
    """The index's year-15 P/E in a scenario: `exit_pe` when given (the older form), else the multiple its own years
    11-15 justify on its faded ROE (`implied_exit`, the rule the stocks' exits are checked against; Dec 14, 2026)."""
    if _is_num(s.get("exit_pe")):
        return float(s["exit_pe"])
    return implied_exit({"g11_15": s["g11_15"]}, s["roe_faded_pct"])


def sp500_case(sp: dict, name: str) -> tuple[dict, float]:
    """The index scenario as an engine case and its price (1 unit, earnings 1 / P/E). Growth per period (`g1_5`,
    `g6_10`, `g11_15`), or one `eps_growth_pct` for all fifteen years (the older form)."""
    s = sp["scenarios"][name]
    pe, dy = sp["trailing_pe"], sp["dividend_yield_pct"] / 100
    g = {k: s.get(k, s.get("eps_growth_pct")) for k in ("g1_5", "g6_10", "g11_15")}
    case = {**g, "payout": dy * pe, "exit_multiple": sp500_exit(s)}
    return case, 1.0 / pe


def sp500_irr(sp: dict, name: str) -> float:
    case, eps0 = sp500_case(sp, name)
    return irr(1.0, flows(case, eps0, 0.0, sp.get("wht_pct", 0.0)))


def _draw(bear: float, base: float, bull: float, z: float) -> float:
    """A two-piece normal through bear (P10), base (median) and bull (P90)."""
    return base + z * ((base - bear) if z < 0 else (bull - base)) / Z90


def simulate(
    app: dict,
    sp: dict,
    price_usd: float,
    margin: float,
    n: int = 5000,
    seed: int = 0,
    min_exit: float = 1.0,
) -> dict:
    """P(stock IRR - index IRR >= margin) and P(stock IRR >= index IRR). Each draw moves all of a side's assumptions
    together (one z for the stock, an independent one for the index): good and bad years come as a package. The
    exit multiples share a market factor (`EXIT_RHO`, Dec 12, 2026): the stock's exit is drawn on
    `rho x z_index + sqrt(1 - rho^2) x z_stock`.
    `min_exit` floors the stock's drawn exit multiple (1.0 for earnings; 0.2 for NAV, where bear exits sit below 1x).
    `fx_drift_sd_pct` (optional, chosen blind) is the uncertainty of the 15-year average FX drift: the stock's drift is
    drawn as `fx_drift_pct + sd x z` with its own independent z (Dec 11, 2026). Missing or 0 keeps it fixed.
    `p_ruin_15y` (optional) replaces that share of the draws by a ruin at a uniform year: dividends until then, and
    `ruin_recovery` x the price paid in that year."""
    rng = random.Random(seed)
    sp_cases = {k: sp500_case(sp, k) for k in CASES}
    eps0 = sp_cases["base"][1]
    c = app["cases"]
    oe0s = [c[k].get("oe_ps0_usd", app["oe_ps0_usd"]) for k in CASES]
    surplus = _surplus(app)
    drift, drift_sd = app.get("fx_drift_pct", 0.0), _fx_sd(app)
    p_ruin = ruin(app)[0]
    recovered = ruin_cash(app, price_usd)
    keys =CASE_KEYS + (("buyback",) if any(c[k].get("buyback") for k in CASES) else ())
    w = math.sqrt(1 - EXIT_RHO**2)
    beat = edge = 0
    diffs = []
    for _ in range(n):
        z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
        stock = {k: _draw(*(c[x].get(k, 0.0) for x in CASES), z1) for k in keys}
        stock["exit_multiple"] = max(_draw(*(c[x]["exit_multiple"] for x in CASES), EXIT_RHO * z2 + w * z1), min_exit)
        stock["payout"] = min(max(stock["payout"], 0.0), 1.0)
        if "buyback" in stock:
            stock["buyback"] = min(max(stock["buyback"], 0.0), 1.0 - stock["payout"])
        oe0 = max(_draw(*oe0s, z1), 1e-9)
        idx = {k: _draw(*(sp_cases[x][0][k] for x in CASES), z2) for k in CASE_KEYS}
        idx["exit_multiple"] = max(idx["exit_multiple"], 1.0)
        fx = drift + drift_sd * rng.gauss(0, 1) if drift_sd > 0 else drift
        cash = flows(stock, oe0, fx, app.get("wht_pct", 0.0), price_usd, app.get("retained"), surplus)
        if p_ruin > 0 and rng.random() < p_ruin:
            year = rng.randrange(YEARS)
            stock_cash = cash[:year] + [recovered]
            cash = stock_cash + [0.0] * (YEARS - len(stock_cash))
        a = irr(price_usd, cash)
        b = irr(1.0, flows(idx, eps0, 0.0, sp.get("wht_pct", 0.0)))
        d = a - b
        diffs.append(d)
        beat += d >= 0
        edge += d >= margin
    diffs.sort()
    return {"p_edge": edge / n, "p_beat": beat / n, "diff_p10": diffs[n // 10], "diff_p50": diffs[n // 2],
            "diff_p90": diffs[9 * n // 10], "n": n}  # fmt: skip


def ruin(app: dict) -> tuple[float, float]:
    """(`p_ruin_15y`, `ruin_recovery`), both fractions; (0, 0) when not given."""
    p, r = app.get("p_ruin_15y"), app.get("ruin_recovery")
    return (min(max(float(p), 0.0), RUIN_MAX) if _is_num(p) else 0.0,
            min(max(float(r), 0.0), 1.0) if _is_num(r) else 0.0)  # fmt: skip


def ruin_cash(app: dict, paid: float) -> float:
    """Cash per share recovered in a ruin (Dec 13, 2026). `ruin_recovery_ps_usd`, a liquidation value per share
    anchored on the assets (Graham's NCAV, tangible book), is capped at the price paid: what a holder recovers is set
    by the assets, not by the price, so a blind fraction of the price hid a price assumption. Without it, the older
    `ruin_recovery` x the price, so locked appraisals reveal unchanged."""
    v = app.get("ruin_recovery_ps_usd")
    if _is_num(v):
        return min(max(float(v), 0.0), paid) if paid > 0 else 0.0
    return ruin(app)[1] * paid


def max_price(app: dict, target_irr: float, case: str = "base") -> float:
    """The price (USD) at which `case` returns exactly `target_irr` %: higher price, lower return."""
    lo, hi = 1e-9, 1e9
    if not case_irr(app, case, lo) > target_irr:  # even near zero it falls short: no price works
        return math.nan
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if case_irr(app, case, mid) > target_irr:
            lo = mid
        else:
            hi = mid
    return lo


def exit_sensitivity(app: dict, price_usd: float, factors=(0.75, 1.5, 2.0)) -> dict[float, float]:
    """The base case's IRR with its exit multiple scaled by each factor: how much the verdict rests on the exit."""
    out = {}
    for f in factors:
        b = {**app, "cases": {**app["cases"], "base": {**app["cases"]["base"]}}}
        b["cases"]["base"]["exit_multiple"] = app["cases"]["base"]["exit_multiple"] * f
        out[f] = case_irr(b, "base", price_usd)
    return out


# Two lenses (Dec 10, 2026, after Brookfield): owner earnings per share (top-level `oe_ps0_usd` + `cases`), and net
# asset value per share (`nav`: `nav_ps0_usd` + `cases`, where `payout` = dividend / NAV and `exit_multiple` = price /
# NAV in year 15). Holdings, asset managers and insurers compound NAV; their consolidated earnings may not measure the
# parent. `primary_lens` (earnings | nav | both, chosen blind) says which governs; with both, the lower result does.
LENSES = ("earnings", "nav")
PRIMARY = ("earnings", "nav", "both")


def lens(app: dict, name: str) -> dict | None:
    """The appraisal seen through one lens, in the engine's shape (`oe_ps0_usd`, `cases`); None when not given."""
    if name == "earnings":
        return app if isinstance(app.get("cases"), dict) else None
    nav = app.get("nav")
    if not isinstance(nav, dict):
        return None
    cases = {k: {**v, **({"oe_ps0_usd": v["nav_ps0_usd"]} if "nav_ps0_usd" in v else {})}
             for k, v in (nav.get("cases") or {}).items()}  # fmt: skip
    return {**app, "oe_ps0_usd": nav.get("nav_ps0_usd"), "cases": cases, "surplus_cash_ps_usd": 0.0,
            "retained": None}  # retained earnings are inside NAV already


def primary(app: dict) -> str:
    return app.get("primary_lens") or ("both" if lens(app, "nav") and lens(app, "earnings") else
                                       "nav" if lens(app, "nav") else "earnings")  # fmt: skip


def governing(app: dict) -> list[str]:
    """The lenses whose results decide the verdict."""
    p = primary(app)
    return list(LENSES) if p == "both" else [p]


REQUIRED = ("ticker", "written_at", "fx_drift_pct", "wht_pct", "gates", "us_inflation_pct")


# Plausible ranges, to catch unit slips (a payout of 60 meant as 0.60, a percentage written as a fraction).
PAYOUT_MAX = {"earnings": 1.2, "nav": 0.3}  # dividends / owner earnings; dividends / NAV
GROWTH_MIN = -100.0
WHT_RANGE = (0.0, 60.0)
FX_DRIFT_MAX = 10.0  # |% a year|
FX_SD_MAX = 6.0
# Growth in percent (Dec 14, 2026: a test-retest agent wrote 0.05 for 5%). Every rate of every case below this, and
# not all zero, is a unit slip, not a judgement.
FRACTION_GROWTH = 0.2


def _validate_lens(view: dict | None, name: str, start: str) -> list[str]:
    if view is None:
        return [f"{name} lens missing (primary_lens names it)"]
    bad = []
    for c in CASES:
        case = (view.get("cases") or {}).get(c)
        if not isinstance(case, dict):
            bad.append(f"{name}: missing case {c}")
            continue
        missing = [k for k in CASE_KEYS if not _is_num(case.get(k))]
        bad += [f"{name} {c}: missing {k} (a finite number, not a bool)" for k in missing]
        if "payout" not in missing and not 0 <= case["payout"] <= PAYOUT_MAX[name]:
            bad.append(f"{name} {c}: payout {case['payout']} outside 0..{PAYOUT_MAX[name]} (a fraction, not %)")
        if "exit_multiple" not in missing and case["exit_multiple"] <= 0:
            bad.append(f"{name} {c}: exit_multiple must be above zero")
        bad += [f"{name} {c}: {k} must be above {GROWTH_MIN:g}%" for k in ("g1_5", "g6_10", "g11_15")
                if k not in missing and case[k] <= GROWTH_MIN]  # fmt: skip
        if "oe_ps0_usd" in case and not (_is_num(case["oe_ps0_usd"]) and case["oe_ps0_usd"] > 0):
            bad.append(f"{name} {c}: its own start must be a number above zero")
        if "buyback" in case:
            bb = case["buyback"]
            if not (_is_num(bb) and 0 <= bb <= 1):
                bad.append(f"{name} {c}: buyback must be a fraction in 0..1 (share of owner earnings)")
            elif "payout" not in missing and case["payout"] + bb > PAYOUT_MAX[name]:
                bad.append(f"{name} {c}: payout + buyback above {PAYOUT_MAX[name]}")
    gs = [case[k] for c in CASES for case in [(view.get("cases") or {}).get(c) or {}]
          for k in ("g1_5", "g6_10", "g11_15") if _is_num(case.get(k))]  # fmt: skip
    if gs and any(gs) and max(abs(g) for g in gs) < FRACTION_GROWTH:
        bad.append(f"{name}: every growth rate is below {FRACTION_GROWTH:g}% a year: written as fractions (0.05 for 5%)? "
                   "Growth is in percent")  # fmt: skip
    v = view.get("oe_ps0_usd")
    if not _is_num(v) or v <= 0:
        bad.append(f"{start} must be a number above zero (a loss-maker has nothing to compound)")
    return bad


def validate(app: dict) -> list[str]:
    """What is missing or impossible in an appraisal; empty when it can be used."""
    bad = [f"missing {k}" for k in REQUIRED if k not in app]
    if app.get("primary_lens") not in (None, *PRIMARY):
        bad.append(f"primary_lens must be one of {PRIMARY}")
    if not lens(app, "earnings") and not lens(app, "nav"):
        bad.append("no lens: give `oe_ps0_usd` + `cases` (earnings) and/or `nav` (net asset value)")
    for name in LENSES:
        view = lens(app, name)
        if view is not None or name in governing(app):
            bad += _validate_lens(view, name, "oe_ps0_usd" if name == "earnings" else "nav.nav_ps0_usd")
    if "surplus_cash_ps_usd" in app and app["surplus_cash_ps_usd"] is not None:
        sc = app["surplus_cash_ps_usd"]
        if not _is_num(sc) or sc < 0:
            bad.append("surplus_cash_ps_usd must be a non-negative number")
    if "wht_pct" in app and not (_is_num(app["wht_pct"]) and WHT_RANGE[0] <= app["wht_pct"] <= WHT_RANGE[1]):
        bad.append(f"wht_pct must be a number in {WHT_RANGE[0]:g}..{WHT_RANGE[1]:g} (percent)")
    if "fx_drift_pct" in app and not (_is_num(app["fx_drift_pct"]) and abs(app["fx_drift_pct"]) <= FX_DRIFT_MAX):
        bad.append(f"fx_drift_pct must be a number within ±{FX_DRIFT_MAX:g} (% a year)")
    if "us_inflation_pct" in app and not _is_num(app["us_inflation_pct"]):
        bad.append("us_inflation_pct must be a number (percent)")
    for k, hi in (("p_ruin_15y", RUIN_MAX), ("ruin_recovery", 1.0)):
        v = app.get(k)
        if v is not None and not (_is_num(v) and 0 <= v <= hi):
            bad.append(f"{k} must be a fraction in 0..{hi:g}")
    rps = app.get("ruin_recovery_ps_usd")
    if rps is not None and not (_is_num(rps) and rps >= 0):
        bad.append("ruin_recovery_ps_usd must be a non-negative number (USD per share)")
    sd = app.get("fx_drift_sd_pct")
    if sd is not None and not (_is_num(sd) and 0 <= sd <= FX_SD_MAX):
        bad.append(f"fx_drift_sd_pct must be a number in 0..{FX_SD_MAX:g} (% a year)")
    gates = app.get("gates") or {}
    bad += [f"gates: missing {g}" for g in ("forensic", "year10", "business") if gates.get(g) not in ("pass", "fail")]
    return bad


# Since the record (Dec 14, 2026): what the company reported and did after the newest period the pipeline holds. Want
# Want's half-year (profit -40%, no interim dividend) and ANTA's EUR 1.5bn PUMA stake were both public and both missed,
# because nothing asked for them. Required of every new appraisal; locked ones re-reveal without it.
SINCE_RECORD_KEYS = ("latest_period", "source", "results", "dividend_declared", "capital_actions", "effect")
# A watch signal is a test for the next report: a figure and a direction that breaks it, or an event that does.
SIGNAL_DIRECTION = re.compile(
    r"(<|>|≤|≥|\b(below|above|under|over|less than|more than|falls?|rises?|drops?|exceeds?)\b)", re.IGNORECASE
)
SIGNAL_EVENT = re.compile(r"\b(cut|cuts|skipped|suspended|halved|omitted|negative|impairment|write-?off)\b", re.IGNORECASE)


def vague_signals(signals) -> list[str]:
    """The watch signals that are not testable: neither a figure with a direction (`margin below 18%`) nor an event
    (`dividend skipped`)."""
    out = []
    for sig in signals or []:
        text = str(sig)
        if not ((re.search(r"\d", text) and SIGNAL_DIRECTION.search(text)) or SIGNAL_EVENT.search(text)):
            out.append(text)
    return out


def _is_date(v) -> bool:
    try:
        date.fromisoformat(str(v).strip()[:10])
        return True
    except ValueError:
        return False


def validate_new(app: dict) -> list[str]:
    """`validate`, plus what a new appraisal must carry (Dec 14, 2026): the since-the-record findings, and watch
    signals that can be tested. Used by `check` and by a first reveal or `--reappraise`; never by a price refresh or
    a re-gate of a locked appraisal, which keep the rules they were written under."""
    bad = validate(app)
    since = app.get("since_record")
    if not isinstance(since, dict):
        bad.append("since_record missing (SKILL.md step 1c): " + ", ".join(SINCE_RECORD_KEYS))
    else:
        bad += [f"since_record: {k} empty" for k in SINCE_RECORD_KEYS if not str(since.get(k) or "").strip()]
        if str(since.get("latest_period") or "").strip() and not _is_date(since["latest_period"]):
            bad.append("since_record: latest_period must be a date (YYYY-MM-DD), the newest period read")
    signals = app.get("watch_signals")
    if not signals:
        bad.append("watch_signals missing (2-4 testable signals)")
    bad += [f"watch signal not testable (needs a figure and a direction such as below/above): {s!r}"
            for s in vague_signals(signals)]  # fmt: skip
    if "cycle" in app or cycle_required(app):
        bad += validate_cycle(app.get("cycle")) if "cycle" in app else [
            "cycle missing (SKILL.md step 2b): the dossier showed the cycle block; write states_ps_usd, years_in_15, "
            "bear_years_in_15, capacity_factor and capacity_source"]  # fmt: skip
    return bad


# The cycle mix (Dec 15, 2026, after Warrior Met Coal): a cyclical's start is the 15-year average of its trough, normal
# and boom years at today's capacity, not the median year or the check's normal margin, which give the booms no
# weight. HCC's re-appraisal started at $4.50 against a $6.02 record mean taken before its new mine roughly doubled
# volume, and its bear at the trough year declining for 15 years. The block makes the frequency of booms and the
# capacity step explicit and checkable; the bear reads as the P10 of 15-year averages, which still hold cycles.
CYCLE_STATES = ("trough", "normal", "boom")
CYCLE_TOL = 0.15  # a start this far from the mix needs a named reason in `cycle_notes`
CYCLE_WORK = Path(__file__).resolve().parents[4] / "output" / "analyses" / ".work"


def cycle_level(cycle: dict, years_key: str = "years_in_15") -> float:
    """Owner earnings per share (USD) the mix gives: sum of state x years / 15, times `capacity_factor`."""
    states, years = cycle["states_ps_usd"], cycle[years_key]
    return sum(states[s] * years[s] for s in CYCLE_STATES) / YEARS * cycle["capacity_factor"]


def validate_cycle(cycle) -> list[str]:
    """What is missing or impossible in a `cycle` block; empty when usable."""
    if not isinstance(cycle, dict):
        return ["cycle must be an object (SKILL.md step 2b)"]
    bad = []
    states = cycle.get("states_ps_usd")
    if not isinstance(states, dict) or not all(_is_num(states.get(s)) for s in CYCLE_STATES):
        bad.append("cycle: states_ps_usd needs trough, normal and boom (USD per share at the record's capacity)")
    elif not states["trough"] <= states["normal"] <= states["boom"] or states["normal"] <= 0:
        bad.append("cycle: states must run trough <= normal <= boom, normal above zero")
    for key in ("years_in_15", "bear_years_in_15"):
        y = cycle.get(key)
        if not isinstance(y, dict) or not all(_is_num(y.get(s)) and y[s] >= 0 for s in CYCLE_STATES):
            bad.append(f"cycle: {key} needs trough, normal and boom years (non-negative numbers)")
        elif abs(sum(y[s] for s in CYCLE_STATES) - YEARS) > 1e-6:
            bad.append(f"cycle: {key} must sum to {YEARS}")
    if not (_is_num(cycle.get("capacity_factor")) and cycle["capacity_factor"] > 0):
        bad.append("cycle: capacity_factor must be a number above zero (today's capacity / the record's)")
    if not str(cycle.get("capacity_source") or "").strip():
        bad.append("cycle: capacity_source empty (the report figures behind the capacity factor)")
    return bad


def _dossier_through_cycle(ticker: str, work: Path = CYCLE_WORK) -> float:
    """The dossier's through-cycle owner earnings per share (NaN when its cycle block was not shown or no dossier)."""
    try:
        text = (work / f"{ticker}_dossier.md").read_text(encoding="utf-8")
    except OSError:
        return math.nan
    m = re.search(r'"oe_ps0_usd_through_cycle": (-?[0-9.]+(?:e-?\d+)?)', text)
    return float(m.group(1)) if m else math.nan


def cycle_required(app: dict, work: Path = CYCLE_WORK) -> bool:
    """A new appraisal with an earnings lens writes `cycle` when the dossier showed the cycle block (SKILL.md step 2b),
    seen through its `cycle_notes` or the dossier's through-cycle figure."""
    if lens(app, "earnings") is None:
        return False
    return bool(str(app.get("cycle_notes") or "").strip()) or _is_num(_dossier_through_cycle(app.get("ticker", ""), work))


def cycle_warnings(app: dict) -> list[str]:
    """Starts more than `CYCLE_TOL` from the mix: the base start against `years_in_15`, the bear's against
    `bear_years_in_15`. Each needs a named reason in `cycle_notes`."""
    cycle = app.get("cycle")
    if lens(app, "earnings") is None or validate_cycle(cycle):
        return []
    out = []
    bear = app["cases"]["bear"].get("oe_ps0_usd", app["oe_ps0_usd"])
    for label, have, key in (("start", app["oe_ps0_usd"], "years_in_15"), ("bear start", bear, "bear_years_in_15")):
        want = cycle_level(cycle, key)
        if want > 0 and abs(have / want - 1) > CYCLE_TOL:
            out.append(f"{label} ${have:.4g} is {have / want - 1:+.0%} from the mix's ${want:.4g}: name the reason in "
                       "`cycle_notes` (a capacity, cost or demand fact the mix lacks) or move it")  # fmt: skip
    return out


def _check(path: str) -> None:
    app = json.loads(Path(path).read_text(encoding="utf-8"))
    bad = validate_new(app)
    if bad:
        print("Appraisal not usable:\n- " + "\n- ".join(bad))
        sys.exit(1)
    infl = app["us_inflation_pct"]
    print(f"{app['ticker']}: FX drift {app['fx_drift_pct']:+.2f}%/yr, withholding {app['wht_pct']:.0f}%, "
          f"US inflation {infl:.1f}%; primary lens: {primary(app)}")  # fmt: skip
    for lname, unit in (("earnings", "OE"), ("nav", "NAV")):
        view = lens(app, lname)
        if view is None:
            continue
        mark = " (governs)" if lname in governing(app) else " (shown only)"
        surplus = _surplus(view)
        extra = (
            f"; surplus cash ${surplus:.4g}/share, compounded at {CASH_YIELD_PCT * (1 - CASH_TAX):.2g}% into year 15"
            if surplus > 0 else ""
        )
        print(f"  {lname} lens{mark}: {unit}/share today ${view['oe_ps0_usd']:.4g}{extra}")
        for name in CASES:
            c = view["cases"][name]
            cash = flows(c, c.get("oe_ps0_usd", view["oe_ps0_usd"]), app["fx_drift_pct"], 0.0)
            v15 = cash[-1] / (c["exit_multiple"] + c["payout"])  # year 15 pays payout x base plus the exit
            print(f"    {name:4}: Year-10 {unit}/share {year10_multiple(view, name, infl):.2f}x real USD; "
                  f"year-15 {unit}/share ${v15:.4g}; exit {c['exit_multiple']:g}x")  # fmt: skip
        status, _ = year10_gate(view, infl)
        meaning = {"pass": "pass", "fail": "fail (the reveal will reject a written pass)",
                   "near": "near: within 5% of the bar, your judgement (write pass or fail with the reason)"}  # fmt: skip
        print(f"    Year-10 gate (base >= about {YEAR10_BASE:g}x, bear >= about {YEAR10_BEAR:g}x): {meaning[status]}"
              + ("" if lname in governing(app) else " (this lens does not govern)"))  # fmt: skip
        if any(view["cases"][k].get("buyback") for k in CASES):
            print(
                "    Buybacks: the Year-10 figures above leave them out (blind); the reveal retires shares at the price"
            )
        if lname == "earnings":
            record = _record(app)
            for w in funding_warnings(view, record):
                print(f"    Funding: {w}")
            roic = faded_roic(record)
            if not math.isnan(roic):
                fair = {k: implied_exit(view["cases"][k], roic, app["fx_drift_pct"]) for k in CASES}
                shown = ", ".join(f"{k} {_fmt_x(v)}" for k, v in fair.items())
                print(f"    Exit: years 11-15 justify {shown} at {EXIT_RATE:g}% on a faded ROIC of {roic:.0f}%")
            for w in exit_warnings(view, record):
                print(f"    Exit: {w}")
            if record:
                need = required_roiic(view["cases"]["base"])
                shown = ", ".join(f"{k} {v:.0f}%" for k, v in record.items() if _is_num(v))
                print(f"    Funding: base needs {need:.0f}% on new capital; record: {shown or 'n/a'}")
    for line in anonymous_drift(app):
        print(f"  {line}")
    cycle = app.get("cycle")
    if isinstance(cycle, dict) and lens(app, "earnings") is not None:
        print(f"  Cycle mix at capacity x{cycle['capacity_factor']:g}: base ${cycle_level(cycle):.4g}, "
              f"bear ${cycle_level(cycle, 'bear_years_in_15'):.4g} (start ${app['oe_ps0_usd']:.4g})")
        for w in cycle_warnings(app):
            print(f"    Cycle: {w}")
    p_ruin, rec = ruin(app)
    rps = app.get("ruin_recovery_ps_usd")
    rec_s = f"${rps:.4g}/share (capped at the price)" if _is_num(rps) else f"{rec:.0%} of the price"
    print(
        f"  Ruin over 15 years: {p_ruin:.0%}, recovery {rec_s}"
        + ("" if "p_ruin_15y" in app else " (not given: write `p_ruin_15y` with a reason, SKILL.md step 4)")
    )


def _fmt_x(v: float) -> str:
    return "n/a" if math.isnan(v) else f"{v:.1f}x"


def anonymous_drift(app: dict) -> list[str]:
    """How far the named appraisal moved from the anonymous numbers (`anonymous_numbers`, written by an appraiser who
    did not know the company): the start as an index on the record's normal level, the average growth and the exit,
    per case. Each move needs a reason in `lens_notes`; together they are where the name, and with it any memory of
    the price, entered."""
    anon = app.get("anonymous_numbers")
    if not isinstance(anon, dict) or not isinstance(anon.get("cases"), dict) or not isinstance(app.get("cases"), dict):
        return []
    out = ["Anonymous numbers against this appraisal (state each move's reason in `lens_notes`):"]
    rec = anon.get("oe_ps0_usd_record")
    if _is_num(rec) and rec > 0 and _is_num(anon.get("start_index")):
        out.append(f"  start index {anon['start_index']:g} -> {app['oe_ps0_usd'] / rec * 100:.0f}")
    for k in CASES:
        a, c = anon["cases"].get(k) or {}, app["cases"][k]
        try:
            ga, gc = (sum(x[g] for g in ("g1_5", "g6_10", "g11_15")) / 3 for x in (a, c))
            out.append(f"  {k}: growth {ga:.1f} -> {gc:.1f}%/yr; exit {a['exit_multiple']:g} -> {c['exit_multiple']:g}x; "
                       f"payout {a.get('payout', 0):g} -> {c['payout']:g}; buyback {a.get('buyback', 0):g} -> "
                       f"{c.get('buyback', 0):g}")  # fmt: skip
        except (KeyError, TypeError):
            out.append(f"  {k}: anonymous case incomplete")
    return out


def _record(app: dict) -> dict[str, float]:
    """The record's return on new and on tangible capital, %, from the ranked set (price-free columns); empty when the
    set or the ticker is not on disk."""
    path = Path(__file__).resolve().parents[4] / "data" / f"ranked_{app.get('set') or 'benchmark'}.parquet"
    try:
        import pandas as pd

        row = pd.read_parquet(path, columns=["Ticker", "Incremental_ROIC", "ROIC_Ex_Goodwill"],
                              filters=[("Ticker", "==", app["ticker"])])  # fmt: skip
    except Exception:
        return {}
    if row.empty:
        return {}
    vals = {k: float(pd.to_numeric(row.iloc[0][k], errors="coerce")) for k in ("Incremental_ROIC", "ROIC_Ex_Goodwill")}
    return {k: v for k, v in vals.items() if _is_num(v)}


def _sp(path: str) -> None:
    sp = json.loads(Path(path).read_text(encoding="utf-8"))
    for name in CASES:
        c, _ = sp500_case(sp, name)
        print(f"  S&P 500 {name:4}: {sp500_irr(sp, name):.2f}% a year (withholding {sp.get('wht_pct', 0):g}%); "
              f"EPS growth {c['g1_5']:g} / {c['g6_10']:g} / {c['g11_15']:g}%, exit P/E {c['exit_multiple']:.1f}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    if len(sys.argv) >= 3 and sys.argv[1] == "check":
        _check(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "sp500":
        _sp(sys.argv[2] if len(sys.argv) > 2 else str(here / "sp500.json"))
    else:
        print(__doc__)
