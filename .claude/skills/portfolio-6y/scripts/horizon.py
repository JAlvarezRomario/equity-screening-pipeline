"""6-year after-tax arithmetic for the portfolio-6y skill, on the locked outperform-15y appraisals.

Pure functions (no files, no network). The engine is `outperform-15y/scripts/returns.py`, read and never edited (the
locked reveals must stay reproducible); this module only cuts its stream at year 6 and adds the investor's tax:

- Owner earnings (or NAV) per share grow by the case's rates, translated at `fx_drift_pct`, exactly as in
  `returns.flows`; buybacks retire shares at each year's multiple.
- The holder sells at year 6. The multiple then is the 15-year engine's own path: today's multiple (price / owner
  earnings) drifting geometrically to the appraiser's exit multiple over 15 years, read at year 6 (`mode="drift"`).
  `mode="entry"` (no rerating) and `mode="exit"` (full rerating by year 6) bound it.
- Dividends: the statutory withholding at source (the appraisal's `wht_pct`, no reclaim), plus the home tax of
  `TAX_PCT` less the creditable part of the withholding (at most `WHT_CREDIT_MAX`).
- The gain is taxed at `TAX_PCT` when the shares are sold (today for a switch, year 6 for a hold). A loss is a credit
  at the same rate: realised stock losses offset the portfolio's stock gains. Any yearly allowance is ignored.
- Returns are in USD, as in the 15-year engine. The investor's currency path moves every name alike and does not
  reorder them.

The two rates are the investor's own and private: they are read from `settings.local.json` in the skill's folder
(gitignored; `{"tax_pct": ..., "wht_credit_max": ...}`). Without it the placeholders below apply, and `advise.py`
refuses to run.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "outperform-15y" / "scripts"
sys.path.insert(0, str(ENGINE))
import returns  # noqa: E402

LOCAL_SETTINGS = Path(__file__).resolve().parents[1] / "settings.local.json"  # private, gitignored


def _local() -> dict:
    try:
        return json.loads(LOCAL_SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


TAX_PCT = float(_local().get("tax_pct", 25.0))  # % on dividends and realised gains (placeholder without the file)
WHT_CREDIT_MAX = float(_local().get("wht_credit_max", 15.0))  # % of foreign withholding credited; the excess is lost
YEARS = 6
MODES = ("drift", "entry", "exit")
SIM_N = 3000


def dividend_kept(wht_pct: float, tax_pct: float = TAX_PCT, credit_max: float = WHT_CREDIT_MAX) -> float:
    """The share of a gross dividend kept after withholding at source and the home tax (the credit capped)."""
    wht = min(max(float(wht_pct or 0.0), 0.0), 100.0)
    return 1.0 - wht / 100 - max(0.0, tax_pct - min(wht, credit_max)) / 100


def ruin_h(p_ruin_15y: float, years: int = YEARS) -> float:
    """The chance of ruin within `years`, from the appraisal's 15-year figure at a constant yearly hazard."""
    p = min(max(p_ruin_15y, 0.0), 0.999)
    return 1.0 - (1.0 - p) ** (years / returns.YEARS)


def year_multiple(entry: float, exit_multiple: float, years: int = YEARS, mode: str = "drift") -> float:
    """The multiple the shares sell at in year `years`."""
    if mode == "entry" and entry > 0:
        return entry
    if mode == "exit":
        return exit_multiple
    return returns.multiple_path(entry, exit_multiple)[years - 1]


def flows_h(
    case: dict, oe0: float, fx_drift_pct: float, paid: float, years: int = YEARS, mode: str = "drift"
) -> tuple[list[float], float]:
    """(gross dividends per share in years 1..`years`, the sale value per share in year `years`), USD."""
    oe, shares, divs = oe0, 1.0, []
    b = case.get("buyback") or 0.0
    entry = paid / oe0 if paid and oe0 > 0 else 0.0
    path = returns.multiple_path(entry, case["exit_multiple"])
    for t, g in enumerate(returns.growth_path(case)[:years]):
        oe *= (1 + g / 100) * (1 + fx_drift_pct / 100)
        divs.append(case["payout"] * oe / shares)
        if b > 0 and entry > 0:
            shares *= 1 - min(b / path[t], returns.MAX_RETIRE)
    return divs, year_multiple(entry, case["exit_multiple"], years, mode) * oe / shares


def after_tax_irr(
    paid: float,
    divs: list[float],
    sale: float,
    kept: float,
    basis: float,
    surplus: float = 0.0,
    tax_pct: float = TAX_PCT,
) -> float:
    """IRR, %, on `paid` of the dividends after tax and the sale less tax on the gain over `basis`. The surplus cash
    (taken off the price paid by the engine) is still in the share price at the sale, so it counts in the gain."""
    cash = [d * kept for d in divs]
    cash[-1] += sale - tax_pct / 100 * (sale + surplus - basis)
    return returns.irr(paid, cash)


def _view_price(view: dict, price: float) -> tuple[float, float]:
    """(price paid net of surplus cash, the surplus) for a lens view."""
    paid = returns.effective_price(view, price)
    return paid, price - paid


def case_irr_h(view: dict, name: str, price: float, gain_pct: float = 0.0, years: int = YEARS,
               mode: str = "drift") -> float:  # fmt: skip
    """After-tax IRR, %, of holding the case for `years` from today's `price`; `gain_pct` is the unrealised gain
    already on the shares (0 for new money)."""
    case = view["cases"][name]
    oe0 = case.get("oe_ps0_usd", view["oe_ps0_usd"])
    paid, surplus = _view_price(view, price)
    divs, sale = flows_h(case, oe0, view.get("fx_drift_pct", 0.0), paid, years, mode)
    basis = price / (1 + gain_pct / 100)
    return after_tax_irr(paid, divs, sale, dividend_kept(view.get("wht_pct", 0.0)), basis, surplus)


def simulate_h(view: dict, price: float, gain_pct: float = 0.0, years: int = YEARS, n: int = SIM_N, seed: int = 0,
               min_exit: float = 1.0) -> dict:  # fmt: skip
    """P10 / P50 / P90 of the after-tax IRR over `years`, drawn as `returns.simulate` draws the stock (one z for all
    of a case's assumptions, the exit on a market factor too, the FX drift on its own z, ruin at a uniform year)."""
    rng = random.Random(seed)
    c = view["cases"]
    cases = returns.CASES
    oe0s = [c[k].get("oe_ps0_usd", view["oe_ps0_usd"]) for k in cases]
    paid, surplus = _view_price(view, price)
    basis = price / (1 + gain_pct / 100)
    kept = dividend_kept(view.get("wht_pct", 0.0))
    drift, drift_sd = view.get("fx_drift_pct", 0.0), returns._fx_sd(view)
    p15, recovery = returns.ruin(view)
    p_ruin = ruin_h(p15, years)
    keys = returns.CASE_KEYS + (("buyback",) if any(c[k].get("buyback") for k in cases) else ())
    w = math.sqrt(1 - returns.EXIT_RHO**2)
    out = []
    for _ in range(n):
        z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
        s = {k: returns._draw(*(c[x].get(k, 0.0) for x in cases), z1) for k in keys}
        s["exit_multiple"] = max(returns._draw(*(c[x]["exit_multiple"] for x in cases), returns.EXIT_RHO * z2 + w * z1),
                                 min_exit)  # fmt: skip
        s["payout"] = min(max(s["payout"], 0.0), 1.0)
        if "buyback" in s:
            s["buyback"] = min(max(s["buyback"], 0.0), 1.0 - s["payout"])
        oe0 = max(returns._draw(*oe0s, z1), 1e-9)
        fx = drift + drift_sd * rng.gauss(0, 1) if drift_sd > 0 else drift
        divs, sale = flows_h(s, oe0, fx, paid, years)
        if p_ruin > 0 and rng.random() < p_ruin:
            # ruin in a uniform year: dividends until then, the recovery (a taxed loss) that year, nothing after
            year = rng.randrange(years)
            left = recovery * paid
            cash = [d * kept for d in divs[:year]] + [left - TAX_PCT / 100 * (left + surplus - basis)]
            out.append(returns.irr(paid, cash + [0.0] * (years - len(cash))))
            continue
        out.append(after_tax_irr(paid, divs, sale, kept, basis, surplus))
    out.sort()
    return {"p10": out[n // 10], "p50": out[n // 2], "p90": out[9 * n // 10]}


def switch_irr(
    new_money_irr: float, gain_old_pct: float, years: int = YEARS, tax_pct: float = TAX_PCT, cost_pct: float = 0.0
) -> float:
    """The after-tax IRR, %, over `years` on today's value of a holding with `gain_old_pct` unrealised, when it is
    sold today (the gain taxed now, a loss credited) and the rest bought into a name returning `new_money_irr`.
    `cost_pct` is the trading cost of one side (commission, spread, FX), paid on the sale and again on the buy."""
    if not math.isfinite(new_money_irr):
        return new_money_irr
    g = gain_old_pct / 100
    investable = (1.0 - tax_pct / 100 * g / (1 + g) - cost_pct / 100) * (1 - cost_pct / 100)
    wealth = investable * (1 + new_money_irr / 100) ** years
    return (wealth ** (1 / years) - 1) * 100 if wealth > 0 else -100.0


def tax_on_sale(weight_pct: float, gain_pct: float, tax_pct: float = TAX_PCT) -> float:
    """Tax (portfolio %, negative = a credit) from selling `weight_pct` of the portfolio carrying `gain_pct`."""
    g = gain_pct / 100
    return weight_pct * tax_pct / 100 * g / (1 + g)


def assess(app: dict, price: float, gain_pct: float = 0.0, years: int = YEARS, seed: int = 0) -> dict:
    """The holding's 6-year after-tax figures on each governing lens, and which lens governs (the lower P50, as the
    15-year skill takes the lower result). Each lens: case IRRs for the holder (`hold`, at `gain_pct`) and for new
    money (`new`), the simulated P10/P50/P90 of both, and the base case's rerating bounds."""
    lenses = {}
    for name in returns.governing(app):
        view = returns.lens(app, name)
        if view is None or not view.get("oe_ps0_usd"):
            continue
        min_exit = 0.2 if name == "nav" else 1.0
        lenses[name] = {
            "hold_cases": {k: case_irr_h(view, k, price, gain_pct, years) for k in returns.CASES},
            "new_cases": {k: case_irr_h(view, k, price, 0.0, years) for k in returns.CASES},
            "hold": simulate_h(view, price, gain_pct, years, seed=seed, min_exit=min_exit),
            "new": simulate_h(view, price, 0.0, years, seed=seed, min_exit=min_exit),
            "base_rerating": {m: case_irr_h(view, "base", price, gain_pct, years, m) for m in MODES},
            "new_rerating": {m: case_irr_h(view, "base", price, 0.0, years, m) for m in MODES},
            "entry_multiple": round(returns.effective_price(view, price) / view["cases"]["base"].get(
                "oe_ps0_usd", view["oe_ps0_usd"]), 2),
        }  # fmt: skip
    if not lenses:
        return {"governing": None, "lenses": {}}
    gov = min(lenses, key=lambda k: lenses[k]["hold"]["p50"])
    return {"governing": gov, "lenses": lenses, **{k: lenses[gov][k] for k in ("hold", "new")}}
