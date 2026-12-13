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
- The portfolio is simulated as a whole (Dec 13, 2026): every name is drawn on shared factors (`Shocks`), so the
  portfolio's own P10 gives credit for spreading the money, and only as much as the names are not alike. Each name's
  own distribution is the same as in the 15-year engine; only how names move together is added: the business on the
  world, its sector and its country (`WORLD_RHO`, `SECTOR_RHO`, `COUNTRY_RHO`), the exit multiples on the engine's
  market factor (`EXIT_RHO`), the FX drift on its currency and the dollar (`USD_RHO`), ruin on the world
  (`RUIN_RHO`, a Gaussian copula: each name's chance of ruin unchanged, ruins bunched in bad draws).
- Two approximations, both small at P10: a name's IRR becomes wealth as (1 + IRR)^6, as if its dividends were
  reinvested at its own return; and a loss is credited at the tax rate in every draw, even where the whole portfolio
  loses (German losses carry forward: the credit comes, but later).

The two rates are the investor's own and private: they are read from `settings.local.json` in the skill's folder
(gitignored; `{"tax_pct": ..., "wht_credit_max": ...}`). Without it the placeholders below apply, and `advise.py`
refuses to run.
"""

from __future__ import annotations

import functools
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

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
# How the businesses move together (user, Dec 13, 2026; a judgement, one yardstick for every name, never fitted to
# returns): each name's business draw is 0.4 x the world + 0.4 x its sector + 0.4 x its country + the rest its own
# (a loading not known goes to its own part). Two names then correlate 0.16 sharing nothing, 0.32 sharing a sector or
# a country, 0.48 sharing both: a recession reaches every business, a sector's cycle and a country's economy, policy
# and politics their own names harder. The 6-year IRRs come out less correlated than the draws (each name's own
# spread of outcomes, ruin and FX add to it).
WORLD_RHO = 0.4
SECTOR_RHO = 0.4
COUNTRY_RHO = 0.4
# A currency's 6-year drift against the dollar: half the dollar's own cycle, which moves every currency, half its own.
USD_RHO = 0.5
PEGS = {"DKK": "EUR", "HKD": "USD"}  # pegged currencies draw their anchor's FX
# Ruin is drawn on a Gaussian copula with the world factor: defaults bunch in bad economies. Each name's chance of
# ruin stays the appraisal's; only which draws it falls in changes.
RUIN_RHO = 0.5
CASH_RATE_PCT = 2.0  # what idle cash earns before tax


def _phi(z: float) -> float:
    """The standard normal distribution function."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


class Shocks:
    """`n` draws of the factors names share, made once per run: the market factor of the exit multiples, the world,
    the dollar, and (made when first asked for) one per sector, country and currency. A name's own draws come from a
    generator seeded by its key, so they do not depend on which other names are in the run, and a name's hold and
    new-money figures rest on the same draws."""

    def __init__(self, n: int = SIM_N, seed: int = 0) -> None:
        self.n, self.seed = n, seed
        self.mkt = self._normals("market")
        self.world = self._normals("world")
        self.usd = self._normals("usd")
        self._made: dict[str, list[float]] = {}

    def _normals(self, tag: str) -> list[float]:
        rng = random.Random(f"{self.seed}|{tag}")
        return [rng.gauss(0, 1) for _ in range(self.n)]

    def _get(self, tag: str) -> list[float]:
        if tag not in self._made:
            self._made[tag] = self._normals(tag)
        return self._made[tag]

    def sector(self, s: str) -> list[float]:
        return self._get(f"sector|{s}")

    def country(self, c: str) -> list[float]:
        return self._get(f"country|{c}")

    def fx(self, currency: str) -> list[float]:
        """The FX z of `currency` against the dollar: the dollar's cycle and the currency's own, standard normal."""
        ccy = PEGS.get(currency, currency)
        tag = f"fx|{ccy}"
        if tag not in self._made:
            own, w = self._normals(tag), math.sqrt(1 - USD_RHO**2)
            self._made[tag] = [USD_RHO * u + w * o for u, o in zip(self.usd, own, strict=True)]
        return self._made[tag]

    def own(self, key: str) -> random.Random:
        return random.Random(f"{self.seed}|name|{key}")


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


def irr_draws(view: dict, price: float, gain_pct: float = 0.0, shocks: Shocks | None = None, key: str = "",
              sector: str | None = None, country: str | None = None, currency: str | None = None,
              years: int = YEARS, min_exit: float = 1.0) -> np.ndarray:  # fmt: skip
    """The after-tax IRRs, %, over `years`, one per draw of `shocks`, drawn as `returns.simulate` draws the stock: one
    z for all of a case's assumptions, the exit on the market factor too, the FX drift on its own z, ruin at a uniform
    year. Here the business z is built on the shared factors (world; `sector`, `country` when known), the FX z is
    `currency`'s, and ruin falls where a copula on the world factor puts it: each still standard normal (ruin still at
    the appraisal's odds), so the name's own figures move only as far as ruin now falls in its worse draws. The
    recovery in a ruin is the engine's `returns.ruin_cash`. `key` names the name's own draws (its ticker)."""
    shocks = shocks or Shocks()
    c = view["cases"]
    cases = returns.CASES
    oe0s = [c[k].get("oe_ps0_usd", view["oe_ps0_usd"]) for k in cases]
    paid, surplus = _view_price(view, price)
    basis = price / (1 + gain_pct / 100)
    kept = dividend_kept(view.get("wht_pct", 0.0))
    drift, drift_sd = view.get("fx_drift_pct", 0.0), returns._fx_sd(view)
    p_ruin = ruin_h(returns.ruin(view)[0], years)
    left = returns.ruin_cash(view, paid)
    keys = returns.CASE_KEYS + (("buyback",) if any(c[k].get("buyback") for k in cases) else ())
    w = math.sqrt(1 - returns.EXIT_RHO**2)
    zs = shocks.sector(sector) if sector else None
    zc = shocks.country(country) if country else None
    b, d = (SECTOR_RHO if zs else 0.0), (COUNTRY_RHO if zc else 0.0)
    e_w = math.sqrt(max(1 - WORLD_RHO**2 - b**2 - d**2, 0.0))
    zf = shocks.fx(currency) if currency else None
    r_w = math.sqrt(1 - RUIN_RHO**2)
    rng = shocks.own(key)
    out = np.empty(shocks.n)
    for i in range(shocks.n):
        # the name's own draws, all taken every time so the stream never depends on a branch
        e, f, zr, uy = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1), rng.random()
        z1 = WORLD_RHO * shocks.world[i] + (b * zs[i] if zs else 0.0) + (d * zc[i] if zc else 0.0) + e_w * e
        s = {k: returns._draw(*(c[x].get(k, 0.0) for x in cases), z1) for k in keys}
        s["exit_multiple"] = max(returns._draw(*(c[x]["exit_multiple"] for x in cases),
                                               returns.EXIT_RHO * shocks.mkt[i] + w * z1), min_exit)  # fmt: skip
        s["payout"] = min(max(s["payout"], 0.0), 1.0)
        if "buyback" in s:
            s["buyback"] = min(max(s["buyback"], 0.0), 1.0 - s["payout"])
        oe0 = max(returns._draw(*oe0s, z1), 1e-9)
        fx = drift + drift_sd * (zf[i] if zf else f) if drift_sd > 0 else drift
        divs, sale = flows_h(s, oe0, fx, paid, years)
        if p_ruin > 0 and _phi(RUIN_RHO * shocks.world[i] + r_w * zr) < p_ruin:
            # ruin in a uniform year: dividends until then, the recovery (a taxed loss) that year, nothing after
            year = min(int(uy * years), years - 1)
            cash = [d * kept for d in divs[:year]] + [left - TAX_PCT / 100 * (left + surplus - basis)]
            out[i] = returns.irr(paid, cash + [0.0] * (years - len(cash)))
            continue
        out[i] = after_tax_irr(paid, divs, sale, kept, basis, surplus)
    return out


def quantiles(draws) -> dict:
    """P10 / P50 / P90 of a set of draws (the order statistics the 15-year skill reads)."""
    s = sorted(draws)
    n = len(s)
    return {"p10": float(s[n // 10]), "p50": float(s[n // 2]), "p90": float(s[9 * n // 10])}


def simulate_h(view: dict, price: float, gain_pct: float = 0.0, years: int = YEARS, n: int = SIM_N, seed: int = 0,
               min_exit: float = 1.0) -> dict:  # fmt: skip
    """P10 / P50 / P90 of the after-tax IRR over `years` for one name on its own (`irr_draws`)."""
    return quantiles(irr_draws(view, price, gain_pct, Shocks(n, seed), years=years, min_exit=min_exit))


def portfolio_q(parts: list[tuple[float, np.ndarray]], cash: float = 0.0, base: float = 100.0, years: int = YEARS,
                cash_rate_pct: float = CASH_RATE_PCT) -> dict | None:  # fmt: skip
    """The portfolio's own P10 / P50 / P90 after-tax IRR over `years`, %: in each draw the wealth of every part
    (weight, its IRR draws) is summed, as `_wealth_rate` sums the medians, plus cash at its after-tax rate, on today's
    value `base`. None when a part has no finite draws to sum (the caller falls back to the weighted figures)."""
    parts = [(wt, d) for wt, d in parts if wt > 0]
    if not parts:
        return None
    n = len(parts[0][1])
    m = np.full(n, cash * (1 + cash_rate_pct * (1 - TAX_PCT / 100) / 100) ** years)
    for wt, d in parts:
        if len(d) != n or np.isnan(d).any():
            return None
        m += wt * (1 + np.minimum(d, 1e6) / 100) ** years
    r = (np.maximum(m / base, 0.0) ** (1 / years) - 1) * 100
    return quantiles(r)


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


def assess(app: dict, price: float, gain_pct: float = 0.0, years: int = YEARS, seed: int = 0,
           shocks: Shocks | None = None, key: str = "", sector: str | None = None,
           country: str | None = None, currency: str | None = None) -> dict:  # fmt: skip
    """The holding's 6-year after-tax figures on each governing lens, and which lens governs (the lower P50, as the
    15-year skill takes the lower result). Each lens: case IRRs for the holder (`hold`, at `gain_pct`) and for new
    money (`new`), the simulated P10/P50/P90 of both, and the base case's rerating bounds. The governing lens's IRR
    draws come back as `draws_hold` and `draws_new`, on `shocks` (the run's shared factors; independent ones from
    `seed` when not given) so that `portfolio_q` can sum them with the other names'."""
    shocks = shocks or Shocks(SIM_N, seed)
    lenses, draws = {}, {}
    for name in returns.governing(app):
        view = returns.lens(app, name)
        if view is None or not view.get("oe_ps0_usd"):
            continue
        min_exit = 0.2 if name == "nav" else 1.0
        sim = functools.partial(irr_draws, view, price, shocks=shocks, key=key, sector=sector, country=country, currency=currency,
                                years=years, min_exit=min_exit)  # fmt: skip
        draws[name] = {"hold": sim(gain_pct), "new": sim(0.0)}
        lenses[name] = {
            "hold_cases": {k: case_irr_h(view, k, price, gain_pct, years) for k in returns.CASES},
            "new_cases": {k: case_irr_h(view, k, price, 0.0, years) for k in returns.CASES},
            "hold": quantiles(draws[name]["hold"]),
            "new": quantiles(draws[name]["new"]),
            "base_rerating": {m: case_irr_h(view, "base", price, gain_pct, years, m) for m in MODES},
            "new_rerating": {m: case_irr_h(view, "base", price, 0.0, years, m) for m in MODES},
            "entry_multiple": round(returns.effective_price(view, price) / view["cases"]["base"].get(
                "oe_ps0_usd", view["oe_ps0_usd"]), 2),
        }  # fmt: skip
    if not lenses:
        return {"governing": None, "lenses": {}}
    gov = min(lenses, key=lambda k: lenses[k]["hold"]["p50"])
    return {"governing": gov, "lenses": lenses, **{k: lenses[gov][k] for k in ("hold", "new")},
            "draws_hold": draws[gov]["hold"], "draws_new": draws[gov]["new"]}  # fmt: skip
