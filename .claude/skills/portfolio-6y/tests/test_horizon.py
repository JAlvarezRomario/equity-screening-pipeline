"""The 6-year after-tax arithmetic: `uv run pytest .claude/skills/portfolio-6y/tests -q`."""

import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import horizon  # noqa: E402
import returns  # noqa: E402  (outperform-15y's engine, put on the path by horizon)


def _app(**over):
    case = {"g1_5": 5.0, "g6_10": 5.0, "g11_15": 5.0, "payout": 0.5, "exit_multiple": 15.0}
    app = {"ticker": "X", "written_at": "2026-12-10", "oe_ps0_usd": 1.0, "fx_drift_pct": 0.0, "wht_pct": 0.0,
           "us_inflation_pct": 2.5, "cases": {k: dict(case) for k in returns.CASES},
           "gates": {"forensic": "pass", "business": "pass", "year10": "pass"}}  # fmt: skip
    app.update(over)
    return app


@pytest.mark.parametrize(
    "wht, kept",
    [(0, 0.75), (15, 0.75), (25, 0.65), (27, 0.63), (35, 0.55)],
)
def test_dividend_kept_credits_at_most_15(wht, kept):
    # a 25% home tax; withholding up to 15% is credited, the excess is lost (statutory, no reclaim)
    assert horizon.dividend_kept(wht, tax_pct=25.0, credit_max=15.0) == pytest.approx(kept)


def test_15_years_untaxed_reproduces_the_engine():
    case = {"g1_5": 6.0, "g6_10": 4.0, "g11_15": 3.0, "payout": 0.4, "buyback": 0.2, "exit_multiple": 12.0}
    price = 18.0
    divs, sale = horizon.flows_h(case, 1.0, 1.0, price, years=15)
    engine = returns.flows(case, 1.0, 1.0, 0.0, price)
    assert divs[:-1] == pytest.approx(engine[:-1])
    assert divs[-1] + sale == pytest.approx(engine[-1])


def test_retained_cash_as_the_engine_and_in_the_year6_sale():
    case = {"g1_5": 2.0, "g6_10": 2.0, "g11_15": 2.0, "payout": 0.3, "buyback": 0.1, "exit_multiple": 11.0}
    kept = {"roic_pct": 20.0, "keep": 0.5}
    divs, sale = horizon.flows_h(case, 1.0, 0.5, 9.0, years=15, retained=kept)
    engine = returns.flows(case, 1.0, 0.5, 0.0, 9.0, kept)
    assert divs[-1] + sale == pytest.approx(engine[-1])
    _, bare = horizon.flows_h(case, 1.0, 0.5, 9.0)
    _, with_cash = horizon.flows_h(case, 1.0, 0.5, 9.0, retained=kept)
    assert with_cash > bare


def test_year6_multiple_on_the_engines_path():
    entry, exit_ = 20.0, 12.0
    assert horizon.year_multiple(entry, exit_) == pytest.approx(entry * (exit_ / entry) ** (6 / 15))
    assert horizon.year_multiple(entry, exit_, mode="entry") == entry
    assert horizon.year_multiple(entry, exit_, mode="exit") == exit_


def test_untaxed_flat_business_at_its_multiple_returns_its_yield():
    # price 10, earnings 1 flat, all paid out, multiple stays at 10: 10% a year before tax
    case = {"g1_5": 0.0, "g6_10": 0.0, "g11_15": 0.0, "payout": 1.0, "exit_multiple": 10.0}
    divs, sale = horizon.flows_h(case, 1.0, 0.0, 10.0)
    assert horizon.after_tax_irr(10.0, divs, sale, kept=1.0, basis=10.0, tax_pct=0.0) == pytest.approx(10.0, abs=1e-6)
    # taxed: dividends keep 75%, no gain on the sale: 7.5%
    assert horizon.after_tax_irr(10.0, divs, sale, kept=0.75, basis=10.0, tax_pct=25.0) == pytest.approx(7.5, abs=1e-6)


def test_an_old_gain_lowers_the_hold_return():
    app = _app()
    fresh = horizon.case_irr_h(app, "base", 15.0, gain_pct=0.0)
    old = horizon.case_irr_h(app, "base", 15.0, gain_pct=200.0)
    assert old < fresh


def test_switch_into_the_same_return_with_no_gain_changes_nothing():
    assert horizon.switch_irr(8.0, 0.0) == pytest.approx(8.0)


def test_switch_pays_todays_tax():
    # gain 100% at a 25% tax: half the value is gain, 12.5% of the value goes in tax today
    got = horizon.switch_irr(10.0, 100.0, tax_pct=25.0)
    assert got == pytest.approx(((1 - 0.125) * 1.1**6) ** (1 / 6) * 100 - 100)
    assert horizon.tax_on_sale(10.0, 100.0, tax_pct=25.0) == pytest.approx(1.25)
    assert horizon.tax_on_sale(10.0, -20.0) < 0  # a loss is a credit


def test_ruin_scaled_to_six_years():
    assert horizon.ruin_h(0.0) == 0.0
    assert horizon.ruin_h(0.2) == pytest.approx(1 - 0.8**0.4)


def test_simulation_brackets_the_base_case():
    app = _app()
    app["cases"]["bear"].update(g1_5=0.0, g6_10=0.0, exit_multiple=10.0)
    app["cases"]["bull"].update(g1_5=10.0, g6_10=8.0, exit_multiple=18.0)
    q = horizon.simulate_h(app, 15.0, n=2000)
    base = horizon.case_irr_h(app, "base", 15.0)
    assert q["p10"] < base < q["p90"]
    assert q["p10"] < q["p50"] < q["p90"]


def test_assess_takes_the_lower_lens():
    app = _app(primary_lens="both")
    nav_case = {"g1_5": 2.0, "g6_10": 2.0, "g11_15": 2.0, "payout": 0.02, "exit_multiple": 0.8}
    app["nav"] = {"nav_ps0_usd": 10.0, "cases": {k: dict(nav_case) for k in returns.CASES}}
    x = horizon.assess(app, 15.0)
    assert set(x["lenses"]) == {"earnings", "nav"}
    assert x["governing"] == min(x["lenses"], key=lambda k: x["lenses"][k]["hold"]["p50"])


def test_trading_cost_lowers_the_switch():
    assert horizon.switch_irr(8.0, 0.0, cost_pct=0.0) == pytest.approx(8.0)
    assert horizon.switch_irr(8.0, 0.0, cost_pct=0.3) < 8.0


def _spread_app(**over):
    app = _app(**over)
    app["cases"]["bear"].update(g1_5=-2.0, g6_10=0.0, exit_multiple=9.0)
    app["cases"]["bull"].update(g1_5=10.0, g6_10=8.0, exit_multiple=18.0)
    return app


def test_shared_factors_leave_each_name_unchanged():
    # the business z is still a standard normal: a name's own percentiles move only by simulation noise
    app = _spread_app()
    alone = horizon.simulate_h(app, 15.0, n=2000)
    shared = horizon.quantiles(horizon.irr_draws(app, 15.0, shocks=horizon.Shocks(2000, seed=7), key="X",
                                                 sector="Industrials", country="Japan", currency="JPY"))  # fmt: skip
    for k in ("p10", "p50", "p90"):
        assert shared[k] == pytest.approx(alone[k], abs=0.6)


def test_a_names_draws_do_not_depend_on_the_others():
    app = _spread_app()
    s1 = horizon.Shocks(300)
    d1 = horizon.irr_draws(app, 15.0, shocks=s1, key="X", sector="A")
    s2 = horizon.Shocks(300)
    horizon.irr_draws(app, 15.0, shocks=s2, key="Y", sector="B", country="Spain")
    assert (horizon.irr_draws(app, 15.0, shocks=s2, key="X", sector="A") == d1).all()


def test_spreading_the_money_lifts_the_portfolio_p10():
    app, sh = _spread_app(), horizon.Shocks(2000)
    one = horizon.irr_draws(app, 15.0, shocks=sh, key="X", sector="A")
    apart = horizon.irr_draws(app, 15.0, shocks=sh, key="Y", sector="B")
    together = horizon.irr_draws(app, 15.0, shocks=sh, key="Z", sector="A")
    weighted = horizon.portfolio_q([(100.0, one)])["p10"]  # two identical names: the weighted P10 is one name's
    p_apart = horizon.portfolio_q([(50.0, one), (50.0, apart)])["p10"]
    p_together = horizon.portfolio_q([(50.0, one), (50.0, together)])["p10"]
    assert weighted < p_together < p_apart  # some credit within a sector, more across sectors


def test_portfolio_of_one_name_is_that_name():
    app, sh = _spread_app(), horizon.Shocks(1000)
    d = horizon.irr_draws(app, 15.0, shocks=sh, key="X")
    q = horizon.portfolio_q([(100.0, d)])
    assert q == pytest.approx(horizon.quantiles(d), abs=1e-6)
    assert horizon.portfolio_q([(50.0, d), (50.0, d * float("nan"))]) is None  # no figures: the caller falls back


def test_one_country_gets_less_credit_than_two():
    app, sh = _spread_app(), horizon.Shocks(2000)
    one = horizon.irr_draws(app, 15.0, shocks=sh, key="X", sector="A", country="Japan")
    home = horizon.irr_draws(app, 15.0, shocks=sh, key="Y", sector="B", country="Japan")
    away = horizon.irr_draws(app, 15.0, shocks=sh, key="Z", sector="B", country="Canada")
    p_home = horizon.portfolio_q([(50.0, one), (50.0, home)])["p10"]
    p_away = horizon.portfolio_q([(50.0, one), (50.0, away)])["p10"]
    assert p_home < p_away


def test_fx_follows_the_currency_and_the_dollar():
    import numpy as np

    sh = horizon.Shocks(5000)
    assert sh.fx("DKK") is sh.fx("EUR")  # a peg draws its anchor
    rho = np.corrcoef(sh.fx("EUR"), sh.fx("JPY"))[0, 1]
    assert rho == pytest.approx(horizon.USD_RHO**2, abs=0.05)  # two currencies share only the dollar's cycle
    app = _spread_app(fx_drift_sd_pct=3.0)
    fr = horizon.irr_draws(app, 15.0, shocks=sh, key="X", country="France", currency="EUR")
    de = horizon.irr_draws(app, 15.0, shocks=sh, key="Y", country="Germany", currency="EUR")
    se = horizon.irr_draws(app, 15.0, shocks=sh, key="Y", country="Germany", currency="SEK")
    assert np.corrcoef(fr, de)[0, 1] > np.corrcoef(fr, se)[0, 1]  # the euro is one draw, whatever the country


def test_ruin_keeps_its_odds_and_bunches():
    import numpy as np

    app, sh = _spread_app(p_ruin_15y=0.3, ruin_recovery=0.0), horizon.Shocks(10000)
    safe = _spread_app()
    hit = {}
    for k in ("X", "Y"):
        hit[k] = horizon.irr_draws(app, 15.0, shocks=sh, key=k) != horizon.irr_draws(safe, 15.0, shocks=sh, key=k)
    p = horizon.ruin_h(0.3)
    assert hit["X"].mean() == pytest.approx(p, abs=0.015)  # each name's chance of ruin is the appraisal's
    assert (hit["X"] & hit["Y"]).mean() > 1.3 * p * p  # ruins come together in bad draws
    assert np.isfinite(horizon.irr_draws(app, 15.0, shocks=sh, key="X")).all()


def test_ruin_recovers_the_engines_cash():
    sh = horizon.Shocks(2000)
    bare = horizon.irr_draws(_spread_app(p_ruin_15y=0.5, ruin_recovery=0.0), 15.0, shocks=sh, key="X")
    assets = horizon.irr_draws(_spread_app(p_ruin_15y=0.5, ruin_recovery=0.0, ruin_recovery_ps_usd=12.0), 15.0,
                               shocks=sh, key="X")  # fmt: skip
    assert assets.mean() > bare.mean()  # the liquidation value per share is recovered (returns.ruin_cash)


def test_wealth_draws_match_portfolio_q():
    import numpy as np

    rng = np.random.default_rng(3)
    parts = [(30.0, 8 + 10 * rng.standard_normal(3000)), (60.0, 5 + 4 * rng.standard_normal(3000))]
    m = horizon.wealth_draws(parts, cash=10.0)
    assert horizon.wealth_q(m, 100.0) == pytest.approx(horizon.portfolio_q(parts, cash=10.0))
    # one part added by a vector add equals summing it with the rest
    extra = 4 + 3 * rng.standard_normal(3000)
    added = horizon.wealth_q(m + 5.0 * (horizon.growth(extra) - horizon.cash_growth()), 100.0)
    assert added == pytest.approx(horizon.portfolio_q(parts + [(5.0, extra)], cash=5.0))
    assert horizon.wealth_draws([], cash=10.0) is None
    assert horizon.wealth_draws([], cash=10.0, n=5) == pytest.approx(np.full(5, 10.0 * horizon.cash_growth()))


def test_surplus_cash_carries_at_cash_yield_not_operating_irr():
    # Price 10, surplus cash 5 (so operating paid = 5, OE = 0.5 -> 10x), business doubles in 6y (g = 12.246%, payout 0,
    # exit 10x -> operating sale = 10). Surplus cash compounds at 2.25%/yr to ~5.71, so total sale ~15.71 on 10 paid
    # (~7.8%/yr before tax, ~6.2%/yr after 26% tax) — NOT the ~10-12%/yr that deducting surplus from `paid` gave.
    case = {"g1_5": 12.2462, "g6_10": 12.2462, "g11_15": 12.2462, "payout": 0.0, "exit_multiple": 10.0}
    app = _app(oe_ps0_usd=0.5, surplus_cash_ps_usd=5.0, cases={k: dict(case) for k in returns.CASES})
    irr = horizon.case_irr_h(app, "base", 10.0)
    assert 5.5 < irr < 7.0
    # Ruin with 0 recovery on a cash-rich company must still produce a deep loss, not preserve surplus cash
    ruin_app = _app(oe_ps0_usd=0.5, surplus_cash_ps_usd=5.0, p_ruin_15y=0.99, ruin_recovery_ps_usd=0.0,
                    cases={k: dict(case) for k in returns.CASES})  # fmt: skip
    draws = horizon.irr_draws(ruin_app, 10.0, shocks=horizon.Shocks(200, seed=0), key="R")
    assert draws.mean() < 0.0


def test_gain_tax_of_distinguishes_fund_and_stock(monkeypatch):
    monkeypatch.setattr(horizon, "TAX_PCT", 26.0)
    monkeypatch.setattr(horizon, "FUND_TAX_PCT", 18.5)
    assert horizon.gain_tax_of("INDEX") == 18.5
    assert horizon.gain_tax_of({"fund": True}) == 18.5
    assert horizon.gain_tax_of("ACME") == 26.0
    assert horizon.gain_tax_of({"ticker": "ACME"}) == 26.0
