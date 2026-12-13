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
