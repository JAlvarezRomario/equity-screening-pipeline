"""The skill's arithmetic: `uv run pytest .claude/skills/outperform-15y/tests -q`."""

import json
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import returns  # noqa: E402


def _app(**over):
    case = {"g1_5": 5.0, "g6_10": 5.0, "g11_15": 5.0, "payout": 0.5, "exit_multiple": 15.0}
    app = {"ticker": "X", "written_at": "2026-12-10", "oe_ps0_usd": 1.0, "fx_drift_pct": 0.0, "wht_pct": 0.0,
           "us_inflation_pct": 2.5, "cases": {k: dict(case) for k in returns.CASES},
           "gates": {"forensic": "pass", "business": "pass", "year10": "pass"}}  # fmt: skip
    app.update(over)
    return app


def test_irr_known_bond():
    # 100 today, 10 a year for 14 years, 110 in year 15: exactly 10%
    assert returns.irr(100, [10.0] * 14 + [110.0]) == pytest.approx(10.0, abs=1e-6)


def test_sp500_matches_reference_document():
    sp = json.loads((SKILL / "sp500.json").read_text(encoding="utf-8"))
    sp["wht_pct"] = 0
    got = [returns.sp500_irr(sp, k) for k in returns.CASES]
    assert got == pytest.approx([4.36, 7.21, 9.10], abs=0.05)


def test_fx_drift_and_withholding_signs():
    base = returns.case_irr(_app(), "base", 15.0)
    assert returns.case_irr(_app(fx_drift_pct=1.0), "base", 15.0) > base
    assert returns.case_irr(_app(fx_drift_pct=-1.0), "base", 15.0) < base
    assert returns.case_irr(_app(wht_pct=30.0), "base", 15.0) < base


def test_steady_state_irr_is_yield_plus_growth():
    # bought and sold at the same multiple: IRR = growth + payout / multiple, roughly
    r = returns.case_irr(_app(), "base", 15.0)
    assert r == pytest.approx(5.0 + 0.5 / 15 * 100 * 1.05, abs=0.3)


def test_max_price_hits_target():
    app = _app()
    p = returns.max_price(app, 9.0)
    assert returns.case_irr(app, "base", p) == pytest.approx(9.0, abs=1e-4)


def test_year10_multiple_real():
    app = _app()
    assert returns.year10_multiple(app, "base", 0.0) == pytest.approx(1.05**10)
    assert returns.year10_multiple(app, "base", 2.5) == pytest.approx((1.05 / 1.025) ** 10)


def test_simulation_bounds_and_monotone():
    sp = json.loads((SKILL / "sp500.json").read_text(encoding="utf-8"))
    cheap = returns.simulate(_app(), sp, 8.0, 4.0, n=500)
    dear = returns.simulate(_app(), sp, 30.0, 4.0, n=500)
    assert 0 <= dear["p_edge"] <= cheap["p_edge"] <= 1
    assert cheap["p_beat"] >= cheap["p_edge"]


def test_validate_catches_gaps():
    app = _app()
    del app["cases"]["bear"]["exit_multiple"]
    app["gates"]["year10"] = "maybe"
    bad = returns.validate(app)
    assert any("bear: missing exit_multiple" in b for b in bad)
    assert any("year10" in b for b in bad)
    assert returns.validate(_app()) == []


def _nav_app(primary="nav"):
    nav_case = {"g1_5": 8.0, "g6_10": 8.0, "g11_15": 8.0, "payout": 0.02, "exit_multiple": 1.0}
    app = _app(primary_lens=primary)
    app["nav"] = {"nav_ps0_usd": 20.0, "cases": {k: dict(nav_case) for k in returns.CASES}}
    app["nav"]["cases"]["bear"]["nav_ps0_usd"] = 15.0
    return app


def test_nav_lens_shape_and_steady_state():
    app = _nav_app()
    view = returns.lens(app, "nav")
    assert view["oe_ps0_usd"] == 20.0 and view["cases"]["bear"]["oe_ps0_usd"] == 15.0
    # bought at NAV, sold at NAV: IRR = NAV growth + dividend yield on NAV, roughly
    assert returns.case_irr(view, "base", 20.0) == pytest.approx(8.0 + 2.0 * 1.08, abs=0.4)
    assert returns.validate(app) == []


def test_governing_lenses():
    assert returns.governing(_nav_app("nav")) == ["nav"]
    assert returns.governing(_nav_app("both")) == ["earnings", "nav"]
    assert returns.governing(_app()) == ["earnings"]
    pure = _nav_app("nav")
    del pure["cases"]
    assert returns.validate(pure) == []
    missing = _app(primary_lens="nav")
    assert any("nav lens missing" in b for b in returns.validate(missing))


def test_exit_sensitivity_monotone():
    s = returns.exit_sensitivity(_app(), 15.0)
    assert s[0.75] < returns.case_irr(_app(), "base", 15.0) < s[1.5] < s[2.0]


def test_nav_simulation_respects_sub_one_exit_floor():
    sp = json.loads((SKILL / "sp500.json").read_text(encoding="utf-8"))
    app = _nav_app("nav")
    app["nav"]["cases"]["bear"]["exit_multiple"] = 0.6
    app["nav"]["cases"]["base"]["exit_multiple"] = 0.9
    app["nav"]["cases"]["bull"]["exit_multiple"] = 1.1
    view = returns.lens(app, "nav")
    clamped = returns.simulate(view, sp, 20.0, 4.0, n=1000, min_exit=1.0)
    unclamped = returns.simulate(view, sp, 20.0, 4.0, n=1000, min_exit=0.2)
    assert unclamped["diff_p10"] < clamped["diff_p10"]
    assert unclamped["p_beat"] <= clamped["p_beat"]


def test_surplus_cash_lifts_earnings_irr_and_ignored_on_nav():
    base = _app()
    with_cash = _app(surplus_cash_ps_usd=5.0)
    assert returns.case_irr(with_cash, "base", 15.0) > returns.case_irr(base, "base", 15.0)
    assert returns.max_price(with_cash, 9.0) > returns.max_price(base, 9.0)
    nav_with_cash = _nav_app("nav")
    nav_with_cash["surplus_cash_ps_usd"] = 5.0
    assert returns.lens(nav_with_cash, "nav")["surplus_cash_ps_usd"] == 0.0
    assert returns.validate(with_cash) == []
    assert any("surplus_cash_ps_usd" in b for b in returns.validate(_app(surplus_cash_ps_usd=-1.0)))
