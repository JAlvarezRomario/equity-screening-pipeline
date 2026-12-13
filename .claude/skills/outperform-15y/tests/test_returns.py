"""The skill's arithmetic: `uv run pytest .claude/skills/outperform-15y/tests -q`."""

import json
import math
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


def test_surplus_cash_is_deducted_from_the_price():
    base, with_cash = _app(), _app(surplus_cash_ps_usd=5.0)
    # buying at 20 with 5 of surplus cash is buying the operations for 15
    assert returns.case_irr(with_cash, "base", 20.0) == pytest.approx(returns.case_irr(base, "base", 15.0))
    assert returns.max_price(with_cash, 9.0) == pytest.approx(returns.max_price(base, 9.0) + 5.0)
    assert returns.case_irr(with_cash, "base", 3.0) > 100  # cash above the price: a near-free business, no crash
    assert returns.effective_price(with_cash, float("nan")) != returns.effective_price(with_cash, float("nan"))


def test_validate_catches_unit_slips():
    def bad(**over):
        app = _app()
        for k, v in over.items():
            app["cases"]["base"][k] = v
        return returns.validate(app)

    assert any("payout" in b for b in bad(payout=60))
    assert any("exit_multiple" in b for b in bad(exit_multiple=0))
    assert any("payout" in b for b in bad(payout=True))
    assert any("g1_5" in b for b in bad(g1_5=float("nan")))
    assert any("g6_10" in b for b in bad(g6_10=-100))
    assert any("wht_pct" in b for b in returns.validate(_app(wht_pct=75)))
    assert any("fx_drift_pct" in b for b in returns.validate(_app(fx_drift_pct=25)))
    assert any("fx_drift_sd_pct" in b for b in returns.validate(_app(fx_drift_sd_pct=-1)))
    nav = _nav_app()
    nav["nav"]["cases"]["base"]["payout"] = 0.5  # half of NAV a year as dividends: a slip
    assert any("nav base: payout" in b for b in returns.validate(nav))


def test_year10_gate_pass_near_fail():
    app = _app()  # 5% a year nominal, 2.5% inflation: 1.27x real
    status, m = returns.year10_gate(app, 2.5)
    assert status == "pass" and m["base"] == pytest.approx((1.05 / 1.025) ** 10)
    for k in returns.CASES:
        app["cases"][k].update(g1_5=2.0, g6_10=2.0)  # flat after inflation, about: 0.95x real
    assert returns.year10_gate(app, 2.5)[0] == "near"
    for k in returns.CASES:
        app["cases"][k].update(g1_5=0.0, g6_10=0.0)  # flat in dollars: 0.78x real, shrinking after inflation
    assert returns.year10_gate(app, 2.5)[0] == "fail"


def test_high_yield_flat_real_business_clears_the_bar_and_the_gate():
    # 12% owner yield, earnings flat after inflation: the durability gate passes it and it returns about 15%
    flat = {"g1_5": 3.6, "g6_10": 3.6, "g11_15": 3.6, "payout": 0.9, "exit_multiple": 100 / 12}
    app = _app(oe_ps0_usd=12.0, us_inflation_pct=3.6, cases={k: dict(flat) for k in returns.CASES})
    assert returns.year10_gate(app, 3.6)[0] == "pass"
    assert returns.case_irr(app, "base", 100.0) == pytest.approx(14.8, abs=0.2)


def test_fx_sd_widens_the_simulated_spread():
    sp = json.loads((SKILL / "sp500.json").read_text(encoding="utf-8"))
    fixed = returns.simulate(_app(), sp, 15.0, 4.0, n=2000)
    assert returns.simulate(_app(fx_drift_sd_pct=0.0), sp, 15.0, 4.0, n=2000) == fixed
    wide = returns.simulate(_app(fx_drift_sd_pct=3.0), sp, 15.0, 4.0, n=2000)
    assert wide["diff_p90"] - wide["diff_p10"] > fixed["diff_p90"] - fixed["diff_p10"]


def test_surplus_ignored_on_nav():
    with_cash = _app(surplus_cash_ps_usd=5.0)
    nav_with_cash = _nav_app("nav")
    nav_with_cash["surplus_cash_ps_usd"] = 5.0
    assert returns.lens(nav_with_cash, "nav")["surplus_cash_ps_usd"] == 0.0
    assert returns.validate(with_cash) == []
    assert any("surplus_cash_ps_usd" in b for b in returns.validate(_app(surplus_cash_ps_usd=-1.0)))


def test_buyback_zero_changes_nothing_and_cheaper_retires_more():
    app = _app()
    with_zero = _app()
    for k in returns.CASES:
        with_zero["cases"][k]["buyback"] = 0.0
    assert returns.case_irr(with_zero, "base", 15.0) == returns.case_irr(app, "base", 15.0)
    bb = _app()
    for k in returns.CASES:
        bb["cases"][k].update(payout=0.2, buyback=0.3)
    # cheap, the same cash retires more shares: owner earnings per share grow faster
    cheap = returns.flows({**bb["cases"]["base"], "payout": 1.0}, 1.0, price0=8.0)
    dear = returns.flows({**bb["cases"]["base"], "payout": 1.0}, 1.0, price0=40.0)
    assert cheap[4] > dear[4] > 1.05**5
    # without taxes a buyback is a dividend reinvested in the stock (about the same IRR); withholding favours it
    assert returns.case_irr(bb, "base", 15.0) == pytest.approx(returns.case_irr(app, "base", 15.0), abs=0.2)
    taxed = {**bb, "wht_pct": 30.0}
    assert returns.case_irr(taxed, "base", 15.0) > returns.case_irr({**app, "wht_pct": 30.0}, "base", 15.0)
    assert returns.validate(bb) == []
    bb["cases"]["base"].update(payout=0.5, buyback=0.8)  # 1.3 of owner earnings handed out: a slip
    assert any("payout + buyback" in b for b in returns.validate(bb))


def test_funding_warning():
    app = _app()  # 5% growth, half retained: needs 10% on new capital
    assert returns.required_roiic(app["cases"]["base"]) == pytest.approx(10.0)
    assert returns.funding_warnings(app, {"Incremental_ROIC": 20.0}) == []
    assert len(returns.funding_warnings(app, {"Incremental_ROIC": 5.0})) == 3
    assert returns.funding_warnings(app, {}) == []


def test_implied_growth_round_trip():
    app = _app()
    g = returns.implied_growth(app, 15.0, 9.0)
    c = {**app["cases"]["base"], "g1_5": g, "g6_10": g, "g11_15": g}
    assert returns.case_irr({**app, "cases": {**app["cases"], "base": c}}, "base", 15.0) == pytest.approx(9.0, abs=1e-3)


def test_ruin_lowers_p_beat():
    sp = json.loads((SKILL / "sp500.json").read_text(encoding="utf-8"))
    safe = returns.simulate(_app(), sp, 8.0, 4.0, n=3000)
    risky = returns.simulate(_app(p_ruin_15y=0.2), sp, 8.0, 4.0, n=3000)
    assert safe["p_edge"] - risky["p_edge"] == pytest.approx(0.2 * safe["p_edge"], abs=0.05)
    assert any("p_ruin_15y" in b for b in returns.validate(_app(p_ruin_15y=0.9)))


def test_implied_exit_known_values():
    case = lambda g: {"g11_15": g}  # noqa: E731
    assert returns.implied_exit(case(0.0), 15.0) == pytest.approx(1 / 0.09)  # flat: nothing to reinvest
    assert returns.implied_exit(case(3.0), 15.0) == pytest.approx(0.8 * 1.03 / 0.06)
    assert returns.implied_exit(case(1.0), 10.0, fx_drift_pct=1.0) == pytest.approx(0.8 * 1.02 / 0.07)  # USD terms
    assert returns.faded_roic({"Incremental_ROIC": 100.0, "ROIC_Ex_Goodwill": 30.0}) == pytest.approx(20.0)
    assert math.isnan(returns.implied_exit(case(9.5), 20.0))  # g >= r: no finite multiple
    assert math.isnan(returns.implied_exit(case(5.0), 4.0))  # growth eats all the cash
    assert math.isnan(returns.faded_roic({}))


def test_exit_warnings():
    app = _app()  # 5% late growth, exit 15x; a 30% record fades to 20%: (1 - .25) x 1.05 / .04 = 19.7x
    assert returns.exit_warnings(app, {"ROIC_Ex_Goodwill": 30.0}) == []
    assert len(returns.exit_warnings(app, {"ROIC_Ex_Goodwill": 7.0})) == 3  # fades to 8.5%: 10.8x, x 1.25 < 15
    hot = _app()
    hot["cases"]["bull"]["g11_15"] = 9.0
    assert any("Malone" in w for w in returns.exit_warnings(hot, {"ROIC_Ex_Goodwill": 30.0}))
    assert returns.exit_warnings(app, {}) == []


def test_ruin_recovery_per_share():
    assert returns.ruin_cash(_app(ruin_recovery=0.3), 10.0) == pytest.approx(3.0)  # the old fraction, unchanged
    assert returns.ruin_cash(_app(ruin_recovery_ps_usd=2.0), 10.0) == pytest.approx(2.0)
    assert returns.ruin_cash(_app(ruin_recovery_ps_usd=25.0), 10.0) == pytest.approx(10.0)  # capped at the price
    assert returns.ruin_cash(_app(ruin_recovery=0.3, ruin_recovery_ps_usd=1.0), 10.0) == pytest.approx(1.0)
    assert any("ruin_recovery_ps_usd" in b for b in returns.validate(_app(ruin_recovery_ps_usd=-1.0)))
    sp = json.loads((SKILL / "sp500.json").read_text(encoding="utf-8"))
    bare = returns.simulate(_app(p_ruin_15y=0.3), sp, 8.0, 4.0, n=2000)
    backed = returns.simulate(_app(p_ruin_15y=0.3, ruin_recovery_ps_usd=8.0), sp, 8.0, 4.0, n=2000)
    assert backed["p_beat"] > bare["p_beat"]


def test_correlated_exits_narrow_the_difference(monkeypatch):
    sp = json.loads((SKILL / "sp500.json").read_text(encoding="utf-8"))
    app = _app()
    app["cases"]["bear"]["exit_multiple"], app["cases"]["bull"]["exit_multiple"] = 10.0, 20.0
    together = returns.simulate(app, sp, 15.0, 4.0, n=3000)
    monkeypatch.setattr(returns, "EXIT_RHO", 0.0)
    apart = returns.simulate(app, sp, 15.0, 4.0, n=3000)
    assert together["diff_p90"] - together["diff_p10"] < apart["diff_p90"] - apart["diff_p10"]


def test_anonymous_drift_lines():
    app = _app(anonymous_numbers={"start_index": 100, "oe_ps0_usd_record": 1.0,
                                  "cases": {k: {"g1_5": 4, "g6_10": 4, "g11_15": 4, "payout": 0.5, "exit_multiple": 10}
                                            for k in returns.CASES}})  # fmt: skip
    lines = returns.anonymous_drift(app)
    assert any("exit 10 -> 15x" in x for x in lines) and any("start index 100 -> 100" in x for x in lines)
    assert returns.anonymous_drift(_app()) == []
