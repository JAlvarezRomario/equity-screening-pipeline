"""The trading rules on synthetic figures: `uv run pytest .claude/skills/portfolio-6y/tests -q`."""

import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import advise  # noqa: E402


@pytest.fixture(autouse=True)
def _rules_only(monkeypatch):
    """The rules 1-6 tests run without rule 7 (forced sales); its own tests pass `force=True`."""
    monkeypatch.setattr(advise, "FORCE_SALES", False)


def _q(p50, spread=5.0):
    return {"p10": p50 - spread, "p50": p50, "p90": p50 + spread}


def _h(t, weight, p50, gain=0.0, impaired=(), stale=False, flat=None):
    flat = p50 if flat is None else flat
    return {"ticker": t, "symbol": t, "weight": weight, "gain": gain, "hold": _q(p50), "new": _q(p50),
            "rerating": {"drift": p50, "entry": flat, "exit": p50}, "new_rerating": {"drift": p50, "entry": flat,
            "exit": p50}, "impaired": list(impaired), "stale": stale}  # fmt: skip


def _u(t, p50, flat=None):
    flat = p50 if flat is None else flat
    return {"ticker": t, "name": t, "gain": 0.0, "new": _q(p50), "hold": _q(p50),
            "new_rerating": {"drift": p50, "entry": flat, "exit": p50}}  # fmt: skip


def _weights_after(res):
    tot = sum(res["weights_after"].values())
    return tot, res["weights_after"]


def test_fully_invested_after_tax():
    hs = [_h("A", 10, 6), _h("B", 10, 6, gain=100, impaired=["business"])] + [_h(f"H{i}", 10, 6) for i in range(7)]
    res = advise.decide(hs, 10.0, [_u("N1", 8), _u("N2", 7)])
    tot, _ = _weights_after(res)
    assert res["cash_left"] == pytest.approx(0.0, abs=1e-9)
    assert tot == pytest.approx(100 - res["tax"] - res["costs"])
    assert res["costs"] > 0
    assert res["tax"] == pytest.approx(10 * advise.horizon.TAX_PCT / 100 * 0.5)


def test_impairment_sells_whatever_the_tax():
    hs = [_h("A", 50, 9, gain=400, impaired=["forensic"]), _h("B", 50, 5)]
    res = advise.decide(hs, 0.0, [_u("N", 6)])
    assert res["actions"]["A"] == ("SELL", "1 impaired")
    assert "A" not in res["weights_after"]


def test_stale_is_frozen():
    hs = [_h("A", 10, 1, stale=True)] + [_h(f"H{i}", 10, 6) for i in range(9)]
    res = advise.decide(hs, 0.0, [_u("N", 20)])
    assert res["actions"]["A"][0] == "RE-APPRAISE"
    assert res["weights_after"]["A"] == 10


def test_trim_above_the_limit():
    hs = [_h("A", advise.MAX_WEIGHT + 8, 6)] + [_h(f"H{i}", 9, 6) for i in range(8)]
    res = advise.decide(hs, 0.0, [])
    assert res["actions"]["A"] == ("TRIM", "3 size limit")
    assert res["weights_after"]["A"] == pytest.approx(advise.MAX_WEIGHT)


def test_switch_needs_the_bar():
    base = [_h(f"H{i}", 10, 6) for i in range(9)]
    below = advise.decide([_h("A", 10, 6)] + base, 0.0, [_u("N", 6 + advise.SWITCH_BAR_PTS - 0.5)])
    assert below["actions"]["A"][0] == "HOLD"
    above = advise.decide([_h("A", 10, 6)] + base, 0.0, [_u("N", 6 + advise.SWITCH_BAR_PTS + 0.5)])
    assert above["actions"]["A"][0] == "SELL (switch)"


def test_a_large_gain_raises_the_bar():
    base = [_h(f"H{i}", 10, 6) for i in range(9)]
    res = advise.decide([_h("A", 10, 6, gain=300)] + base, 0.0, [_u("N", 6 + advise.SWITCH_BAR_PTS + 0.5)])
    assert res["actions"]["A"][0] == "HOLD"  # 19.5% of the value goes in tax today: the edge does not cover it


def test_switch_must_survive_no_rerating():
    base = [_h(f"H{i}", 10, 6) for i in range(9)]
    res = advise.decide([_h("A", 10, 6, flat=8)] + base, 0.0, [_u("N", 12, flat=5)])
    assert res["actions"]["A"][0] == "HOLD"


def test_small_position_topped_up_when_good():
    hs = [_h("S", 1, 9)] + [_h(f"H{i}", 11, 6) for i in range(9)]
    res = advise.decide(hs, 0.0 + (100 - 1 - 99), [])  # no cash: nothing to top up with
    assert res["actions"]["S"][0] == "HOLD (small)"
    hs = [_h("S", 1, 9)] + [_h(f"H{i}", 10, 6) for i in range(9)]
    res = advise.decide(hs, 9.0, [])
    assert res["actions"]["S"][0] == "ADD"  # the best place for the cash: rule 5 adds to it
    assert res["weights_after"]["S"] >= advise.MIN_WEIGHT


def test_new_name_at_least_the_minimum():
    hs = [_h(f"H{i}", 11, 6) for i in range(9)]
    res = advise.decide(hs, 1.0, [_u("N", 8)])  # 1% of cash cannot open a 2% position; no switch clears the bar
    assert "N" not in res["weights_after"]


def test_country_cap_on_buys(monkeypatch):
    monkeypatch.setattr(advise, "TRADE_COST_PCT", 0.0)
    meta = {f"H{i}": {"country": "Japan", "sector": f"S{i}"} for i in range(3)}
    meta |= {"N1": {"country": "Hong Kong", "sector": "X"}, "N2": {"country": "Spain", "sector": "Y"}}
    meta |= {f"G{i}": {"country": "France", "sector": f"T{i}"} for i in range(7)}
    hs = [_h(f"H{i}", 10, 6) for i in range(3)] + [_h(f"G{i}", 10, 6) for i in range(7)]
    hs[3]["weight"] = 0.0
    res = advise.decide(hs, 10.0, [_u("N1", 20), _u("N2", 10)], meta | {"H0": {"country": "China", "sector": "Z"}})
    # N1 (Hong Kong) and H0 (China) count as one country; neither alone is near the cap, so N1 gets the cash
    assert res["weights_after"].get("N1", 0) > 0
    meta["N1"]["country"] = "Japan"  # Japan at 30%: only 5 points of room under 35%
    res = advise.decide(hs, 10.0, [_u("N1", 20), _u("N2", 10)], meta)
    japan = sum(v for t, v in res["weights_after"].items() if meta[t]["country"] == "Japan")
    assert japan <= advise.COUNTRY_CAP * (100 - res["tax"]) / 100 + 1e-9
    assert res["trades"][0] == {**res["trades"][0], "ticker": "N1", "weight": pytest.approx(5.0)}  # the cash: 5 of room


def test_resolve_symbols():
    known = {"ACME": "Acme Payments Inc", "ACME.L": "ACME PRINT GROUP PLC", "ZED.TO": "Zed Corporation",
             "NORDX.OL": "NORDIX ASA", "5999.T": "NORTEX CORP"}  # fmt: skip
    assert advise.resolve("ACME", "Acme Print Group plc", known) == ["ACME.L"]  # the name picks the exchange
    assert advise.resolve("ZED", "Zed Corp", known) == ["ZED.TO"]
    assert advise.resolve("9XY", "Nordix ASA", known) == ["NORDX.OL"]  # a foreign symbol: the name alone


def test_no_holdings_in_tracked_files():
    """The run writes only under output/ (gitignored); nothing in the skill names a real holding's input."""
    root = SKILL.parents[2]
    assert advise.OUT.is_relative_to(root / "output")
    probe = "output/analyses/portfolio/x_input.csv"
    ignored = subprocess.run(["git", "check-ignore", "-q", probe], cwd=root, capture_output=True)
    assert ignored.returncode == 0
    tracked = subprocess.run(["git", "ls-files", "--", "output/analyses/portfolio"], cwd=root, capture_output=True,
                             text=True).stdout  # fmt: skip
    assert tracked.strip() == ""


def test_near_ties_share_the_money():
    hs = [_h(f"H{i}", 11, 6) for i in range(9)]  # 99% held, 1% cash; no switch clears the bar
    res = advise.decide(hs, 10.0, [_u("N1", 8.0), _u("N2", 7.7), _u("N3", 6.0)])  # cash rescaled below
    w = res["weights_after"]
    assert w.get("N1", 0) > 0 and w.get("N2", 0) > 0  # 0.3 pts apart: both get money
    assert "N3" not in w  # 2 pts behind while the leaders have room


def test_switch_needs_gain_with_no_rerating():
    base = [_h(f"H{i}", 10, 6) for i in range(9)]
    thin = advise.decide([_h("A", 10, 6, flat=6)] + base, 0.0, [_u("N", 10.5, flat=6.8)])
    assert thin["actions"]["A"][0] == "HOLD"  # +4.5 on the drift, under +1.5 with no rerating
    firm = advise.decide([_h("A", 10, 6, flat=6)] + base, 0.0, [_u("N", 10.5, flat=8.5)])
    assert firm["actions"]["A"][0] == "SELL (switch)"


def test_small_position_far_below_the_best_buy_is_not_topped_up():
    hs = [_h("S", 1, 7)] + [_h(f"H{i}", 10, 6) for i in range(9)]
    res = advise.decide(hs, 9.0, [_u("N", 10)])
    assert res["actions"]["S"][0] == "HOLD (small)"


def test_no_net_buy_below_the_minimum_order():
    hs = [_h("S", advise.MAX_WEIGHT - 0.2, 9.2)] + [_h(f"H{i}", 9, 6) for i in range(8)]
    res = advise.decide(hs, 8.2, [_u("N", 9.0)])  # S, the best, has room for only about 0.2
    assert all(v >= advise.MIN_TRADE_PCT - 1e-9 for v in res["net"].values() if v > 0)
    assert "S" not in res["net"] and res["net"]["N"] > 7


def test_robustness_marks_thin_sales():
    base = [_h(f"H{i}", 10, 30) for i in range(9)]  # never switched, and no place for new money: only A and N
    for h in base:
        h["new"] = _q(0.0)
    hs = [_h("A", 10, 6)] + base
    uni = [_u("N", 6 + advise.SWITCH_BAR_PTS + 10)]
    res = advise.decide(hs, 0.0, uni)
    rb = advise.robustness(hs, 0.0, uni, None, res, draws=40)
    assert rb["fires"]["A"] == 1.0 and rb["fragile"] == []
    # a sale just at the bar (after tax and fees) fires in about half the draws
    p = next(p / 10 for p in range(90, 160) if advise.decide(hs, 0.0, [_u("N", p / 10)])["actions"]["A"][0] != "HOLD")
    edge = advise.decide(hs, 0.0, [_u("N", p)])
    rb = advise.robustness(hs, 0.0, [_u("N", p)], None, edge, draws=40)
    assert "A" in rb["fragile"]


def test_live_price_reads_the_reveal(monkeypatch):
    import types

    seen = {}

    def fake(ticker, currency):
        seen["currency"] = currency
        return 42.0, None

    monkeypatch.setitem(sys.modules, "reveal", types.SimpleNamespace(live_price_usd=fake))
    p, src = advise.price_of("ACME", {"currency": "JPY", "price_usd": 1.0}, offline=False)
    assert (p, src, seen["currency"]) == (42.0, "live", "JPY")


def test_at_most_two_sells_and_two_buys():
    hs = [_h(f"A{i}", 10, 5) for i in range(5)] + [_h(f"H{i}", 10, 30) for i in range(5)]
    for h in hs[5:]:
        h["new"] = _q(0.0)  # good to keep, no place for new money
    uni = [_u(f"N{i}", 15 - i * 0.1) for i in range(6)]  # many near-tied, much better buys
    res = advise.decide(hs, 0.0, uni)
    sells = {t for t, v in res["net"].items() if v < 0}
    buys = {t for t, v in res["net"].items() if v > 0}
    assert len(sells) == advise.MAX_SELLS and len(buys) <= advise.MAX_BUYS
    waiting = {x["ticker"] for x in res["waiting"]}
    assert waiting and not waiting & sells  # the rest wait for the next review
    assert all(res["actions"][t][0] == "SWITCH next review" for t in waiting)


def test_impaired_beyond_the_limit_waits():
    hs = [_h(f"X{i}", 10, 3 + i, impaired=["business"]) for i in range(3)] + [_h(f"H{i}", 10, 6) for i in range(7)]
    res = advise.decide(hs, 0.0, [_u("N", 8)])
    assert [res["actions"][f"X{i}"][0] for i in range(3)] == ["SELL", "SELL", "SELL next review"]  # worst first


def test_near_ties_go_to_the_better_bear_case():
    hs = [_h(f"H{i}", 11, 6) for i in range(9)]
    for h in hs:
        h["new"] = _q(0.0)
    safe = {**_u("SAFE", 9.6), "new": {"p10": 6.0, "p50": 9.6, "p90": 12.0}}
    res = advise.decide(hs, 1.0 + 4.0, [_u("R1", 10.0), _u("R2", 9.9), safe], None)
    assert "SAFE" in res["net"]  # within the band, the best P10 first


def test_option_b_only_adds_to_holdings():
    hs = [_h("A", 10, 9)] + [_h(f"H{i}", 10, 6) for i in range(8)]
    res = advise.decide(hs, 10.0, [])
    assert set(res["net"]) <= {h["ticker"] for h in hs}


def _drawn(t, weight, draws, new=None):
    """A name with simulation draws: its figures are read from them."""
    new = draws if new is None else new
    q, qn = advise.horizon.quantiles(draws), advise.horizon.quantiles(new)
    return {"ticker": t, "symbol": t, "name": t, "weight": weight, "gain": 0.0, "hold": q, "new": qn,
            "rerating": {"drift": q["p50"], "entry": q["p50"], "exit": q["p50"]},
            "new_rerating": {"drift": qn["p50"], "entry": qn["p50"], "exit": qn["p50"]},
            "impaired": [], "stale": False, "draws_hold": draws, "draws_new": new}  # fmt: skip


def test_switch_must_not_lower_the_portfolio_p10():
    import numpy as np

    rng = np.random.default_rng(0)
    f = rng.standard_normal(3000)  # what the rest of the portfolio rides on
    base = [_drawn(f"H{i}", 10, 30 + 8 * f, new=0 * f) for i in range(9)]  # never sold, never bought
    a = _drawn("A", 10, 6 + 8 * rng.standard_normal(3000))  # falls on its own
    same = advise.decide([a] + base, 0.0, [_drawn("N", 0, 12 + 8 * f)])
    other = advise.decide([a] + base, 0.0, [_drawn("N", 0, 12 + 8 * rng.standard_normal(3000))])
    # both clear the bar, the name's P10 and the no-rerating test; only the one into the rest's risk is refused
    assert same["actions"]["A"][0] == "HOLD"
    assert other["actions"]["A"][0] == "SELL (switch)"
    assert other["after"]["method"] == "portfolio"
    assert other["after"]["p10"] >= other["before"]["p10"]
    assert other["after"]["p10"] > other["after"]["weighted_p10"]  # the credit for spreading the money


def test_portfolio_p10_tolerance(monkeypatch):
    import numpy as np

    rng = np.random.default_rng(0)
    f = rng.standard_normal(3000)
    base = [_drawn(f"H{i}", 10, 30 + 8 * f, new=0 * f) for i in range(9)]
    a = _drawn("A", 10, 6 + 8 * rng.standard_normal(3000))
    uni = [_drawn("N", 0, 12 + 8 * f)]
    assert advise.decide([a] + base, 0.0, uni)["actions"]["A"][0] == "HOLD"
    monkeypatch.setattr(advise, "PORT_P10_TOL", 5.0)  # a drop within the tolerance is noise, not a reason to hold
    assert advise.decide([a] + base, 0.0, uni)["actions"]["A"][0] == "SELL (switch)"


def _index(p50):
    return {**_u(advise.INDEX, p50), "name": "index fund"}


def test_watch_names_below_the_index_leave_the_money_to_it():
    hs = [_h(f"H{i}", 10, 4) for i in range(9)]
    res = advise.decide(hs, 10.0, [_u("W1", 6), _u("W2", 6 + advise.INDEX_MARGIN_PTS - 0.1), _index(6)])
    assert set(res["net"]) == {advise.INDEX}  # neither single name beats the fund by the margin
    assert res["cash_left"] == pytest.approx(0.0, abs=1e-9)


def test_a_name_that_beats_the_index_by_the_margin_takes_the_money():
    hs = [_h(f"H{i}", 10, 4) for i in range(9)]
    res = advise.decide(hs, 10.0, [_u("C", 6 + advise.INDEX_MARGIN_PTS + 0.5), _index(6)])
    assert "C" in res["net"] and advise.INDEX not in res["net"]


def test_the_index_has_no_size_limit_and_is_never_trimmed():
    hs = [_h(advise.INDEX, 40, 6)] + [_h(f"H{i}", 10, 6) for i in range(6)]
    res = advise.decide(hs, 0.0, [])
    assert res["actions"][advise.INDEX][0] == "HOLD"
    big = advise.decide([_h(f"H{i}", 10, 1) for i in range(5)], 50.0, [_index(6)])
    assert big["weights_after"][advise.INDEX] > advise.MAX_WEIGHT  # all the cash, above the single-name limit


def test_index_view_runs_the_15y_index_as_a_fund():
    view = advise.horizon.index_view()
    assert view["fund"] and view["ticker"] == "INDEX"
    sp = advise.horizon.returns
    base, _ = sp.sp500_case(advise.json.loads(advise.horizon.SP500.read_text(encoding="utf-8")), "base")
    assert view["cases"]["base"]["g1_5"] == pytest.approx(base["g1_5"] - advise.horizon.FUND_TER_PCT)
    kept, gain_tax = advise.horizon.taxes(view)
    assert gain_tax == advise.horizon.FUND_TAX_PCT
    assert kept == pytest.approx((1 - view["wht_pct"] / 100) * (1 - advise.horizon.FUND_TAX_PCT / 100))


def _alike():
    """Nine holdings riding on one factor, a candidate on the same factor (X, the better P50) and one apart (Y)."""
    import numpy as np

    rng = np.random.default_rng(0)
    f = rng.standard_normal(3000)
    hs = [_drawn(f"H{i}", 10, 8 + 10 * f) for i in range(9)]
    x = _drawn("X", 0, 14 + 16 * f)  # more return, and more of the same risk
    y = _drawn("Y", 0, 9 + 6 * rng.standard_normal(3000))
    idx = _drawn(advise.INDEX, 0, 9 + 2 * rng.standard_normal(3000))  # a steadier place still: never C's pick
    return hs, x, y, idx


def test_derisk_buys_what_falls_apart_from_the_rest():
    hs, x, y, idx = _alike()
    a = advise.decide(hs, 10.0, [x, y])
    c = advise.decide(hs, 10.0, [x, y, idx], objective="derisk")
    assert a["net"].get("X", 0) > 0 and "Y" not in a["net"]  # return first: the better P50
    assert c["net"].get("Y", 0) > c["net"].get("X", 0) and advise.INDEX not in c["net"]
    assert not c["derisk_fallback"] and c["objective"] == "derisk"
    assert c["after"]["p10"] > a["after"]["p10"]
    assert c["after"]["p50"] >= c["before"]["p50"]  # never below keep as is
    assert c["cash_left"] == pytest.approx(0.0, abs=1e-9)
    assert c["waiting"] == []


def test_derisk_keeps_the_p50_floor():
    import numpy as np

    rng = np.random.default_rng(1)
    f = rng.standard_normal(3000)
    h = advise.horizon
    m = 90 * h.growth(8 + 10 * f) + 10 * h.cash_growth()
    safe, risky = _drawn("SAFE", 0, 4 + 0.5 * rng.standard_normal(3000)), _drawn("RISKY", 0, 10 + 15 * f)
    room = {"SAFE": 12.0, "RISKY": 12.0}

    def plan(floor):
        p, left, _ = advise.allocate_derisk(
            10.0, [safe, risky], room, {"H": 90.0}, None, set(), 2, 0.0, m, 100.0, floor
        )
        assert left == pytest.approx(0.0, abs=1e-9)
        return dict(p)

    free = plan(-np.inf)
    assert free.get("SAFE", 0) > free.get("RISKY", 0)  # the bad case first
    bound = plan(np.inf)  # no round keeps the P50: the one that lowers it least
    assert bound.get("RISKY", 0) > bound.get("SAFE", 0)


def test_derisk_switch_needs_its_bar(monkeypatch):
    import numpy as np

    rng = np.random.default_rng(2)
    f = rng.standard_normal(3000)
    a = _drawn("A", 10, 6 + 10 * f)
    hs = [a] + [_drawn(f"H{i}", 10, 8 + 10 * f) for i in range(9)]
    y = _drawn("Y", 0, 10 + 6 * rng.standard_normal(3000))
    res = advise.decide(hs, 0.0, [y], objective="derisk")
    assert res["actions"]["A"][0] == "SELL (derisk)"  # the weakest of the alike, into the one apart
    assert sum(1 for t in res["trades"] if t["side"] == "sell") <= advise.MAX_SELLS
    assert res["after"]["p10"] >= res["before"]["p10"] + advise.DERISK_BAR_PTS - 0.05
    monkeypatch.setattr(advise, "DERISK_BAR_PTS", 50.0)
    assert advise.decide(hs, 0.0, [y], objective="derisk")["actions"]["A"][0] == "HOLD"


def test_derisk_falls_back_without_draws():
    hs = [_h(f"H{i}", 10, 6) for i in range(9)]
    res = advise.decide(hs, 10.0, [_u("N", 8)], objective="derisk")
    assert res["derisk_fallback"] and res["net"].get("N", 0) > 0


def test_derisk_table_ranks_the_name_apart_first():
    hs, x, y, idx = _alike()
    t = advise.derisk_table(hs, 10.0, [x, y, idx], None)
    order = [r["ticker"] for r in t["rows"]]
    assert order.index("Y") < order.index("X")
    assert [r["d_p10"] for r in t["rows"]] == sorted((r["d_p10"] for r in t["rows"]), reverse=True)
    assert {r["ticker"] for r in t["rows"]} >= {"X", "Y", advise.INDEX, "H0"}  # holdings too: a top-up is a choice


def test_a_fixed_position_counts_in_the_whole_portfolio():
    # 15% held fixed (a coin): the other weights are shares of the whole, so 19.8% is under the 20% limit, and a buy
    # is capped at 20% of the whole portfolio, not of the traded part
    hs = [_h("BIG", 19.8, 6), _h("BAD", 10, 1, impaired=["business"])] + [_h(f"H{i}", 6.9, 6) for i in range(8)]
    res = advise.decide(hs, 0.0, [_u("N", 12)], fixed=15.0)
    assert res["actions"]["BIG"][0] != "TRIM"
    tot = sum(res["weights_after"].values()) + res["fixed"]
    assert res["weights_after"]["N"] <= advise.MAX_WEIGHT * tot / 100 + 1e-6
    without = advise.decide(hs, 0.0, [_u("N", 12)])
    assert res["before"]["weighted_p50"] == pytest.approx(6 - 5 * 10 / 85, abs=0.5)  # the traded part's own return
    assert without["before"]["weighted_p50"] < res["before"]["weighted_p50"]  # without it, 15% counted as nothing


def test_glance_table_one_column_per_option():
    holdings = [{"ticker": "AAA", "name": "Aaa Corp", "weight": 60.0}, {"ticker": "BBB", "weight": 40.0}]
    universe = [{"ticker": "NEW", "name": "New Co", "verdict": "WATCH"}]
    res = {"net": {"BBB": -10.0, "AAA": 4.0, "NEW": 6.0}, "weights_after": {"AAA": 64.0, "BBB": 30.0, "NEW": 6.0},
           "tax": 0.5, "costs": 0.2, "before": {"p50": 4.7, "p10": 2.0}, "after": {"p50": 5.8, "p10": 2.9}}  # fmt: skip
    out = advise.glance_table({"full": res, "held": {**res, "net": {}}}, holdings, universe)
    assert out[0] == "| | A, full universe | B, add to existing |"
    row = {line.split(" | ")[0][2:]: line[:-2].split(" | ")[1:] for line in out[2:]}
    assert row["Sell"][0] == "BBB 10.0%"
    assert row["Buy"][0] == "New Co (NEW) 6.0% (new, WATCH), Aaa Corp (AAA) +4.0% (to 64.0%)"
    assert row["New names to research"][0] == "NEW"
    assert row["Buy"][1] == "nothing" and row["New names to research"][1] == "none"
    assert row["P10, bad case (1 in 10)"][0] == "2.0% -> **2.9%**"
    assert row["Largest after"][0].startswith("AAA 64.0%")


def test_switch_within_capped_country_frees_sold_weight(monkeypatch):
    monkeypatch.setattr(advise, "TRADE_COST_PCT", 0.0)
    meta = {f"J{i}": {"country": "Japan", "sector": f"S{i}"} for i in range(4)}
    meta |= {f"U{i}": {"country": "United States", "sector": f"T{i}"} for i in range(7)}
    meta["JNEW"] = {"country": "Japan", "sector": "SX"}
    # Japan at 35% (at cap): selling J0 (10%) brings Japan to 25%, freeing 10% room for JNEW
    hs = ([_h("J0", 10, 6), _h("J1", 10, 20), _h("J2", 10, 20), _h("J3", 5, 20)]
          + [_h(f"U{i}", 10, 20) for i in range(6)] + [_h("U6", 5, 20)])  # fmt: skip
    for h in hs[1:]:
        h["new"] = _q(0.0)
    res = advise.decide(hs, 0.0, [_u("JNEW", 15)], meta)
    assert res["actions"]["J0"][0] == "SELL (switch)"
    assert res["net"].get("JNEW", 0) == pytest.approx(10.0)


def test_selling_held_index_uses_fund_tax(monkeypatch):
    monkeypatch.setattr(advise.horizon, "TAX_PCT", 26.0)
    monkeypatch.setattr(advise.horizon, "FUND_TAX_PCT", 18.5)
    monkeypatch.setattr(advise, "TRADE_COST_PCT", 0.0)
    hs = [_h(advise.INDEX, 10, 5, gain=100)] + [_h(f"H{i}", 10, 20) for i in range(9)]
    for h in hs[1:]:
        h["new"] = _q(0.0)
    res = advise.decide(hs, 0.0, [_u("N", 15)])
    assert res["actions"][advise.INDEX][0] == "SELL (switch)"
    # 10% weight with 100% gain -> 5% gain, taxed at 18.5% (0.925%), not 26% (1.30%)
    assert res["tax"] == pytest.approx(10 * 0.185 * 0.5)


def test_country_spread_raises_index_hurdle_and_ranks_and_guards_switches(monkeypatch):
    monkeypatch.setattr(advise, "TRADE_COST_PCT", 0.0)
    hs = [_h(f"H{i}", 10, 4) for i in range(9)]
    # Index at 6%; EM stock at 10% with 3% spread -> adj 7% (< 6 + 1.5), so INDEX wins over it
    em = {**_u("EM", 10.0), "spread": 3.0}
    dm = {**_u("DM", 9.0), "spread": 0.0}  # adj 9% (>= 7.5), beats EM (adj 7%) despite lower raw P50
    res_em_only = advise.decide(hs, 10.0, [em, _index(6.0)])
    assert set(res_em_only["net"]) == {advise.INDEX}
    res_both = advise.decide(hs, 10.0, [em, dm, _index(6.0)])
    assert "DM" in res_both["net"] and "EM" not in res_both["net"]
    # Upward-risk switch from DM (0% spread, hold 6%) to EM (+3% spread, new 10.5% -> +4.5 raw, +1.5 adj < 3.0 bar) blocked
    hs2 = [{**_h("A", 10, 6.0), "spread": 0.0}] + [_h(f"H{i}", 10, 20.0) for i in range(9)]
    for h in hs2[1:]:
        h["new"] = _q(0.0)
    assert advise.decide(hs2, 0.0, [{**_u("EM2", 10.5), "spread": 3.0}])["actions"]["A"][0] == "HOLD"
    assert advise.decide(hs2, 0.0, [{**_u("EM3", 12.5), "spread": 3.0}])["actions"]["A"][0] == "SELL (switch)"


def test_derisk_still_derisks_after_mandatory_impaired_sell_with_tax_drag():
    import numpy as np

    rng = np.random.default_rng(5)
    f = rng.standard_normal(3000)
    # Impaired winner (+400% gain) triggers heavy tax drag so keep["p50"] is unreachable after Rule 1
    bad = {**_drawn("BAD", 10, 12 + 8 * f), "gain": 400.0, "impaired": ["forensic"]}
    hs = [bad] + [_drawn(f"H{i}", 10, 10 + 10 * f) for i in range(9)]
    same = _drawn("SAME", 0, 11 + 14 * f)  # higher P50, same factor
    apart = _drawn("APART", 0, 9.5 + 5 * rng.standard_normal(3000))  # slightly lower P50, diversifies
    res = advise.decide(hs, 0.0, [same, apart], objective="derisk")
    assert res["actions"]["BAD"] == ("SELL", "1 impaired")
    assert res["net"].get("APART", 0) > 0  # did not collapse into pure P50 maximization


def test_build_universe_keeps_all_outperform_candidates_and_skips_unverified(monkeypatch, tmp_path):
    from datetime import datetime

    app = {"ticker": "X", "written_at": "2026-12-10", "oe_ps0_usd": 1.0, "fx_drift_pct": 0.0, "wht_pct": 0.0,
           "us_inflation_pct": 2.7, "gates": {"forensic": "pass", "business": "pass", "year10": "pass"},
           "cases": {k: {"g1_5": 5.0, "g6_10": 5.0, "g11_15": 5.0, "payout": 0.5, "exit_multiple": 15.0}
                     for k in ("bear", "base", "bull")}}  # fmt: skip
    rev = {"price_usd": 10.0, "price_at": "2026-12-10", "currency": "USD", "sovereign_spread_pct": 0.0,
           "lenses": {"earnings": {"irr": {"base": 12.0}, "shrunk": {"base_irr": 11.0}}}}  # fmt: skip
    monkeypatch.setattr(advise, "load", lambda t: ({**app, "ticker": t}, rev))
    monkeypatch.setattr(advise, "sector_country", lambda: {})
    hist = {
        "OC1": {"verdict": "OUTPERFORM CANDIDATE", "name": "OC1"},
        "OC2": {"verdict": "OUTPERFORM CANDIDATE", "name": "OC2"},
        "OC3": {"verdict": "OUTPERFORM CANDIDATE", "name": "OC3"},
        "UNV": {"verdict": "OUTPERFORM CANDIDATE", "name": "UNV"},
        "DUE": {"verdict": "WATCH", "name": "DUE"},
        "W1": {"verdict": "WATCH", "name": "W1"},
    }
    uni = advise.build_universe(
        set(), hist, offline=True, today=datetime(2026, 12, 15), live_top=2,
        shocks=advise.horizon.Shocks(100, seed=0), due_map={"DUE": ["new-report"]}, unverified={"UNV"},
    )
    got = {u["ticker"] for u in uni}
    assert {"OC1", "OC2", "OC3"} <= got  # all 3 OCs kept even though live_top=2
    assert "UNV" not in got and "DUE" not in got and "W1" not in got


def test_fx_currency_prefers_reporting_currency_and_normalizes_minor_units(monkeypatch):
    monkeypatch.setattr(advise, "sector_country", lambda: {
        "0151.HK": {"sector": "Consumer", "country": "Hong Kong", "financialCurrency": "CNY"},
        "UK.L": {"sector": "Industrials", "country": "United Kingdom", "financialCurrency": None},
    })
    assert advise._factors("0151.HK", "HKD", "China")["currency"] == "CNY"
    assert advise._factors("UK.L", "GBp", "United Kingdom")["currency"] == "GBP"
    assert advise._factors("OTHER", "HKD", "China", financial_currency="CNY")["currency"] == "CNY"


def test_derisk_candidates_allows_close_justified_watch_only():
    uni = [
        {"ticker": advise.INDEX, "verdict": "INDEX", "new": {"p50": 6.0}, "spread": 0.0},
        {"ticker": "OC1", "verdict": "OUTPERFORM CANDIDATE", "price_to_max": 0.90, "new": {"p50": 10.0}, "spread": 0.0},
        {"ticker": "W_OK", "verdict": "WATCH", "price_to_max": 1.10, "new": {"p50": 9.0}, "spread": 0.0},
        {"ticker": "W_FAR", "verdict": "WATCH", "price_to_max": 1.30, "new": {"p50": 9.0}, "spread": 0.0},
        {"ticker": "W_WEAK", "verdict": "WATCH", "price_to_max": 1.05, "new": {"p50": 7.0}, "spread": 0.0},
        {"ticker": "W_SPREAD", "verdict": "WATCH", "price_to_max": 1.05, "new": {"p50": 8.5}, "spread": 2.0},
    ]
    got = [u["ticker"] for u in advise.derisk_candidates(uni, index_p50=6.0)]
    assert got == ["OC1", "W_OK"]


# ---------------------------------------------------------------- rule 7, forced sales (user, Dec 15, 2026)


def _sells(res):
    return [t for t in res["trades"] if t["side"] == "sell"]


def test_size_limit_is_20():
    assert advise.MAX_WEIGHT == 20.0
    hs = [_h("A", 19, 6), _h("B", 21, 6)] + [_h(f"H{i}", 10, 6) for i in range(6)]
    res = advise.decide(hs, 0.0, [])
    assert "A" not in {t["ticker"] for t in _sells(res)}
    assert res["actions"]["B"] == ("TRIM", "3 size limit")
    assert res["weights_after"]["B"] == pytest.approx(20.0)


def test_forced_sales_fill_the_limit_with_the_best_net_edge():
    # no switch clears the bar; the two weakest by net edge are sold whole, a large old gain keeps a name
    hs = [_h("W1", 10, 4), _h("W2", 10, 4.5), _h("G", 10, 4, gain=300)] + [_h(f"H{i}", 10, 6) for i in range(7)]
    res = advise.decide(hs, 0.0, [_u("N1", 6.5), _u("N2", 6.4)], force=True)
    sells = _sells(res)
    assert len(sells) == advise.MAX_SELLS
    assert {t["ticker"] for t in sells} == {"W1", "W2"}
    assert all(t["rule"] == "7 forced sale" and t["weight"] == pytest.approx(10) for t in sells)
    assert res["actions"]["W1"] == ("SELL (forced)", "7 forced sale")
    assert "below the bar" in sells[0]["why"]
    assert res["cash_left"] == pytest.approx(0.0, abs=1e-9)
    assert len({t["ticker"] for t in res["trades"] if t["side"] == "buy" and t["weight"] > 0}) <= advise.MAX_BUYS


def test_forced_sales_count_with_rule_sales_and_trims():
    hs = [_h("A", 26, 6), _h("W", 10, 4)] + [_h(f"H{i}", 8, 6) for i in range(8)]
    res = advise.decide(hs, 0.0, [_u("N", 6.5)], force=True)
    sells = _sells(res)
    assert len(sells) == advise.MAX_SELLS
    assert [t["rule"] for t in sells] == ["3 size limit", "7 forced sale"]
    assert sells[1]["ticker"] == "W"


def test_stale_and_index_are_never_forced():
    hs = [_h("S", 10, 1, stale=True), _h(advise.INDEX, 10, 3), _h("W", 10, 4)] + [_h(f"H{i}", 10, 6) for i in range(7)]
    res = advise.decide(hs, 0.0, [_u("N", 6.5)], force=True)
    sold = {t["ticker"] for t in _sells(res)}
    assert "S" not in sold and advise.INDEX not in sold
    assert len(sold) == advise.MAX_SELLS


def test_robustness_ignores_forced_sales():
    hs = [_h("W1", 10, 4), _h("W2", 10, 4.5)] + [_h(f"H{i}", 10, 6) for i in range(8)]
    uni = [_u("N1", 6.5)]
    res = advise.decide(hs, 0.0, uni, force=True)
    rb = advise.robustness(hs, 0.0, uni, None, res, draws=10)
    assert rb["fires"] == {} and rb["fragile"] == []


def test_derisk_fills_the_limit_by_the_portfolio_p10():
    hs, x, y, idx = _alike()
    c = advise.decide(hs, 10.0, [x, y, idx], objective="derisk", force=True)
    sells = _sells(c)
    assert len(sells) == advise.MAX_SELLS
    assert {t["rule"] for t in sells} <= {"6 derisk", "7 forced sale"}
    assert advise.INDEX not in c["net"]
