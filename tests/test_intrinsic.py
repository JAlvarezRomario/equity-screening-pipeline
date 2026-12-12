"""Intrinsic value: the arithmetic, the price-blind prompt, the budget and the Margin of safety list (no network)."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import make_raw
from fq import forward, grading, intrinsic, pipeline
from fq.metrics import calculate_metrics
from fq.report import value_line

FLAT = {"owner_earnings": 100.0, "growth_1_5": 0.0, "growth_6_10": 0.0, "growth_terminal": 0.0, "roic_1_5": 10.0,
        "roic_6_10": 10.0, "surplus_net": 0.0}  # fmt: skip
MARKS = dict.fromkeys(intrinsic.MARKS, 1)


def _data(**base):
    case = FLAT | base
    return {"marks": MARKS, "cases": {"low": case, "base": case, "high": case}, "case_for": "It earns.",
            "breaks": ["One", "Two"], "reasons": {}, "confidence": "low", "trap": "none", "trap_reason": "Looked", "trap_topics": dict.fromkeys(intrinsic.TRAP_TOPICS, "none")}  # fmt: skip


def _answer(data=None, prose="Prose."):
    return f"{prose}\n\n```json\n{json.dumps(data or _data())}\n```"


def test_the_rate_is_always_between_six_and_ten():
    assert intrinsic.discount_rate(dict.fromkeys(intrinsic.MARKS, 0)) == 6.0
    assert intrinsic.discount_rate(dict.fromkeys(intrinsic.MARKS, 2)) == 10.0
    assert intrinsic.discount_rate(dict.fromkeys(intrinsic.MARKS, 99)) == 10.0
    assert intrinsic.discount_rate(MARKS) == 8.0
    with pytest.raises(ValueError):
        intrinsic.discount_rate({})


def test_the_rate_starts_from_the_one_hurdle():
    # Dec 4, 2026: the Treasury, at least 6%, plus the country's sovereign spread, then up to 4 points of risk marks.
    assert intrinsic.hurdle(4.86, 0.0) == 6.0 and intrinsic.hurdle(7.0, 1.5) == 8.5
    assert intrinsic.hurdle(float("nan"), None) == 6.0 and intrinsic.hurdle(5.0, -0.3) == 6.0
    rows = intrinsic.hurdle(pd.Series([4.0, 6.5]), pd.Series([2.0, float("nan")]))
    assert rows.tolist() == [8.0, 6.5]
    assert intrinsic.discount_rate(dict.fromkeys(intrinsic.MARKS, 2), base=8.5) == 12.5
    assert intrinsic.discount_rate(dict.fromkeys(intrinsic.MARKS, 0), base=8.5) == 8.5


def test_flat_earnings_are_a_perpetuity_and_growth_is_paid_for():
    assert intrinsic.equity_value(FLAT, 8.0) == pytest.approx(1250.0)  # 100 / 8%
    grown = FLAT | {"growth_1_5": 5.0, "growth_6_10": 5.0, "growth_terminal": 2.0}
    at_cost = grown | {"roic_1_5": 8.0, "roic_6_10": 8.0}
    assert intrinsic.equity_value(at_cost, 8.0) == pytest.approx(1250.0, rel=0.06)  # growth at the rate adds ~nothing
    assert intrinsic.equity_value(grown | {"roic_1_5": 30.0, "roic_6_10": 30.0}, 8.0) > 1400
    assert intrinsic.equity_value(grown | {"roic_1_5": 5.0, "roic_6_10": 5.0}, 8.0) < 1250  # below it, growth destroys


def test_growth_is_capped_and_a_lender_has_no_surplus():
    rich = FLAT | {"roic_1_5": 50.0, "roic_6_10": 50.0}
    capped = rich | {"growth_1_5": 8.0, "growth_6_10": 4.0, "growth_terminal": 2.0}
    wild = rich | {"growth_1_5": 90.0, "growth_6_10": 60.0, "growth_terminal": 7.9}
    assert intrinsic.equity_value(wild, 8.0) == pytest.approx(intrinsic.equity_value(capped, 8.0))
    cash = FLAT | {"surplus_net": 300.0}
    assert intrinsic.equity_value(cash, 8.0) == pytest.approx(1550.0)
    assert intrinsic.equity_value(cash, 8.0, lender=True) == pytest.approx(1250.0)
    with pytest.raises(ValueError):
        intrinsic.equity_value({"owner_earnings": 1.0}, 8.0)
    strong = intrinsic.equity_value(capped, 8.0, moat=4.5)
    assert strong > intrinsic.equity_value(capped, 8.0, moat=3.0)  # a weaker moat's returns fade


def _two(one=80.0, two=64.0, **over):
    """Two passes' stored answers: flat earnings at 8% on 10M shares are worth 100 and 80 a share."""

    def made(e):
        d = _data(owner_earnings=e)
        d["cases"]["low"] = dict(d["cases"]["base"], owner_earnings=e / 2)
        return json.dumps(d | over)

    return made(one), made(two)


def _stored(one=80.0, two=64.0, trap=None, **over):
    d1, d2 = _two(one, two, **({"trap": trap} if trap else {}))
    row = {"Ticker": "A", "Data_1": d1, "Data_2": d2, "Shares_M": 10.0, "Fin_Rate": 1.0,
           "Valued_At": pd.Timestamp("2026-11-29")}  # fmt: skip
    return pd.DataFrame([row | over])


def _frame(**over):
    return pd.DataFrame([{"Ticker": "A", "currentPrice": 60.0, "Fin_Rate": 1.0, "Grade_Moat": 4.5, "Grade_Mgmt": 4.0,
                          "Ordinary Shares Number_TTM": 10e6} | over])  # fmt: skip


def test_the_margin_takes_the_lower_pass_and_follows_the_price_and_the_exchange_rate():
    out = intrinsic.add_margin(_frame(), _stored()).iloc[0]
    assert (out["IV_1"], out["IV"], out["IV_Rate"]) == (pytest.approx(100.0), pytest.approx(80.0), 8.0)
    assert out["MoS"] == pytest.approx(25.0) and out["IV_Spread"] == pytest.approx(25.0)
    assert out["IV_Low"] == pytest.approx(40.0) and out["MoS_Low"] == pytest.approx(-50.0)  # the lower pass's low case
    assert intrinsic.add_margin(_frame(currentPrice=40.0), _stored()).iloc[0]["MoS"] == pytest.approx(50.0)
    fx = intrinsic.add_margin(_frame(Fin_Rate=0.5, currentPrice=30.0), _stored()).iloc[0]
    assert fx["IV"] == pytest.approx(40.0) and fx["MoS"] == pytest.approx(25.0)  # price and value moved together
    split = intrinsic.add_margin(_frame(**{"Ordinary Shares Number_TTM": 20e6}), _stored()).iloc[0]
    assert math.isnan(split["MoS"])
    assert intrinsic.add_margin(_frame(Ticker="B"), _stored()).iloc[0].isna()["MoS"]
    assert math.isnan(intrinsic.margin_of_safety(10, -5))
    assert intrinsic.add_margin(_frame(), _stored(Data_1="{}")).iloc[0].isna()["MoS"]


def _facts(**over):
    return {"lender": False, "moat": 4.5, "mgmt": 4.0, "hurdle": 6.0, "cyclical": False, "cycle": "ok", "ai": "ok",
            "cap": math.nan} | over  # fmt: skip


@pytest.mark.parametrize("over, mark, at_least", [
    ({"mgmt": 3.0}, "country_governance", 1), ({"ai": "caution"}, "disruption", 1),
    ({"ai": "fail"}, "disruption", 2), ({"lender": True}, "balance_sheet", 1),
])  # fmt: skip
def test_a_risk_mark_is_at_least_what_the_findings_say(over, mark, at_least):
    data = _data() | {"marks": dict.fromkeys(intrinsic.MARKS, 0)}
    assert intrinsic.guarded(data, _facts())["marks"] == dict.fromkeys(intrinsic.MARKS, 0)
    got = intrinsic.guarded(data, _facts(**over))["marks"]
    assert got[mark] == at_least and sum(got.values()) == at_least
    high = _data() | {"marks": dict.fromkeys(intrinsic.MARKS, 2)}
    assert intrinsic.guarded(high, _facts(**over))["marks"][mark] == 2  # never lowered


@pytest.mark.parametrize("over", [{"moat": 3.0}, {"moat": 3.5}, {"cyclical": True}, {"cycle": "caution"}])
def test_risks_priced_elsewhere_do_not_also_floor_a_mark(over):
    # Dec 4, 2026: a weak moat already loses growth for good, a cycle meets the earnings cap; one guard per risk.
    data = _data() | {"marks": dict.fromkeys(intrinsic.MARKS, 0)}
    assert intrinsic.guarded(data, _facts(**over))["marks"] == dict.fromkeys(intrinsic.MARKS, 0)


def test_the_country_spread_raises_the_rate_not_the_mark():
    data = _data() | {"marks": dict.fromkeys(intrinsic.MARKS, 0)}
    assert intrinsic.guarded(data, _facts(hurdle=8.0))["marks"]["country_governance"] == 0
    home = intrinsic.guarded_pass(data, 100.0, _facts())
    risky = intrinsic.guarded_pass(data, 100.0, _facts(hurdle=8.0))
    assert home["Rate"] == 6.0 and risky["Rate"] == 8.0 and risky["Base"] < home["Base"]


def test_earnings_surplus_and_growth_for_good_are_guarded_and_claims_count_in_full():
    used = lambda f, **c: intrinsic.guarded(_data(**c), f)["cases"]["base"]  # noqa: E731
    assert used(_facts(cap=70.0))["owner_earnings"] == 70.0 and used(_facts(cap=200.0))["owner_earnings"] == 100.0
    assert used(_facts(), surplus_net=100.0)["surplus_net"] == 50.0
    assert used(_facts(mgmt=3.0), surplus_net=100.0)["surplus_net"] == 0.0
    assert used(_facts(mgmt=3.0), surplus_net=-100.0)["surplus_net"] == -100.0
    assert used(_facts(moat=3.5), growth_terminal=2.0)["growth_terminal"] == 0.0
    assert used(_facts(), growth_terminal=2.0)["growth_terminal"] == 2.0
    assert used(_facts(moat=3.5), growth_terminal=-2.0)["growth_terminal"] == -2.0


def test_no_guard_ever_raises_a_value():
    rng = np.random.default_rng(1)
    for _ in range(300):
        case = {"owner_earnings": rng.uniform(-50, 200), "growth_1_5": rng.uniform(-5, 12),
                "growth_6_10": rng.uniform(-5, 8), "growth_terminal": rng.uniform(-2, 3),
                "roic_1_5": rng.uniform(2, 40), "roic_6_10": rng.uniform(2, 40),
                "surplus_net": rng.uniform(-200, 400)}  # fmt: skip
        data = {
            "marks": {m: int(rng.integers(0, 3)) for m in intrinsic.MARKS},
            "cases": dict.fromkeys(intrinsic.CASES, case),
        }
        f = _facts(moat=rng.uniform(2, 5), mgmt=rng.uniform(2, 5), spread=rng.uniform(0, 3), cap=rng.uniform(10, 300),
                   lender=bool(rng.integers(0, 2)), cyclical=bool(rng.integers(0, 2)))  # fmt: skip
        raw = intrinsic.value_pass(data, 10.0, f["moat"], f["lender"])
        safe = intrinsic.guarded_pass(data, 10.0, f)
        assert safe["Rate"] >= raw["Rate"]
        if case["owner_earnings"] > 0:  # a higher rate makes a loss smaller, which no list would show
            assert safe["Base"] <= raw["Base"] + 1e-9


def test_the_record_caps_earnings_at_the_days_exchange_rate():
    record = {"Owner_Earnings_Y0": 40e6, "Owner_Earnings_TTM": 60e6}
    out = intrinsic.add_margin(_frame(**record), _stored()).iloc[0]
    assert out["IV_1"] == pytest.approx(62.5)  # 50 on average, not 80: 50 / 8% / 10
    moved = intrinsic.add_margin(_frame(**{k: v / 2 for k, v in record.items()}, Fin_Rate=0.5), _stored()).iloc[0]
    assert moved["IV_1"] == pytest.approx(31.25)
    checked = intrinsic.add_margin(_frame(**record, Check_Earnings_Normal_Owner_Earnings=40.0), _stored()).iloc[0]
    assert checked["IV_1"] == pytest.approx(50.0)
    assert json.loads(checked["IV_Data_1"])["cases"]["base"]["owner_earnings"] == 40.0  # the card shows what was used


def _marks(trap="none", reason="", **topics):
    return {"trap": trap, "trap_reason": reason, "trap_topics": dict.fromkeys(intrinsic.TRAP_TOPICS, "none") | topics}


@pytest.mark.parametrize("one, two, verdict", [
    ({}, {}, "none"),
    # Dec 5, 2026: a topic marked possible does not make it possible; the passes' own verdicts do.
    ({"accounting": "possible"}, {}, "none"),
    ({"trap": "possible"}, {}, "possible"),
    ({"accounting": "likely"}, {}, "likely"),
    ({"trap": "likely"}, {}, "likely"),
    ({"trap": "possible"}, {"trap": "possible"}, "possible"),
    (dict.fromkeys(("accounting", "debt_funding"), "possible") | {"trap": "possible"}, dict.fromkeys(("accounting", "debt_funding"), "possible"), "possible"),
    # Dec 4, 2026: "possible" marks no longer add up to likely, however many both passes share.
    (dict.fromkeys(("accounting", "debt_funding", "obsolescence"), "possible") | {"trap": "possible"},
     dict.fromkeys(("accounting", "debt_funding", "obsolescence"), "possible"), "possible"),
    (dict.fromkeys(("secular_decline", "value_never_arrives"), "possible") | {"trap": "possible"},
     dict.fromkeys(("secular_decline", "value_never_arrives"), "possible"), "possible"),
])  # fmt: skip
def test_the_trap_verdict_is_worked_out_from_both_passes_marks(one, two, verdict):
    assert intrinsic.trap_of(_marks(**one), _marks(**two))[0] == verdict


def test_a_trap_reason_is_kept_and_an_incomplete_checklist_is_refused():
    assert intrinsic.trap_of(_marks("none", "a"), _marks("Likely", "b")) == ("likely", "b")
    assert intrinsic.trap_of(_marks(), {"trap": "none"})[0] is None
    assert intrinsic.trap_of(_marks(), _marks(trap=""))[0] is None  # no verdict of its own
    row = intrinsic.add_margin(
        _frame(), _stored(**dict(zip(("Data_1", "Data_2"), _two(**_marks("possible", "why")), strict=True)))
    ).iloc[0]
    assert row["IV_Trap"] == "possible"
    assert json.loads(row["IV_Data_1"])["breaks"][0] == "Value trap (possible): why"
    partial = _data() | {"trap_topics": {"accounting": "none"}}
    assert grading.parse_value(_answer(partial), 10.0, 4.0, False) is None
    assert grading.why_unusable(_answer(partial), 10.0, 4.0, False) == "no trap verdict"


def test_the_list_leaves_out_traps_and_failed_earnings_checks(monkeypatch):
    import fq.report.highlights as hl

    names = list("ABCDEFG")
    rows = pd.DataFrame({"Ticker": names, "Grade_Pass": True, "Check_Pass": True})
    monkeypatch.setattr(hl, "_screened", lambda tab: lambda df, n, h: rows if tab.name == "Income" else df.iloc[0:0])
    df = pd.DataFrame({"Ticker": names, "MoS": 40.0, "MoS_Low": [5, -1, 5, 5, 5, 5, np.nan],
                       "IV_Trap": ["none", "none", "likely", "possible", None, "none", "none"],
                       "Check_Earnings_Pass": [True, True, True, None, True, False, True]})  # fmt: skip
    assert hl.margin_list(df, 20)["Ticker"].tolist() == ["A", "B", "D", "G"]  # the low case is shown, not tested
    banks = df.assign(Business_Model="bank")  # a lender must keep a positive low case (Dec 5, 2026)
    assert hl.margin_list(banks, 20)["Ticker"].tolist() == ["A", "D"]
    assert hl.margin_list(df.assign(EBIT_Change_Recent=-60.0), 20).empty  # something breaking now


def test_what_cannot_reach_the_list_is_not_paid_for():
    ranked, now = _ranked_one(), pd.Timestamp("2026-11-29")
    stored = pd.DataFrame([{"Ticker": t, "Shares_M": 10.0, "Y0_End": pd.Timestamp("2025-12-31"), "Value_Hash": "old",
                            "TTM_End": pd.Timestamp("2026-06-30"), "Graded_At": pd.NaT, "Checked_At": pd.NaT,
                            "Valued_At": now} for t in "ABC"])  # fmt: skip
    frame = pd.DataFrame({"Ticker": list("ABCDE"), "MoS": [-5.0, 30.0, 20.0, np.nan, np.nan],
                          "Check_Earnings_Pass": [True, True, False, None, False]})  # fmt: skip
    none = pd.DataFrame()
    skip = lambda r: pipeline.hopeless(list("ABCDE"), frame, r, stored, none, none, now)  # noqa: E731
    assert skip(ranked) == {"A", "C", "E"}  # A has no margin, C and E failed; D was never asked, so it is
    # A newer twelve months alone does not ask A again (Dec 6, 2026: the guards re-read the TTM at every report)...
    assert skip(ranked.assign(PeriodEnd_TTM="2026-09-30")) == {"A", "C", "E"}
    assert skip(ranked.assign(PeriodEnd_Y0="2026-06-30")) == {"C", "E"}  # ...a new annual report does


def test_the_earnings_cap_counts_the_latest_year_once():
    row = pd.Series({"Owner_Earnings_Y1": 100e6, "Owner_Earnings_Y0": 100e6, "Owner_Earnings_TTM": 400e6,
                     "PeriodEnd_Y0": "2025-12-31", "PeriodEnd_TTM": "2026-03-31"})  # fmt: skip
    assert intrinsic.facts(row)["cap"] == pytest.approx(250.0)  # TTM shares three quarters with Y0: Y0 left out
    later = row.copy()
    later["PeriodEnd_TTM"] = "2026-09-30"  # half a year or more apart: Y0 holds quarters the TTM does not
    assert intrinsic.facts(later)["cap"] == pytest.approx(100.0)  # 100, 100, 400: a spike, held at the median


@pytest.mark.parametrize("record, cyclical, cap", [
    ([60, 70, 80, 90, 100], False, 100.0),  # rose every year: the latest, not ~1.5 years back (was 80, the mean)
    ([60, 70, 80, 90, 100], True, 80.0),  # a cyclical: the lower of median and mean
    ([50, 50, 50, 50, 120], False, 50.0),  # a spike: the median
])  # fmt: skip
def test_the_earnings_cap_is_the_records_normal_level(record, cyclical, cap):
    # Dec 6, 2026 (consultant review): the same normal level Value reads (`normalise._pick_level`), not the mean.
    row = pd.Series({f"Owner_Earnings_{p}": v * 1e6 for p, v in zip(("Y3", "Y2", "Y1", "Y0", "TTM"), record, strict=True)}
                    | {"PeriodEnd_Y0": "2025-12-31", "PeriodEnd_TTM": "2026-12-31", "Cyclical": cyclical})  # fmt: skip
    assert intrinsic.facts(row)["cap"] == pytest.approx(cap)


@pytest.mark.parametrize("nd_ebit, model, mark", [
    (3.0, "plain", 0), (5.0, "plain", 1), (7.0, "plain", 2), (7.0, "bank", 1), (math.nan, "plain", 0),
])  # fmt: skip
def test_net_debt_floors_an_operating_companys_balance_sheet_mark(nd_ebit, model, mark):
    # Dec 6, 2026: owner earnings are after interest, so the shares carry the debt; Quality's haircut thresholds.
    f = intrinsic.facts(pd.Series({"NetDebt_to_EBIT": nd_ebit, "Business_Model": model}))
    data = _data() | {"marks": dict.fromkeys(intrinsic.MARKS, 0)}
    assert intrinsic.guarded(data, f)["marks"]["balance_sheet"] == mark
    high = _data() | {"marks": dict.fromkeys(intrinsic.MARKS, 2)}
    assert intrinsic.guarded(high, f)["marks"]["balance_sheet"] == 2  # never lowered


def test_the_prompt_is_the_same_whatever_the_price(cfg):
    raw = make_raw(cfg)
    other = raw.copy()
    for col in ("currentPrice", "marketCap"):
        other[col] = other[col] * 3
    other["dividendYield"] = 9.0
    today = pd.Timestamp("2026-11-29")
    prompts = []
    for frame in (raw, other):
        row = calculate_metrics(frame, cfg).iloc[0]
        row = row.copy()
        for col, v in (("Value_Score", 91.0), ("Rank", 3.0), ("trailingPE", 13.3), ("MoS", 44.0)):
            row[col] = v if frame is raw else v * 2
        prompts.append(grading.prepare_value(row, pd.DataFrame(columns=["Ticker"]), pd.DataFrame(), today, cfg)[0])
    assert prompts[0] == prompts[1] and prompts[0].replace("{{STANCE}}", "").count("{{") == 0
    for word in ("Value_Score", "Cheapest", "Rank"):
        assert word not in prompts[0]


@pytest.mark.parametrize("leak", [
    "AcadeMedia trades at a 13.0% Owner Yield and 10.9x Forward P/E.",
    "Buying back stock at a forward P/E near 10x is textbook value creation.",
    "Acquisitions / market cap average 0.1%.",
    "Given the $2.2B market cap vs. $1.8B EV, leverage is low.",
    "Distributions support a dividend yield above 6%.",
    "It repurchased shares at low valuation multiples.",
    "Net cash is 35% of its market value.",
    "The stock is cheap.", "It refuses to buy back deeply discounted shares.",
])  # fmt: skip
def test_price_talk_is_taken_out_sentence_by_sentence(leak):
    text = f"Margins held through the cycle. {leak} The family owns a third of the company."
    out = grading.strip_prices(text)
    assert out == "Margins held through the cycle. The family owns a third of the company."


def test_the_research_passes_every_finding_without_prices():
    grade = pd.Series({"Moat": 4.0, "Management": 3.5, "Report_1": "Wide moat.", "Report_2": "It trades at 9x earnings.",
                       "Synthesis": "A fine business."})  # fmt: skip
    check = pd.Series({"Report": "Normal margins near 10%.", "NAV_Base": 120.0})
    out = grading._research(grade, {"book": check})
    assert "Moat 4.00 of 5, management 3.50" in out and "Wide moat." in out and "A fine business." in out
    assert "going concern, $m: 120.0" in out and "Normal margins" in out and "9x" not in out


def test_an_answer_is_read_only_complete_and_without_a_price():
    ok = grading.parse_value(_answer(), 10.0, 4.0, False)
    assert ok["Base"] == pytest.approx(125.0) and ok["Rate"] == 8.0
    assert grading.parse_value(_answer(prose="The shares look undervalued."), 10.0, 4.0, False) is None
    assert grading.parse_value(_answer(prose="Pricing power is real; I used no price."), 10.0, 4.0, False)
    debt = "Net debt is just 0.2x EBIT, interest cover is 22.0x, and cash nearly covers total debt."
    assert grading.parse_value(_answer(prose=debt), 10.0, 4.0, False)  # leverage is no price (the pilot, KLAC)
    assert grading.strip_prices(debt) == debt
    assert grading.strip_prices("Rivals were bought at 12x EBITDA.") == ""
    assert "speaks of a price" in grading.why_unusable("It is undervalued.", 10.0, 4.0, False)
    broken = _data()
    del broken["cases"]["base"]["roic_1_5"]
    assert grading.parse_value(_answer(broken), 10.0, 4.0, False) is None
    assert grading.parse_value("no block", 10.0, 4.0, False) is None


class _Models:
    def __init__(self, text, finish="STOP", out=1000):
        self.text, self.finish, self.out, self.configs = text, finish, out, []

    def generate_content(self, model, contents, config):
        self.configs.append(config)
        part = SimpleNamespace(text=self.text, thought=False)
        usage = SimpleNamespace(candidates_token_count=self.out, thoughts_token_count=0, prompt_token_count=1000,
                                cached_content_token_count=0)  # fmt: skip
        candidate = SimpleNamespace(
            content=SimpleNamespace(parts=[part]), finish_reason=SimpleNamespace(name=self.finish)
        )
        return SimpleNamespace(candidates=[candidate], usage_metadata=usage)


def test_the_call_has_no_search_and_a_cut_answer_is_refused():
    models = _Models(_answer())
    text, _ = grading._call(SimpleNamespace(models=models), grading.VALUE_MODEL, "p", 100, "A")
    assert text and not models.configs[0].tools
    cut = SimpleNamespace(models=_Models(_answer(), finish="MAX_TOKENS"))
    with pytest.raises(grading.Truncated):
        grading._call(cut, grading.VALUE_MODEL, "p", 100, "A")


def test_the_second_pass_is_the_sceptic_and_the_prompt_states_the_caps(cfg):
    seen = []

    class Models(_Models):
        def generate_content(self, model, contents, config):
            seen.append(contents[0])
            return super().generate_content(model, contents, config)

    client = SimpleNamespace(models=Models(_answer()))
    prompt = grading.value_prompt("Acme", "ACM", "figures", "research", pd.Timestamp("2026-11-29"))
    grading.value_company(client, "ACM", prompt, 10.0, 4.0, False)
    assert len(seen) == 2 and "SCEPTIC" not in seen[0] and "THE SCEPTIC" in seen[1]
    assert "{{" not in seen[0] + seen[1] and "**2%** for good" in seen[0]


def test_the_budget_counts_calls_in_flight():
    b = grading.Budget(1.0)
    b.take(0.6)
    with pytest.raises(grading.BudgetSpent):
        b.take(0.6)
    b.settle(0.6, 0.1)
    b.take(0.6)
    assert b.spent == pytest.approx(0.1) and not b.room(0.5)


def _ranked_one():
    return pd.DataFrame([{"Ticker": t, "shortName": t, "Business_Model": "operating", "Fin_Rate": 1.0,
                          "Ordinary Shares Number_TTM": 10e6, "PeriodEnd_Y0": "2025-12-31",
                          "PeriodEnd_TTM": "2026-06-30"} for t in "ABCDE"])  # fmt: skip


def _run(tmp_path, cap, **model):
    grades = pd.DataFrame({"Ticker": list("ABCDE"), "Moat": 4.0, "Management": 4.0,
                           "Graded_At": pd.Timestamp("2026-11-10")})  # fmt: skip
    client = SimpleNamespace(models=_Models(_answer(), **model))
    path = tmp_path / "intrinsic.parquet"
    out = grading.run_values(list("ABCDE"), _ranked_one(), grades, pd.DataFrame(), path, cap, client=client)
    return out, path, grades


def test_a_run_values_everyone_and_is_due_again_only_for_a_reason(tmp_path):
    out, path, grades = _run(tmp_path, 100.0)
    stored, now = grading.load_values(path), pd.Timestamp.now()
    assert len(out) == len(stored) == 5 and (stored["Base_1"].round(6) == 125.0).all()
    due = lambda r, v, g: grading.values_due(list("ABCDE"), r, v, g, pd.DataFrame(), now)  # noqa: E731
    ranked = _ranked_one()
    assert due(ranked, stored, grades) == []
    assert due(ranked.assign(PeriodEnd_TTM="2026-09-30"), stored, grades) == list("ABCDE")
    assert due(ranked.assign(**{"Ordinary Shares Number_TTM": 20e6}), stored, grades) == list("ABCDE")
    assert due(ranked, stored, grades.assign(Graded_At=pd.Timestamp("2026-11-20"))) == list("ABCDE")
    assert due(ranked, stored.assign(Value_Hash="old"), grades) == list("ABCDE")


def test_a_run_never_passes_its_cap(tmp_path):
    out, path, _ = _run(tmp_path, 0.9, out=30000)  # each pass costs about $0.30 to $0.60: room for a company at most
    spent = grading.load_values(path)["Cost_USD"].sum() if path.exists() else 0.0
    assert len(out) < 5 and spent <= 0.9


def test_the_list_orders_by_margin_among_those_that_pass_somewhere(monkeypatch):
    import fq.report.highlights as hl

    cheap = pd.DataFrame(
        {"Ticker": ["A", "B", "C"], "Grade_Pass": [True, True, True], "Check_Pass": [True, False, True]}
    )
    income = pd.DataFrame({"Ticker": ["A", "D"], "Grade_Pass": [True, None], "Check_Pass": [True, True]})
    frames = {"Cheap and good": cheap, "Income": income}
    monkeypatch.setattr(hl, "_screened", lambda tab: lambda df, n, h: frames.get(tab.name, df.iloc[0:0]))
    df = pd.DataFrame({"Ticker": list("ABCD"), "MoS": [10.0, 90.0, 40.0, 80.0], "MoS_Low": 1.0, "IV_Trap": "none"})
    out = hl.margin_list(df, 20)
    assert out["Ticker"].tolist() == ["C", "A"]  # B failed its check, D is not graded
    assert out["MoS_From"].tolist() == ["Cheap and good", "Cheap and good · Income"]
    assert hl.margin_list(df.assign(MoS=[-5.0, 1, np.nan, 2]), 20).empty
    assert hl.margin_list(df.drop(columns="MoS"), 20).empty
    assert hl.MARGIN_LIST not in hl.THE_LIST_SOURCES and len(hl.margin_list(df, 1)) == 1


def test_a_company_held_back_is_left_off_the_list(monkeypatch):
    import fq.report.highlights as hl

    rows = pd.DataFrame({"Ticker": ["CTVA", "A"], "Grade_Pass": True, "Check_Pass": True})
    monkeypatch.setattr(hl, "_screened", lambda tab: lambda df, n, h: rows if tab.name == "Income" else df.iloc[0:0])
    out = hl.margin_list(
        pd.DataFrame({"Ticker": ["CTVA", "A"], "MoS": [77.0, 10.0], "MoS_Low": 1.0, "IV_Trap": "none"}), 20
    )
    assert out["Ticker"].tolist() == ["A"]


def test_the_list_shows_at_most_twenty_with_the_rate_and_the_terminal_growth(monkeypatch):
    import fq.report.highlights as hl
    from fq.report import screens as sc

    names = [f"T{i}" for i in range(30)]
    rows = pd.DataFrame({"Ticker": names, "Grade_Pass": True, "Check_Pass": True})
    monkeypatch.setattr(hl, "_screened", lambda tab: lambda df, n, h: rows if tab.name == "Income" else df.iloc[0:0])
    out = hl.margin_list(
        pd.DataFrame({"Ticker": names, "MoS": np.arange(30.0) - 2, "MoS_Low": 1.0, "IV_Trap": "none"}), hl.MARGIN_N
    )
    assert len(out) == 20 and (out["MoS"] > 0).all()
    from fq.report import value_line

    assert "IV_Rate" in {c[1] for c in sc.MARGIN_COLUMNS}
    assert "terminal growth 2.0%" in str(value_line.svg(10.0, 20.0, 18.0, spread=11.0, growth=2.0))
    data = json.dumps(_data(growth_terminal=9.0))
    got = intrinsic.add_margin(_frame(), _stored(Data_1=data, Data_2=data)).iloc[0]
    assert got["IV_Growth"] == 2.0  # as used: a figure above the cap is the cap
    assert intrinsic.add_margin(_frame(Grade_Moat=3.5), _stored(Data_1=data, Data_2=data)).iloc[0]["IV_Growth"] == 0.0


def test_a_price_verdict_on_land_is_not_one_on_the_shares():
    land = "Assets are backed by undervalued urban land and liquid holdings."
    assert grading.parse_value(_answer(prose=land), 10.0, 4.0, False)  # 3201.T was refused twice for this
    assert grading.parse_value(_answer(prose="The shares look undervalued."), 10.0, 4.0, False) is None


def test_a_split_since_the_full_fetch_keeps_the_old_price_and_asks_for_a_full_fetch():
    from fq import fetch, refresh
    from fq.settings import Settings

    days = pd.date_range("2026-11-20", periods=8, tz="Asia/Tokyo")
    splits = pd.DataFrame(0.0, index=days, columns=["A", "B", "C"])
    splits.loc[days[7], "A"] = 4.0  # Nov 27
    row = lambda **k: pd.Series({"Ticker": "A", "Fetched_At": "2026-11-14 11:02", "Splits": None} | k)  # noqa: E731
    assert fetch.new_split(row(), splits) == "2026-11-27"
    assert fetch.new_split(row(Fetched_At="2026-11-28 09:00"), splits) is None  # fetched after it
    assert fetch.new_split(row(Splits="2026-11-27 x4", Fetched_At="2026-11-27 23:00"), splits) is None
    assert fetch.new_split(row(Ticker="B"), splits) is None and fetch.new_split(row(), None) is None
    now = pd.Timestamp("2026-11-29")
    assert refresh.reason(row(Split_Pending="2026-11-27"), Settings(), now) == "split"


def test_the_forward_test_follows_the_margin_of_safety_list():
    # Dec 7, 2026: it joins the Dec 30 freeze with every other tab.
    published = pd.DataFrame({"List": ["Cheapest", "Margin of safety"], "Ticker": ["A", "B"]})
    ranked = pd.DataFrame({"Ticker": ["A", "B"], "Rank": [1, 2]})
    cohort = forward.freeze_cohort(published, ranked, set(), forward.START, forward.START)
    assert cohort["List"].tolist() == ["Cheapest", "Margin of safety"]


def test_the_check_gate_gets_what_the_book_verdict_reads(cfg):
    cols = ["Ticker", "Kind", "Pass", "Checked_At", "Topics", "NAV_Base"]
    grading.save_checks(pd.DataFrame([["A", "book", False, pd.Timestamp("2026-11-14"), "[]", 80.0]], columns=cols),
                        cfg.data_dir / "checks.parquet")  # fmt: skip
    gate = pd.read_parquet(forward.freeze_check_gate(pipeline.gate_checks(cfg), cfg.data_dir / "gate.parquet"))
    assert gate["Pass"].tolist() == [True]  # short of the book, but the estimate holds


def test_the_line_starts_at_zero_with_two_unnumbered_verticals():
    out = str(value_line.svg(60.0, 100.0, 80.0, width=220))
    assert 'class="vl-zero" x1="6" ' in out and "<text" not in out
    end, x = 110.0, lambda v: 6 + v / 110.0 * 208
    assert end and f'class="vl-mos0" x1="{x(80):.1f}"' in out and f'class="vl-mos30" x1="{x(56):.1f}"' in out
    assert f'cx="{x(60):.1f}"' in out
    assert str(value_line.svg(60.0, float("nan"), 80.0)) == "" == str(value_line.svg(60.0, -1.0, 80.0))


def test_the_page_card_shows_both_estimates_and_the_spread():
    row = pd.Series({"Grade_Listed": True, "IV_1": 100.0, "IV_2": 80.0, "IV": 80.0, "IV_Rate": 9.0, "IV_Spread": 25.0,
                     "IV_Low": 40.0, "IV_High": 120.0, "MoS": 25.0, "currentPrice": 60.0, "IV_Date": "2026-11-29",
                     "IV_Data_1": "{}", "IV_Data_2": json.dumps(_data())})  # fmt: skip
    card = value_line.card(row)
    assert (card["one"], card["two"], card["mos"], card["spread"], card["wide"]) == (
        "$100.00",
        "$80.00",
        "25%",
        "25%",
        False,
    )
    assert card["breaks"] == ["One", "Two"] and card["marks"][0]["word"] == "some risk"
    assert value_line.card(row.drop("Grade_Listed")) is not None  # shown on a list or not (Dec 11, 2026)
    assert value_line.card(row.drop("IV_2")) is None


def test_a_waiting_budget_lets_a_call_start_once_the_calls_in_flight_settle():
    import threading

    b = grading.Budget(1.0, wait=True)
    b.take(0.6)
    started = threading.Event()
    t = threading.Thread(target=lambda: (b.take(0.6), started.set()))
    t.start()
    assert not started.wait(0.2)  # waits: 0.6 in flight
    b.settle(0.6, 0.1)
    t.join(2)
    assert started.is_set() and b.room(0.9) and not b.room(0.95)  # against what is spent: $0.10
    b.settle(0.6, 0.6)
    with pytest.raises(grading.BudgetSpent):  # nothing in flight and still no room: refused, not waited
        b.take(0.6)
