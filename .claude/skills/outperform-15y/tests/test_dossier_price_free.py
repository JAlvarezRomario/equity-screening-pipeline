"""The dossier's new blocks stay blind to the price and to the AI passes' numbers; the reveal's peer multiples."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import dossier  # noqa: E402
import reveal  # noqa: E402

SENTINELS = ("987654", "123456", "77.77", "55.55", "4321")


def _pass(case_for: str) -> str:
    case = {"owner_earnings": 123456.789, "growth_1_5": 77.77, "growth_6_10": 77.77, "growth_terminal": 77.77,
            "roic_1_5": 55.55, "roic_6_10": 55.55, "surplus_net": 4321.0}  # fmt: skip
    return json.dumps({
        "case_for": case_for, "breaks": ["A rival wins the key customer."], "confidence": "medium",
        "known_through": "TTM", "marks": dict.fromkeys(dossier.intrinsic.MARKS, 1),
        "reasons": dict.fromkeys(dossier.intrinsic.MARKS, "Some risk here."),
        "cases": {"low": case, "base": case, "high": case},
    })  # fmt: skip


def _passes() -> pd.DataFrame:
    return pd.DataFrame([{"Ticker": "AAA", "Data_1": _pass("A toll road for widgets."),
                          "Data_2": _pass("The sceptic doubts the toll."), "Valued_At": "2026-12-01",
                          "Base_1": 987654.0, "Rate_1": 77.77}])  # fmt: skip


def _universe(n: int = 30) -> pd.DataFrame:
    rows = [{"Ticker": f"T{i}", "industry": "Widgets", "sector": "Industrials", "Rank_Group": "ranked",
             "Quality_Score": 50.0, "Quality_Rank": i + 1, "Pct_ROIC_Norm": 50.0, "Per_Share_Compounding": float(i),
             "ROIC_Norm": 10.0 + i % 5, "Owner_Earnings_Compounding": 3.0, "Revenue_Per_Share_CAGR": 4.0,
             "operatingMargins_Avg": 12.0} for i in range(n)]  # fmt: skip
    return pd.DataFrame(rows)


def test_ai_passes_block_words_only():
    text = "\n".join(dossier.ai_passes_block("AAA", _passes()))
    assert "A toll road for widgets." in text and "The sceptic doubts the toll." in text
    assert "A rival wins the key customer." in text and "Some risk here." in text
    for s in SENTINELS:
        assert s not in text


def test_ai_passes_block_absent():
    assert "No AI value passes" in "\n".join(dossier.ai_passes_block("ZZZ", _passes()))


def test_outside_view_price_free_and_p90():
    row = pd.Series({"Ticker": "T3", "industry": "Widgets", "sector": "Industrials", "Rank_Group": "ranked",
                     "Quality_Score": 61.0, "Quality_Rank": 4, "Pct_ROIC_Norm": 70.0, "ROIC_Norm": 12.0,
                     "Per_Share_Compounding": 3.0, "currentPrice": 987654.321, "Owner_Yield": 55.55})  # fmt: skip
    lines, p90 = dossier.outside_view_block(row, _universe())
    text = "\n".join(lines)
    assert "industry Widgets" in text
    assert p90 == pytest.approx(pd.Series(range(30), dtype=float).quantile(0.9))
    for s in SENTINELS:
        assert s not in text


def test_universe_allowlist_has_no_price_columns():
    banned = ("Price", "price", "Yield", "Value_", "MoS", "IV", "Market", "Momentum", "beta", "Rank_Bench")
    for c in dossier.UNIVERSE_COLUMNS:
        assert not any(b in c for b in banned), c


def test_pending_lists_missing_pieces_only():
    full = dossier.pending("AAA", {"Moat": 4}, {dossier.grading.EARNINGS: 1, dossier.grading.BOOK: 1}, _passes(), True)
    assert full == []
    bare = dossier.pending("ZZZ", None, {}, _passes(), True)
    assert len(bare) == 4 and any("AI value passes" in p for p in bare)
    assert not any("book check" in p for p in dossier.pending("ZZZ", None, {}, _passes(), False))


def _fresh_row(**over) -> pd.Series:
    base = {"Ticker": "AAA", "Fetched_At": "2026-11-12 22:51", "PeriodEnd_TTM": "2026-09-30",
            "PeriodEnd_Y0": "2026-06-30", "Ordinary Shares Number_TTM": 1_000e6}  # fmt: skip
    return pd.Series({**base, **over})


def _live(**over) -> dict:
    base = {"splits": [], "shares": 1_005e6, "latest_quarter": pd.Timestamp("2026-09-30"),
            "latest_annual": pd.Timestamp("2026-06-30"), "error": None}  # fmt: skip
    return {**base, **over}


def test_freshness_consistent():
    lines, flags = dossier.freshness_block(_fresh_row(), _live(), None, _passes())
    assert flags == [] and any("Consistent" in x for x in lines)


def test_freshness_split_after_fetch_and_share_jump():
    live = _live(splits=[(pd.Timestamp("2026-12-01"), 10.0)], shares=10_000e6)
    _, flags = dossier.freshness_block(_fresh_row(), live, None, _passes())
    assert any("after the pipeline's fetch" in f for f in flags)
    assert any("change of basis" in f for f in flags)


def test_freshness_newer_report_old_grade_and_old_pass_basis():
    passes = _passes().assign(Shares_M=100.0)
    grade = {"Y0_End": "2025-06-30"}
    _, flags = dossier.freshness_block(_fresh_row(), _live(latest_quarter=pd.Timestamp("2026-12-31")), grade, passes)
    assert any("newer quarter" in f for f in flags)
    assert any("grade read" in f for f in flags)
    assert any("old basis" in f for f in flags)


def test_freshness_offline_and_error_never_flag():
    assert dossier.freshness_block(_fresh_row(), None, None, _passes())[1] == []
    lines, flags = dossier.freshness_block(_fresh_row(), _live(error="no network"), None, _passes())
    assert flags == [] and any("unavailable" in x for x in lines)


def test_peer_multiples_drop_non_positive():
    uni = pd.DataFrame({"Rank_Group": ["ranked"] * 20, "industry": ["Widgets"] * 20, "sector": ["Industrials"] * 20,
                        "Owner_Yield": [5.0] * 18 + [0.0, -2.0], "NAV_to_Price": [50.0] * 19 + [-1.0]})  # fmt: skip
    row = pd.Series({"Rank_Group": "ranked", "industry": "Widgets", "sector": "Industrials"})
    m = reveal.peer_multiples(row, uni)
    assert m["peers"] == "industry Widgets"
    assert m["p_oe"]["n"] == 18 and m["p_oe"]["p50"] == pytest.approx(20.0)
    assert m["p_nav"]["n"] == 19 and m["p_nav"]["p50"] == pytest.approx(2.0)


def test_cycle_block_drops_overlapping_y0_from_averages():
    row = pd.Series({
        "Business_Model": "operating",
        "Parent_Share": 1.0,
        "Cyclical": True,
        "PeriodEnd_Y1": "2025-06-30",
        "PeriodEnd_Y0": "2026-06-30",
        "PeriodEnd_TTM": "2026-09-30",
        "Owner_Earnings_Y1": 100e6,
        "Owner_Earnings_Y0": 300e6,
        "Owner_Earnings_TTM": 300e6,
        "Total Revenue_Y1": 1000e6,
        "Total Revenue_Y0": 1000e6,
        "Total Revenue_TTM": 1000e6,
        "EBIT_Y1": 100e6,
        "EBIT_Y0": 300e6,
        "EBIT_TTM": 300e6,
    })
    lines, mean_m = dossier.cycle_block(row, {}, 10.0)
    text = "\n".join(lines)
    assert "Y0*" in text
    assert mean_m == pytest.approx(200.0)  # mean of Y1 (100) and TTM (300), not (100+300+300)/3


def test_gates_and_economics_include_percent_units():
    by_col = {c: suf for _, c, _, suf in (*dossier.GATES, *dossier.ECONOMICS)}
    assert by_col["Accruals"] == "%"
    assert by_col["SBC_to_Revenue"] == "%"
    assert by_col["Equity_to_Assets"] == "%"
    assert by_col["Gross_Margin_StdDev"] == " pp"


def test_dividend_record_block_price_free():
    payments = json.dumps({f"{y}-06-15": 1.0 + 0.05 * (y - 2006) for y in range(2006, 2026)})
    row = pd.Series({
        "DPS_Payments": payments,
        "Fetched_At": "2026-03-01",
        "Business_Model": "operating",
        "sector": "Industrials",
        "currentPrice": 987654.321,
    })
    text = "\n".join(dossier.dividend_record_block(row))
    assert "Unbroken regular dividend years:" in text
    assert "Through recessions" in text
    for s in SENTINELS:
        assert s not in text


def test_research_compact_hides_reports_only_when_passes_agree():
    grade = pd.Series({
        "Moat": 4.0, "Management": 4.0, "Moat_1": 4.0, "Moat_2": 4.0, "Mgmt_1": 4.0, "Mgmt_2": 4.0,
        "Synthesis": "Clean synthesis.", "Report_1": "Long pass one.", "Report_2": "Long pass two.",
    })
    compact = dossier._research_block(grade, {}, "AAA", compact=True)
    assert "Clean synthesis." in compact and "Long pass one." not in compact
    full = dossier._research_block(grade, {}, "AAA", compact=False)
    assert "Long pass one." in full and "Long pass two." in full
    disagree = grade.copy()
    disagree["Moat_2"] = 3.5
    compact_disagree = dossier._research_block(disagree, {}, "AAA", compact=True)
    assert "Long pass one." in compact_disagree


def _capex_row(cyclical: bool, model: str = "operating", da: bool = True) -> pd.Series:
    """Five years and TTM, capex 300 against D&A 100, and no growth capex from the pipeline."""
    r = {"Ticker": "CAP", "Business_Model": model, "Cyclical": cyclical, "Parent_Share": 1.0}
    ends = {"Y4": "2021-12-31", "Y3": "2022-12-31", "Y2": "2023-12-31", "Y1": "2024-12-31", "Y0": "2025-12-31",
            "TTM": "2026-09-30"}  # fmt: skip
    for p, end in ends.items():
        r.update({f"PeriodEnd_{p}": end, f"Owner_Earnings_{p}": 1e9, f"Total Revenue_{p}": 1e10,
                  f"EBIT_{p}": 1.5e9, f"Capital Expenditure_{p}": -3e8, f"Growth_Capex_Owner_{p}": 0.0})  # fmt: skip
        if da:
            r[f"Depreciation And Amortization_{p}"] = 1e8
    return pd.Series(r)


def test_growth_capex_zero_stands_where_the_pipeline_judged():
    lines, _ = dossier.cycle_block(_capex_row(cyclical=False), {}, 100.0)
    assert lines == []  # eligible with D&A: the pipeline's 0 is a finding, nothing added, no block


def test_growth_capex_added_where_the_pipeline_could_not_judge():
    for row in (_capex_row(cyclical=True), _capex_row(cyclical=False, da=False)):
        lines, _ = dossier.cycle_block(row, {}, 100.0)
        text = "\n".join(lines)
        if row["Cyclical"]:
            assert "| 200 |" in text  # capex 300 above D&A 100, in $m
        else:
            assert lines == [] or "| 0 |" in text  # no D&A: nothing to measure against, nothing added


def test_fx_drift_sd_suggestion():
    assert dossier.fx_drift_sd("USD", 0.0, 0.0) == 0.0
    assert dossier.fx_drift_sd("EUR", 0.0, -0.8) == 1.0
    assert dossier.fx_drift_sd("TRY", 4.0, -20.0) == 2.0
    assert dossier.fx_drift_sd("JPY", 0.0, float("nan")) == 2.0
