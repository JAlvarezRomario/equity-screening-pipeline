"""The dossier's blocks stay blind to the price; the reveal's peer multiples."""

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


def _universe(n: int = 30) -> pd.DataFrame:
    rows = [{"Ticker": f"T{i}", "industry": "Widgets", "sector": "Industrials", "Rank_Group": "ranked",
             "Quality_Score": 50.0, "Quality_Rank": i + 1, "Pct_ROIC_Norm": 50.0, "Per_Share_Compounding": float(i),
             "ROIC_Norm": 10.0 + i % 5, "Owner_Earnings_Compounding": 3.0, "Revenue_Per_Share_CAGR": 4.0,
             "operatingMargins_Avg": 12.0} for i in range(n)]  # fmt: skip
    return pd.DataFrame(rows)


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
    full = dossier.pending("AAA", {"Moat": 4}, {dossier.grading.EARNINGS: 1, dossier.grading.BOOK: 1}, True)
    assert full == []
    bare = dossier.pending("ZZZ", None, {}, True)
    assert len(bare) == 3 and not any("AI value passes" in p for p in bare)  # removed Dec 13, 2026
    assert not any("book check" in p for p in dossier.pending("ZZZ", None, {}, False))


def _fresh_row(**over) -> pd.Series:
    base = {"Ticker": "AAA", "Fetched_At": "2026-11-12 22:51", "PeriodEnd_TTM": "2026-09-30",
            "PeriodEnd_Y0": "2026-06-30", "Ordinary Shares Number_TTM": 1_000e6}  # fmt: skip
    return pd.Series({**base, **over})


def _live(**over) -> dict:
    base = {"splits": [], "shares": 1_005e6, "latest_quarter": pd.Timestamp("2026-09-30"),
            "latest_annual": pd.Timestamp("2026-06-30"), "error": None}  # fmt: skip
    return {**base, **over}


def test_freshness_consistent():
    lines, flags = dossier.freshness_block(_fresh_row(), _live(), None)
    assert flags == [] and any("Consistent" in x for x in lines)


def test_freshness_split_after_fetch_and_share_jump():
    live = _live(splits=[(pd.Timestamp("2026-12-01"), 10.0)], shares=10_000e6)
    _, flags = dossier.freshness_block(_fresh_row(), live, None)
    assert any("after the pipeline's fetch" in f for f in flags)
    assert any("change of basis" in f for f in flags)


def test_freshness_newer_report_and_old_grade():
    grade = {"Y0_End": "2025-06-30"}
    _, flags = dossier.freshness_block(_fresh_row(), _live(latest_quarter=pd.Timestamp("2026-12-31")), grade)
    assert any("newer quarter" in f for f in flags)
    assert any("grade read" in f for f in flags)


def test_freshness_offline_and_error_never_flag():
    assert dossier.freshness_block(_fresh_row(), None, None)[1] == []
    lines, flags = dossier.freshness_block(_fresh_row(), _live(error="no network"), None)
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
    lines, mean_m, _ = dossier.cycle_block(row, {}, 10.0)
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
    lines, _, _ = dossier.cycle_block(_capex_row(cyclical=False), {}, 100.0)
    assert lines == []  # eligible with D&A: the pipeline's 0 is a finding, nothing added, no block


def test_growth_capex_added_where_the_pipeline_could_not_judge():
    for row in (_capex_row(cyclical=True), _capex_row(cyclical=False, da=False)):
        lines, _, _ = dossier.cycle_block(row, {}, 100.0)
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


def test_quarterly_block_renders_chronological_and_price_free():
    row = pd.Series({
        "PeriodEnd_Q4": "2025-09-30", "Total Revenue_Q4": 100e6, "Pretax Income_Q4": 20e6, "Net Income_Q4": 15e6,
        "PeriodEnd_Q0": "2026-09-30", "Total Revenue_Q0": 120e6, "Pretax Income_Q0": 26e6, "Net Income_Q0": 20e6,
        "Total Unusual Items_Q0": -2e6, "Interest Expense_Q0": 1e6, "currentPrice": 987654.0,
    })
    text = "\n".join(dossier.quarterly_block(row))
    assert "Recent quarterly trajectory" in text
    assert text.index("| Q4 |") < text.index("| Q0 |")
    assert "revenue +20.0% YoY" in text and "pretax income +30.0% YoY" in text
    for s in SENTINELS:
        assert s not in text
    assert dossier.quarterly_block(pd.Series({"Ticker": "EMPTY"})) == []


def test_diagnostics_block_strips_prices():
    row = pd.Series({
        "Accounting_Standard": "ifrs", "Inflation_Basis": "restated", "Lease_Adjusted": True,
        "CapEx_Estimated": "TTM", "TTM_Check_Gap": 0.12, "Shock_Gross_Margin": 31.5,
        "Shock_PeriodEnd": "2022-12-31",
        "Anomaly_Notes": "TTM Operating Cash Flow removed as implausible. The stock trades at 987654x earnings.",
    })
    text = "\n".join(dossier.diagnostics_block(row))
    assert "IFRS" in text and "IAS 29 hyperinflation" in text and "lease-adjusted: yes" in text
    assert "CapEx estimated" in text and "TTM check gap" in text and "31.5%" in text
    assert "TTM Operating Cash Flow removed as implausible" in text
    for s in SENTINELS:
        assert s not in text


def test_check_summary_lines_surfaces_topics_and_strips_prices():
    checks = {
        dossier.grading.EARNINGS: pd.Series({
            "Pass": False, "Tag": "peak earnings",
            "Headline": "Margins sit above normal. Stock trades at 987654x.",
            "Why": "Grey-market tailwind fading.",
            "Topics": json.dumps([
                {"name": "Cycle", "status": "fail"},
                {"name": "Net cash", "status": "caution"},
            ]),
        }),
        dossier.grading.BOOK: pd.Series({
            "Pass": True, "Tag": "", "Headline": "Going concern at 92% of book.", "Why": "",
            "Topics": json.dumps([{"name": "Reaches shareholders", "status": "ok"}]),
        }),
    }
    text = "\n".join(dossier.check_summary_lines(checks))
    assert "Earnings check: pass False | tag: peak earnings | Cycle: fail; Net cash: caution" in text
    assert "Book check: pass True | Reaches shareholders: ok" in text
    assert "Margins sit above normal." in text
    for s in SENTINELS:
        assert s not in text


def test_currency_check_prints_the_flag_not_the_ratio():
    row = pd.Series({"Ticker": "ZZZ.L", "financialCurrency": "GBP", "Net Income_TTM": 130.0, "marketCap": 1500.0,
                     "trailingPE": 15.0, "Fin_Rate": 1.30})  # fmt: skip
    assert dossier.currency_suspect(row)
    assert not dossier.currency_suspect(row.replace({"ZZZ.L": "FOUR.L"}))  # checked
    assert not dossier.currency_suspect(row.replace({130.0: 100.0}))  # pounds priced as pounds


def _anon_row() -> pd.Series:
    row = {"Ticker": "ACME", "shortName": "Acme Widgets Corp", "longName": "Acme Widgets Corporation",
           "country": "United States", "industry": "Widgets", "sector": "Industrials", "Rank_Group": "ranked",
           "Business_Model": "operating", "currentPrice": 987654.321, "marketCap": 123456e6, "Owner_Yield": 55.55,
           "Fetched_At": "2026-11-12", "Inflation_Local": 2.5, "Inflation_US": 2.5, "ROIC_Norm": 20.0,
           "heldPercentInsiders": 0.234}  # fmt: skip
    for i, p in enumerate(dossier.PERIODS):
        row |= {f"Owner_Earnings_{p}": 100e6 + i * 5e6, f"Ordinary Shares Number_{p}": 50e6,
                f"Total Revenue_{p}": 1_111_111e6, f"Gross Profit_{p}": 400e6, f"EBIT_{p}": 150e6,
                f"Cash Dividends Paid_{p}": -40e6, f"Repurchase Of Capital Stock_{p}": -10e6,
                f"Common Stock Equity_{p}": 777_777e6, f"PeriodEnd_{p}": f"202{i}-06-30"}  # fmt: skip
    return pd.Series(row)


def test_anonymous_sheet_hides_name_ticker_size_and_price(monkeypatch, tmp_path):
    monkeypatch.setattr(dossier, "ANON", tmp_path)
    monkeypatch.setattr(dossier, "findings", lambda t: (None, {}))
    code = dossier.anon_code("ACME")
    assert code == dossier.anon_code("acme") and code != dossier.anon_code("OTHER")
    text = dossier.anonymous_sheet(_anon_row(), code, _universe())
    assert code in text and "Record's normal level: 100" in text
    assert "Held by insiders: 23%" in text  # owner alignment, a ratio (Dec 12, 2026)
    for banned in ("ACME", "Acme", "Widgets Corp", "1,111,111", "777,777", "2024-06-30", "toll road", *SENTINELS):
        assert banned not in text, banned


def _balance_row() -> pd.Series:
    row = {"Ticker": "AAA", "Business_Model": "industrial", "currentPrice": 987654.321, "marketCap": 123456e9,
           "Current Assets_Y0": 500e6, "Total Liabilities Net Minority Interest_Y0": 300e6, "Preferred Stock_Y0": 20e6,
           "Tangible Book Value_Y0": 400e6, "Ordinary Shares Number_Y4": 100e6, "Ordinary Shares Number_Y0": 100e6,
           "Non Current Pension And Other Postretirement Benefit Plans_Y0": 50e6}  # fmt: skip
    for i, p in enumerate(("Y4", "Y3", "Y2", "Y1", "Y0")):
        row[f"Total Unusual Items_{p}"] = -10e6 if i != 2 else 5e6
        row[f"Repurchase Of Capital Stock_{p}"] = -30e6
        row[f"Owner_Earnings_{p}"] = 100e6
    return pd.Series(row)


def test_asset_backing_and_recovery():
    b = dossier.asset_backing(_balance_row(), 100.0)
    assert b["ncav_ps"] == pytest.approx(1.8) and b["tangible_ps"] == pytest.approx(4.0)
    assert b["recovery_ps"] == pytest.approx(round(dossier.NCAV_RECOVERY * 1.8, 4))
    bank = dossier.asset_backing(pd.Series({**_balance_row(), "Business_Model": "bank"}), 100.0)
    assert bank["recovery_ps"] == pytest.approx(dossier.TANGIBLE_RECOVERY * 4.0)


def test_book_check_anchors():
    # the bank of Dec 14, 2026 ($m): book 21,940, going concern 17,740, if closed 5,500, 11,357 m shares
    a = dossier.book_check_anchors({"NAV_Low": 5500.0, "NAV_Base": 17740.0, "Book": 21940.0}, 11357.0)
    assert a["bear_ps"] == pytest.approx(round((17740 - 4200) / 11357, 4))
    assert a["recovery_ps"] == pytest.approx(round(5500 / 11357, 4))
    floored = dossier.book_check_anchors({"NAV_Low": 80.0, "NAV_Base": 100.0, "Book": 150.0}, 1.0)
    assert floored["bear_ps"] == pytest.approx(80.0)  # never below 'if closed'
    above = dossier.book_check_anchors({"NAV_Low": 90.0, "NAV_Base": 120.0, "Book": 100.0}, 1.0)
    assert above["bear_ps"] == pytest.approx(100.0)  # going concern above book: the bear starts at book
    assert dossier.book_check_anchors(None, 1.0)["bear_ps"] != dossier.book_check_anchors(None, 1.0)["bear_ps"]


def test_earnings_quality_block_price_free():
    text = "\n".join(dossier.earnings_quality_block(_balance_row(), 100.0))
    assert "Material charges in 4 of 5 years" in text
    assert "Buybacks without a falling count" in text and "Pension" in text
    for s in ("987654", "123456"):
        assert s not in text


def test_the_statements_are_the_same_whatever_the_price(tmp_path):
    # Moved from the pipeline's value prompt (Dec 13, 2026): the dossier is now the only reader of these statements.
    sys.path.insert(0, str(SKILL.parents[2] / "tests"))
    from conftest import make_raw

    from fq.metrics import calculate_metrics
    from fq.settings import Settings

    cfg = Settings(data_dir=tmp_path / "data", output_dir=tmp_path / "output")
    raw = make_raw(cfg)
    other = raw.copy()
    for col in ("currentPrice", "marketCap"):
        other[col] = other[col] * 3
    other["dividendYield"] = 9.0
    texts = []
    for frame in (raw, other):
        row = calculate_metrics(frame, cfg).iloc[0].copy()
        for col, v in (("Value_Score", 91.0), ("Rank", 3.0), ("trailingPE", 13.3)):
            row[col] = v if frame is raw else v * 2
        texts.append(dossier.statements_block(row))
    assert texts[0] == texts[1] and "Behind the earnings" in texts[0]
    for word in ("Value_Score", "Cheapest", "Rank"):
        assert word not in texts[0]


def test_outside_view_subtracts_us_inflation_for_real_base_rates():
    uni = _universe()
    uni["Inflation_US_Mean"] = 0.04
    row = pd.Series({"Ticker": "T3", "industry": "Widgets", "sector": "Industrials", "Rank_Group": "ranked",
                     "Quality_Score": 61.0, "Quality_Rank": 4, "Pct_ROIC_Norm": 70.0, "ROIC_Norm": 12.0,
                     "Per_Share_Compounding": 10.0, "Inflation_US_Mean": 0.04})  # fmt: skip
    lines, p90 = dossier.outside_view_block(row, uni)
    expected_p90 = pd.Series(range(30), dtype=float).quantile(0.9) - 4.0
    assert p90 == pytest.approx(expected_p90)
    assert "| Per-share growth used by Quality, %/yr (real, R²-shrunk) | 6.0 |" in "\n".join(lines)


def test_anonymous_sheet_includes_owner_trend_smoothness_and_equity_spread():
    uni = _universe()
    row = pd.Series({"Ticker": "HKCN", "country": "Hong Kong", "financialCurrency": "CNY", "industry": "Widgets",
                     "sector": "Industrials", "Rank_Group": "ranked", "Business_Model": "operating",
                     "Quality_Score": 80.0, "ROIC_Norm": 18.0, "Owner_Trend": 4.2, "Owner_Smoothness": 0.81,
                     "Ordinary Shares Number_TTM": 100e6, "Owner_Earnings_TTM": 50e6})  # fmt: skip
    sheet = dossier.anonymous_sheet(row, "C1234567", uni)
    eq_spread, where = reveal.country_spread(row)
    assert where == "China"
    assert f"Country equity spread over the US (China): {eq_spread:.2f}%" in sheet
    assert "Owner earnings per share, real trend" in sheet and "+4.2%/yr" in sheet
    assert "smoothness (R², 1 = smooth): 0.81" in sheet
