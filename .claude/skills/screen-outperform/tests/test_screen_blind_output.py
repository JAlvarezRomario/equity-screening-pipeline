"""screen.py on a synthetic universe (no real data, no network): the blind output carries tickers only; NAV/Price
is read in percent; `asset_heavy` keeps the operating gates; the NAV arm needs book growth and is capped; the return
identity, the grade rule and the failed-check penalty; `--calibrate` prints aggregates only."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SCRIPT = SCRIPTS / "screen.py"
sys.path.insert(0, str(SCRIPTS))
import screen  # noqa: E402

TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,14}$")


def _op(t: str, **over) -> dict:
    """An operating company that passes every gate."""
    row = {"Ticker": t, "shortName": t, "country": "Testland", "sector": "S", "industry": f"I{t}",
           "Business_Model": "operating", "Quality_Score": 80.0, "Value_Score": 90.0, "Rank": 1,
           "EPV_Per_Share_Yield": 12.0, "Owner_Yield": 10.0, "Effective_NAV_to_Price": 30.0, "NAV_to_Price": 30.0,
           "Dividend_Yield": 2.0, "Excess_Cash": 1e7, "Effective_MarketCap": 1e9, "ROIC_Norm": 20.0,
           "ROIC_Trend": 1.0, "Per_Share_Compounding": 12.0, "Revenue_Per_Share_CAGR": 12.0,
           "Owner_Earnings_Compounding": 10.0, "Owner_Smoothness": 0.6, "Owner_Trend": 0.5,
           "Share_Reduction_Rate": 1.0, "NAV_Compounding": 10.0, "Book_Per_Share_Compounding": 8.0,
           "Excess_Inflation_10Y": 0.0, "Peak_Margin_Ratio": 1.0, "Beneish_M": -2.5, "FCF_Conversion": 0.9,
           "NetDebt_to_EBIT": 1.0, "Data_Suspect": False, "Accounting_Flag": False, "Cyclical": False,
           "Peak_Margin": False, "Distress": False}  # fmt: skip
    row.update(over)
    return row


def _bank(t: str, nav_pct: float, book_g: float = 9.0) -> dict:
    return _op(t, Business_Model="bank", Effective_NAV_to_Price=nav_pct, NAV_to_Price=nav_pct,
               Book_Per_Share_Compounding=book_g, EPV_Per_Share_Yield=float("nan"), ROIC_Norm=float("nan"))  # fmt: skip


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(screen, "ROOT", tmp_path)
    monkeypatch.setattr(screen, "ANALYSES_DIR", tmp_path / "output" / "analyses")
    return tmp_path


def _write(root: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_parquet(root / "data" / "ranked_benchmark.parquet")


def _picked(**kw) -> set[str]:
    res = screen.score_universe("benchmark", max_per_country=0, max_per_industry=0, **kw)
    return set(res["Ticker"]) if not res.empty else set()


def test_nav_to_price_is_read_in_percent(root):
    _write(root, [_bank("CHEAP", 120.0), _bank("DEAR", 2.0), _bank("FAIR", 90.0)])
    assert _picked(max_nav_share=1.0) == {"CHEAP", "FAIR"}  # 1.2x and 0.9x NAV/price pass; 0.02x (50x book) fails


def test_nav_arm_needs_ex_dividend_book_growth(root):
    _write(root, [_bank("GROWS", 120.0, book_g=9.0), _bank("STALLS", 120.0, book_g=3.0)])
    assert _picked(max_nav_share=1.0) == {"GROWS"}


def test_asset_heavy_keeps_operating_gates(root):
    _write(root, [
        _op("AH_OK", Business_Model="asset_heavy", EPV_Per_Share_Yield=2.0, Effective_NAV_to_Price=110.0),
        _op("AH_DEBT", Business_Model="asset_heavy", Effective_NAV_to_Price=110.0, NetDebt_to_EBIT=8.0),
        _op("AH_DEAR", Business_Model="asset_heavy", EPV_Per_Share_Yield=2.0, Effective_NAV_to_Price=40.0),
    ])  # fmt: skip
    assert _picked() == {"AH_OK"}  # cheap on NAV passes; heavy debt fails like any operating company


def test_nav_share_cap(root):
    _write(root, [*[_bank(f"B{i}", 130.0) for i in range(8)], *[_op(f"O{i}") for i in range(2)]])
    res = screen.score_universe("benchmark", top=10, max_per_country=0, max_per_industry=0)
    assert (res["Lens_Hint"] == "nav").sum() == 5 and (res["Lens_Hint"] == "earnings").sum() == 2


def test_return_identity(root):
    # US inflation 3%: owner earnings per share at 3.5% nominal is +0.5% real
    flat = {"Revenue_Per_Share_CAGR": 3.0, "Per_Share_Compounding": 3.5, "Inflation_US_Mean": 0.03}
    steady = {"Owner_Trend": 0.2, "Owner_Smoothness": 0.7}
    _write(root, [
        _op("STEADY", EPV_Per_Share_Yield=9.0, **flat, **steady),  # 9 + 0.5 >= 8, steady
        _op("THIN", EPV_Per_Share_Yield=8.2, Per_Share_Compounding=1.8, Revenue_Per_Share_CAGR=1.8,
            Inflation_US_Mean=0.03, **steady),  # -1.2% real: 8.2 - 1.2 < 8
        _op("SHRINKS", EPV_Per_Share_Yield=15.0, Per_Share_Compounding=-1.0, Inflation_US_Mean=0.03, **steady),
        _op("FALLING", EPV_Per_Share_Yield=15.0, **flat, Owner_Trend=-0.5, Owner_Smoothness=0.7),
        _op("LUMPY", EPV_Per_Share_Yield=15.0, **flat, Owner_Trend=0.2, Owner_Smoothness=0.2),
        _op("DEAR", EPV_Per_Share_Yield=6.0),  # grows, but below the 8% yield floor
        _op("GROWER"),  # 12% nominal: lumpiness does not matter at real growth >= 3
    ])  # fmt: skip
    res = screen.score_universe("benchmark", max_per_country=0, max_per_industry=0)
    assert dict(zip(res["Ticker"], res["Route"], strict=True)) == {"STEADY": "steady", "GROWER": "growth"}


def test_grade_rule(root):
    _write(root, [_op("ONE_AT_3", Moat=3.0), _op("LOW", Moat=2.75), _op("BOTH_3", Moat=3.0), _op("UNGRADED")])
    pd.DataFrame({"Ticker": ["ONE_AT_3", "LOW", "BOTH_3"], "Moat": [3.0, 2.75, 3.0],
                  "Management": [3.5, 4.0, 3.0]}).to_parquet(root / "data" / "grades.parquet")  # fmt: skip
    assert _picked() == {"ONE_AT_3", "UNGRADED"}  # average 3.25 with none below 3.0
    assert _picked(graded_only=True) == {"ONE_AT_3"}


def test_failed_check_costs_points(root):
    _write(root, [_op("FAILED"), _op("PASSED"), _op("UNCHECKED")])
    pd.DataFrame({"Ticker": ["FAILED", "PASSED"], "Kind": ["earnings", "earnings"],
                  "Pass": [False, True]}).to_parquet(root / "data" / "checks.parquet")  # fmt: skip
    prior = screen.score_universe("benchmark", max_per_country=0, max_per_industry=0).set_index("Ticker")["Prior_Score"]
    assert prior["UNCHECKED"] - prior["FAILED"] == pytest.approx(100 * screen.FAILED_CHECK_PENALTY)
    assert prior["PASSED"] > prior["UNCHECKED"]


def test_owner_alignment_is_a_soft_bonus(root):
    _write(root, [_op("OWNED", heldPercentInsiders=0.30), _op("WIDE", heldPercentInsiders=0.02),
                  _op("CONTROLLED", heldPercentInsiders=0.85), _op("GLITCH", heldPercentInsiders=1.15),
                  _op("UNKNOWN")])  # fmt: skip
    res = screen.score_universe("benchmark", max_per_country=0, max_per_industry=0).set_index("Ticker")
    prior = res["Prior_Score"]
    assert prior.idxmax() == "OWNED" and prior["OWNED"] - prior["WIDE"] == pytest.approx(5.0)
    assert prior["CONTROLLED"] == prior["WIDE"] == prior["GLITCH"] == prior["UNKNOWN"]  # no bonus, no gate
    assert screen._owner_bonus(pd.DataFrame({"heldPercentInsiders": [0.15]}))[0] == pytest.approx(0.025)


def test_owner_bonus_skips_nav_models(root):
    _write(root, [{**_bank("STATE", 120.0), "heldPercentInsiders": 0.58}, _bank("WIDE", 120.0)])
    res = screen.score_universe("benchmark", max_per_country=0, max_per_industry=0, max_nav_share=1.0)
    prior = res.set_index("Ticker")["Prior_Score"]
    assert prior["STATE"] == prior["WIDE"]  # a state or parent block in a bank is control, not alignment


def _run(root: Path, *args: str) -> list[str]:
    env = {**os.environ, "FQ_SKILL_ROOT": str(root)}
    proc = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=root, capture_output=True, text=True,
                          check=True, env=env)  # fmt: skip
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def test_default_output_is_tickers_only(root):
    _write(root, [_op(f"T{i}") for i in range(12)])
    lines = _run(root, "--top", "10", "--seed", "42", "--max-per-country", "0")
    assert len(lines) == 10
    for ln in lines:
        assert TICKER_RE.match(ln), f"Non-ticker content leaked into blind output: {ln!r}"
        assert "$" not in ln and "%" not in ln and " " not in ln


def test_line_mode_is_tickers_only(root):
    _write(root, [_op(f"T{i}") for i in range(8)])
    lines = _run(root, "--top", "5", "--seed", "7", "--line", "--max-per-country", "0")
    assert len(lines) == 1
    tokens = lines[0].split()
    assert len(tokens) == 5 and all(TICKER_RE.match(t) for t in tokens)


def test_calibrate_prints_aggregates_only(root):
    tickers = [f"T{i}" for i in range(10)]
    _write(root, [_op(t, EPV_Per_Share_Yield=8.0 + i) for i, t in enumerate(tickers)])
    hist = root / "output" / "analyses"
    hist.mkdir(parents=True)
    rows = [{"ticker": t, "set": "benchmark", "verdict": "WATCH" if i % 3 else "REJECT", "diff_vs_sp": float(i),
             "p_edge_shrunk_pct": 10.0 + i, "price_to_max": 1.2} for i, t in enumerate(tickers)]  # fmt: skip
    (hist / "history.json").write_text(json.dumps(rows), encoding="utf-8")
    out = "\n".join(_run(root, "--calibrate"))
    assert "Spearman prior vs diff_vs_sp" in out and "left to appraise: 0" in out
    assert not any(re.search(rf"\b{t}\b", out) for t in tickers)  # no ticker beside a score


def test_client_cash_uses_operating_gates(root):
    # client_cash (payroll/clearing/payments) is an operating model, not NAV
    _write(root, [_op("PAY", Business_Model="client_cash", Effective_NAV_to_Price=20.0, NAV_to_Price=20.0)])
    res = screen.score_universe("benchmark", max_per_country=0, max_per_industry=0)
    assert list(res["Ticker"]) == ["PAY"] and list(res["Lens_Hint"]) == ["earnings"]


def test_country_grouping_and_spread_in_screen(root):
    # China + Hong Kong share one country cap via spread_country; high spread raises the return-identity bar
    rows = [
        _op("CN1", country="China", financialCurrency="CNY", EPV_Per_Share_Yield=14.0),
        _op("HK1", country="Hong Kong", financialCurrency="CNY", EPV_Per_Share_Yield=13.5),
        _op("HK2", country="Hong Kong", financialCurrency="HKD", EPV_Per_Share_Yield=13.0),
        _op("US1", country="United States", financialCurrency="USD", EPV_Per_Share_Yield=12.0),
        # Brazil has high equity spread (~5%+): 8.5% yield + 0% real growth fails 8 + spread
        _op("BR_THIN", country="Brazil", financialCurrency="BRL", EPV_Per_Share_Yield=8.5,
            Per_Share_Compounding=3.0, Revenue_Per_Share_CAGR=3.0, Inflation_US_Mean=0.03),
    ]
    _write(root, rows)
    res = screen.score_universe("benchmark", max_per_country=2, max_per_industry=0)
    picked = set(res["Ticker"])
    assert "BR_THIN" not in picked
    assert "US1" in picked
    assert len(picked & {"CN1", "HK1", "HK2"}) == 2  # China/HK grouped under cap=2


def test_explain_records_tickers_for_the_firewall(root):
    # --explain shows price-aware figures, so it records its tickers; dossier.py refuses them for 24 h
    _write(root, [_op(f"T{i}") for i in range(4)])
    explained = root / "output" / "analyses" / ".work" / "explained.json"
    _run(root, "--top", "3", "--max-per-country", "0")
    assert not explained.exists()  # the blind list records nothing
    _run(root, "--top", "3", "--max-per-country", "0", "--explain")
    assert len(json.loads(explained.read_text(encoding="utf-8"))) == 3
