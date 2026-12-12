"""screen.py on a synthetic universe (no real data, no network): the blind output carries tickers only; NAV/Price
is read in percent; `asset_heavy` keeps the operating gates; the NAV arm needs book growth and is capped."""

from __future__ import annotations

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
    assert (res["Lens_Hint"] == "nav").sum() == 3 and (res["Lens_Hint"] == "earnings").sum() == 2


def test_cash_cow_route(root):
    flat = {"Revenue_Per_Share_CAGR": 2.0, "Per_Share_Compounding": 1.0}  # no growth to speak of
    _write(root, [
        _op("COW", EPV_Per_Share_Yield=15.0, Owner_Trend=0.2, Owner_Smoothness=0.7, **flat),
        _op("NOT_CHEAP", EPV_Per_Share_Yield=10.0, Owner_Trend=0.2, Owner_Smoothness=0.7, **flat),
        _op("SHRINKS", EPV_Per_Share_Yield=15.0, Owner_Trend=-0.5, Owner_Smoothness=0.7, **flat),
        _op("LUMPY", EPV_Per_Share_Yield=15.0, Owner_Trend=0.2, Owner_Smoothness=0.2, **flat),
        _op("GROWER"),
    ])  # fmt: skip
    res = screen.score_universe("benchmark", max_per_country=0, max_per_industry=0)
    assert dict(zip(res["Ticker"], res["Route"], strict=True)) == {"COW": "cash_cow", "GROWER": "growth"}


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
