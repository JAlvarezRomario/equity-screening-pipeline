"""The reveal's guards: the appraisal lock, the bar, the computed Year-10 gate, JSON without Infinity. No network."""

import json
import math
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import returns  # noqa: E402
import reveal  # noqa: E402


def _app(g: float, bear_g: float | None = None, written: str = "pass") -> dict:
    case = {"g1_5": g, "g6_10": g, "g11_15": g, "payout": 0.3, "exit_multiple": 12.0}
    cases = {k: dict(case) for k in returns.CASES}
    if bear_g is not None:
        cases["bear"].update(g1_5=bear_g, g6_10=bear_g)
    return {"ticker": "X", "written_at": "2026-12-11", "oe_ps0_usd": 1.0, "fx_drift_pct": 0.0, "wht_pct": 0.0,
            "us_inflation_pct": 2.5, "cases": cases,
            "gates": {"forensic": "pass", "business": "pass", "year10": written}}  # fmt: skip


def test_lock_first_reveal_records_hash():
    out = reveal.lock(None, "aaa", False)
    assert out["original_sha256"] == "aaa" and not out["edited_after_reveal"]


def test_lock_refresh_of_same_appraisal_keeps_original():
    prev = {"appraisal_sha256": "aaa", "verdict": "WATCH"}  # a reveal written before the lock existed
    out = reveal.lock(prev, "aaa", False)
    assert out == {"original_sha256": "aaa", "original_verdict": "WATCH", "edited_after_reveal": False}


def test_lock_refuses_changed_appraisal():
    with pytest.raises(SystemExit, match="changed after its reveal"):
        reveal.lock({"appraisal_sha256": "aaa", "verdict": "WATCH"}, "bbb", False)


def test_lock_reappraise_is_recorded_and_sticks():
    out = reveal.lock({"appraisal_sha256": "aaa", "verdict": "REJECT"}, "bbb", True)
    assert out["edited_after_reveal"] and out["original_sha256"] == "aaa" and out["original_verdict"] == "REJECT"
    later = {"appraisal_sha256": "bbb", "verdict": "WATCH", **out}  # a refresh of the new appraisal
    again = reveal.lock(later, "bbb", False)
    assert again["edited_after_reveal"] and again["original_sha256"] == "aaa"


def test_bar_floor_and_spread():
    assert reveal.bar(6.96, 4.08, 0.0) == pytest.approx((10.96, 4.08))  # the bear case against the index's bear case
    assert reveal.bar(3.0, 1.0, 0.0) == pytest.approx((10.0, 4.0))  # the absolute floors bind
    assert reveal.bar(6.96, 4.08, 2.5) == pytest.approx((13.46, 6.58))


def test_regate_only_old_written_fails():
    old = {**_app(4.0, bear_g=0.0, written="fail"), "written_at": "2026-12-10T12:00:00Z"}  # base 1.15x, bear 0.78x
    assert reveal.regatable(old)
    assert reveal.year10_checks(old, ["earnings"])[0] == "fail"  # without --regate the written fail stands
    assert reveal.year10_checks(old, ["earnings"], regate=True)[0] == "pass"
    new = {**old, "written_at": "2026-12-11T10:00:00Z"}  # written under the durability gate: its fail is judgement
    assert not reveal.regatable(new)
    assert reveal.year10_checks(new, ["earnings"], regate=True)[0] == "fail"


def test_regate_keeps_a_computed_fail():
    old = {**_app(0.0, written="fail"), "written_at": "2026-12-10"}  # flat in dollars: 0.78x real, a fail today too
    assert reveal.year10_checks(old, ["earnings"], regate=True)[0] == "fail"


def test_year10_computed_overrides_written_pass():
    gate, warns, detail = reveal.year10_checks(_app(0.0), ["earnings"])  # flat in dollars: 0.78x real
    assert gate == "fail" and warns and detail["earnings"]["status"] == "fail"


def test_year10_near_keeps_written_judgement():
    assert reveal.year10_checks(_app(2.0), ["earnings"])[0] == "pass"  # 0.95x: near, written pass stands
    assert reveal.year10_checks(_app(2.0, written="fail"), ["earnings"])[0] == "fail"


def test_year10_pass_needs_no_warning():
    gate, warns, _ = reveal.year10_checks(_app(4.0, bear_g=0.0), ["earnings"])  # base 1.15x, bear 0.78x
    assert gate == "pass" and not warns


def test_finite_json():
    out = reveal._finite({"a": math.inf, "b": [1.0, math.nan], "c": {"d": 2.5}, "e": "x"})
    assert json.loads(json.dumps(out, allow_nan=False)) == {"a": None, "b": [1.0, None], "c": {"d": 2.5}, "e": "x"}


def test_ai_passes_computes_guarded_fallback_when_csv_missing(tmp_path, monkeypatch):
    import pandas as pd

    from fq import intrinsic

    case = {"owner_earnings": 100.0, "growth_1_5": 6.0, "growth_6_10": 4.0, "growth_terminal": 2.0,
            "roic_1_5": 18.0, "roic_6_10": 15.0, "surplus_net": 50.0}  # fmt: skip
    payload = json.dumps({
        "marks": dict.fromkeys(intrinsic.MARKS, 1),
        "cases": {"low": case, "base": case, "high": case},
    })
    df = pd.DataFrame([{
        "Ticker": "AAA", "Shares_M": 10.0, "Fin_Rate": 1.0,
        "Low_1": 100.0, "Base_1": 120.0, "High_1": 150.0, "Rate_1": 8.0, "Data_1": payload,
        "Low_2": 90.0, "Base_2": 110.0, "High_2": 130.0, "Rate_2": 8.4, "Data_2": payload,
    }])
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    df.to_parquet(data_dir / "intrinsic.parquet", index=False)
    monkeypatch.setattr(reveal, "ROOT", tmp_path)

    row = pd.Series({
        "Ticker": "AAA", "Business_Model": "operating", "Cyclical": False, "NetDebt_to_EBIT": 0.0,
        "Ordinary Shares Number_TTM": 10e6, "Owner_Earnings_TTM": 100e6, "PeriodEnd_TTM": "2026-09-30",
    })
    grade = pd.Series({"Moat": 4.0, "Management": 4.0})
    res = reveal.ai_passes("AAA", cross={}, rate_now=1.0, price=100.0, row=row, grade=grade, checks={}, spread=0.0)
    assert len(res) == 2
    for p in res:
        assert p["guarded_source"] == "computed"
        assert not math.isnan(p["base_guarded"]) and p["base_guarded"] > 0
        assert p["oe_ps"] == pytest.approx(10.0)
        assert p["roic_1_5"] == pytest.approx(18.0) and p["roic_6_10"] == pytest.approx(15.0)
        assert p["surplus_ps"] == pytest.approx(2.5)  # 50% haircut on $5/sh surplus with mgmt >= 3.5
