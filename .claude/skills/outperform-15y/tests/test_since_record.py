"""Since the record (Dec 14, 2026): the report clock flags a period whose report has probably been published without
reaching the pipeline or Yahoo; a new appraisal must say what was reported and done since its record, with testable
watch signals; `due` asks the same of every active candidate between reports. No network."""

import sys
from pathlib import Path

import pandas as pd
import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import clock  # noqa: E402
import history  # noqa: E402
import returns  # noqa: E402

HALF = {"PeriodEnd_TTM": "2026-03-31", "PeriodEnd_Y0": "2026-03-31"}
QUARTERS = {"PeriodEnd_TTM": "2026-06-30", "PeriodEnd_Q0": "2026-06-30", "PeriodEnd_Q1": "2026-03-31"}


def test_cadence():
    assert clock.cadence_months(QUARTERS) == 3
    assert clock.cadence_months(HALF) == 6
    assert clock.cadence_months({"PeriodEnd_Q0": "2026-06-30", "PeriodEnd_Q1": "2025-12-31"}) == 6


def test_half_year_reporter_flagged_after_the_lag():
    latest = clock.latest_held(HALF)
    assert latest == pd.Timestamp("2026-03-31")
    # Sep 30 + 45 days = Nov 14
    assert pd.isna(clock.probably_out(latest, 6, today="2026-11-13"))
    assert clock.probably_out(latest, 6, today="2026-11-14") == pd.Timestamp("2026-09-30")
    assert clock.probably_out(latest, 6, today="2026-12-13") == pd.Timestamp("2026-09-30")


def test_quarterly_reporter_and_several_periods():
    latest = clock.latest_held(QUARTERS)
    assert clock.probably_out(latest, 3, today="2026-11-14") == pd.Timestamp("2026-09-30")
    assert clock.probably_out(latest, 3, today="2027-02-14") == pd.Timestamp("2026-12-31")
    assert pd.isna(clock.probably_out(latest, 3, today="2026-08-01"))


def test_live_quarter_moves_the_record():
    assert clock.latest_held(HALF, live_quarter="2026-09-30") == pd.Timestamp("2026-09-30")
    assert pd.isna(clock.probably_out(pd.NaT, 6, today="2026-12-13"))


def _app(**extra):
    case = {"g1_5": 3, "g6_10": 3, "g11_15": 2, "payout": 0.5, "exit_multiple": 12}
    app = {"ticker": "T", "written_at": "2026-12-14T10:00", "fx_drift_pct": 0, "wht_pct": 0, "us_inflation_pct": 2.7,
           "oe_ps0_usd": 1.0, "cases": {"bear": dict(case), "base": dict(case), "bull": dict(case)},
           "gates": {"forensic": "pass", "business": "pass", "year10": "pass"}}  # fmt: skip
    app.update(extra)
    return app


SINCE = {"latest_period": "2026-09-30", "source": "interim announcement", "results": "profit -40%",
         "dividend_declared": "no interim", "capital_actions": "none found", "effect": "start cut 15%"}  # fmt: skip
SIGNALS = ["operating margin below 18% two years running: deterioration", "dividend skipped: deterioration"]


def test_validate_new_requires_since_record_and_testable_signals():
    locked = _app()
    assert returns.validate(locked) == []  # a locked appraisal keeps re-revealing
    bad = returns.validate_new(locked)
    assert any("since_record missing" in b for b in bad)
    assert any("watch_signals missing" in b for b in bad)
    assert returns.validate_new(_app(since_record=SINCE, watch_signals=SIGNALS)) == []


def test_validate_new_refuses_vague_or_partial():
    vague = _app(since_record=SINCE, watch_signals=["Operating margin (near 21%)", "Dividend payout"])
    bad = returns.validate_new(vague)
    assert sum("not testable" in b for b in bad) == 2
    partial = _app(since_record={**SINCE, "capital_actions": " ", "latest_period": "H1"}, watch_signals=SIGNALS)
    bad = returns.validate_new(partial)
    assert "since_record: capital_actions empty" in bad
    assert any("latest_period must be a date" in b for b in bad)


def _rev(verdict="OUTPERFORM CANDIDATE", anchor="2026-03-31"):
    return {"verdict": verdict, "price_to_max": 0.9, "appraised_anchor_end": anchor, "method_version": "v1"}


def test_due_since_record_and_interim():
    app = _app(written_at="2026-12-13T10:00")
    kw = {"today": "2026-12-14", "version": "v1", "held": HALF}
    assert history.due_reasons(_rev(), "2026-03-31", app=app, **kw) == ["since-record", "interim"]
    # a WATCH gets since-record only at its re-appraisal; the interim check still applies
    assert history.due_reasons(_rev("WATCH"), "2026-03-31", app=app, **kw) == ["interim"]
    # an appraisal that read the half-year is not due
    fresh = _app(since_record=SINCE, watch_signals=SIGNALS)
    assert history.due_reasons(_rev(), "2026-03-31", app=fresh, **kw) == []
    # without the appraisal (older callers) nothing new is raised
    assert history.due_reasons(_rev(), "2026-03-31", today="2026-12-14", version="v1") == []


def test_check_clears_since_record_and_the_period(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "CHECKS_JSON", tmp_path / "interim_checks.json")
    app = _app(written_at="2026-12-13T10:00")
    history.record_check("t", "2026-09-30", "half-year read; margin 19%, interim dividend paid", today="2026-12-14",
                         source="HKEXnews, interim results Nov 26, 2026", dividend_period="2026-09-30")  # fmt: skip
    checks = history.load_checks()["T"]
    assert history.due_reasons(_rev(), "2026-03-31", today="2026-12-14", version="v1", app=app, held=HALF,
                               checks=checks) == []  # fmt: skip
    # the next half (Mar 31, 2027) comes due after its lag
    assert history.due_reasons(_rev(), "2026-03-31", today="2027-05-16", version="v1", app=app, held=HALF,
                               checks=checks) == ["interim"]  # fmt: skip
    with pytest.raises(ValueError):
        history.record_check("t", "2026-09-30", "  ", source="x")
    with pytest.raises(ValueError):  # no source
        history.record_check("t", "2026-09-30", "read")


def test_absence_never_clears(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "CHECKS_JSON", tmp_path / "interim_checks.json")
    app = _app(written_at="2026-12-13T10:00")
    e = history.record_check("t", "2026-03-31", "searched TDnet and IR; half-year to Sep 30 not found",
                             today="2026-12-14", source="TDnet search, Dec 14, 2026", not_found=True)  # fmt: skip
    assert e["status"] == "not-found"
    checks = history.load_checks()["T"]
    # since-record counts as done (the search was made), but the half-year due stays open
    assert history.due_reasons(_rev(), "2026-03-31", today="2026-12-14", version="v1", app=app, held=HALF,
                               checks=checks) == ["interim"]  # fmt: skip


def test_stale_dividend_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "CHECKS_JSON", tmp_path / "interim_checks.json")
    with pytest.raises(ValueError, match="older than the results read"):
        history.record_check("t", "2026-09-30", "Q3 read", source="Saudi Exchange", dividend_period="2025-12-31")
    e = history.record_check("t", "2026-09-30", "Q3 read; annual payer", source="Saudi Exchange",
                             dividend_period="2025-12-31", no_dividend_since=True)  # fmt: skip
    assert e["dividend_period"] == "2025-12-31" and e["status"] == "read"


def test_tax_residence_overrides_hq(tmp_path, monkeypatch):
    path = tmp_path / "incorporation.txt"
    path.write_text("# header\n3998.HK   Cayman Islands; tax: China  # source\n2161.HK   Cayman Islands  # x\n",
                    encoding="utf-8")  # fmt: skip
    monkeypatch.setattr(history, "INCORPORATION", path)
    assert history._load_incorporation() == {"3998.HK": "Cayman Islands", "2161.HK": "Cayman Islands"}
    assert history._load_tax_residence() == {"3998.HK": "China"}
