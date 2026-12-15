"""The cycle mix (Dec 15, 2026, after HCC): a cyclical starts at the 15-year mix of trough, normal and boom years at
today's capacity, and its bear at the P10 of 15-year averages. No network."""

import math
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import dossier  # noqa: E402
import returns  # noqa: E402

CYCLE = {"states_ps_usd": {"trough": 0.4, "normal": 3.0, "boom": 12.0},
         "years_in_15": {"trough": 3, "normal": 8, "boom": 4},
         "bear_years_in_15": {"trough": 5, "normal": 7, "boom": 3},
         "capacity_factor": 1.5, "capacity_source": "guidance 13m t against 8.7m t"}  # fmt: skip
SINCE = {"latest_period": "2026-09-30", "source": "Q3 release", "results": "volume +48%",
         "dividend_declared": "regular $0.08", "capital_actions": "none", "effect": "start on the mix"}  # fmt: skip
SIGNALS = ["sales volume below 14m t in 2027: analytical error"]


def _app(**extra):
    case = {"g1_5": 2, "g6_10": 1, "g11_15": 0, "payout": 0.4, "exit_multiple": 9}
    app = {"ticker": "NODOSSIER", "written_at": "2026-12-15", "fx_drift_pct": 0, "wht_pct": 0, "us_inflation_pct": 3,
           "oe_ps0_usd": 1.0, "cases": {k: dict(case) for k in returns.CASES}, "since_record": SINCE,
           "watch_signals": SIGNALS, "gates": {"forensic": "pass", "business": "pass", "year10": "pass"}}  # fmt: skip
    app.update(extra)
    return app


def test_cycle_level_arithmetic():
    assert returns.cycle_level(CYCLE) == pytest.approx((0.4 * 3 + 3 * 8 + 12 * 4) / 15 * 1.5)
    assert returns.cycle_level(CYCLE, "bear_years_in_15") == pytest.approx((0.4 * 5 + 3 * 7 + 12 * 3) / 15 * 1.5)


def test_validate_cycle_errors():
    assert returns.validate_cycle(CYCLE) == []
    bad = returns.validate_cycle({**CYCLE, "years_in_15": {"trough": 3, "normal": 8, "boom": 5}})
    assert any("years_in_15 must sum to 15" in b for b in bad)
    bad = returns.validate_cycle({**CYCLE, "states_ps_usd": {"trough": 4, "normal": 3, "boom": 12}})
    assert any("trough <= normal <= boom" in b for b in bad)
    bad = returns.validate_cycle({**CYCLE, "capacity_source": " "})
    assert any("capacity_source empty" in b for b in bad)
    assert returns.validate_cycle(None)


def test_cycle_required_from_notes_or_dossier(tmp_path):
    assert not returns.cycle_required(_app(), tmp_path)
    assert returns.cycle_required(_app(cycle_notes="coal cycle"), tmp_path)
    (tmp_path / "NODOSSIER_dossier.md").write_text('x\n "oe_ps0_usd_through_cycle": 6.01613,\n', encoding="utf-8")
    assert returns.cycle_required(_app(), tmp_path)
    (tmp_path / "NODOSSIER_dossier.md").write_text(' "oe_ps0_usd_through_cycle": null,\n', encoding="utf-8")
    assert not returns.cycle_required(_app(), tmp_path)


def test_validate_new_asks_for_the_block_and_accepts_it():
    bad = returns.validate_new(_app(cycle_notes="coal cycle"))
    assert any(b.startswith("cycle missing") for b in bad)
    assert returns.validate_new(_app(cycle_notes="coal cycle", cycle=CYCLE)) == []
    assert returns.validate_new(_app()) == []  # a non-cyclical needs no block
    assert returns.validate(_app(cycle_notes="old")) == []  # a locked appraisal keeps re-revealing


def test_warnings_on_starts_far_from_the_mix():
    base, bear = returns.cycle_level(CYCLE), returns.cycle_level(CYCLE, "bear_years_in_15")
    near = _app(oe_ps0_usd=base * 1.1, cycle=CYCLE)
    near["cases"]["bear"]["oe_ps0_usd"] = bear * 0.9
    assert returns.cycle_warnings(near) == []
    far = _app(oe_ps0_usd=base * 0.6, cycle=CYCLE)
    far["cases"]["bear"]["oe_ps0_usd"] = bear * 0.4
    w = returns.cycle_warnings(far)
    assert len(w) == 2 and w[0].startswith("start") and w[1].startswith("bear start")


def test_dossier_suggestion_tags_caps_and_shifts():
    # HCC's record: margins 48, 33, 17, 3.5, 14; owner earnings per share at today's count
    s = dossier.suggest_cycle([13.4, 10.5, 3.62, 0.393, 2.11], [48.1, 32.8, 16.7, 3.5, 13.9])
    assert s["states_ps_usd"]["boom"] == pytest.approx((13.4 + 10.5) / 2, abs=1e-3)
    assert s["states_ps_usd"]["trough"] == pytest.approx(0.393, abs=1e-3)
    assert s["states_ps_usd"]["normal"] == pytest.approx((3.62 + 2.11) / 2, abs=1e-3)
    assert s["years_in_15"] == {"trough": 3, "normal": 8, "boom": 4}  # 6 boom years capped at 4
    assert s["bear_years_in_15"] == {"trough": 5, "normal": 7, "boom": 3}
    assert returns.validate_cycle(s) == []
    assert dossier.suggest_cycle([1.0, math.nan], [10.0, 12.0]) is None


def test_dossier_suggestion_flat_record():
    s = dossier.suggest_cycle([1.0, 1.0, 1.0, 1.0], [10.0, 10.0, 10.0, 10.0])
    assert sum(s["years_in_15"].values()) == 15 and sum(s["bear_years_in_15"].values()) == 15
    assert returns.validate_cycle(s) == []
