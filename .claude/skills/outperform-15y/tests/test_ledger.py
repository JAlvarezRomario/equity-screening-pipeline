"""Accountability: the append-only ledger, the method version, the winner's-curse shrinkage. No network."""

import json
import math
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import ledger  # noqa: E402
import returns  # noqa: E402
import reveal  # noqa: E402


def _app() -> dict:
    case = {"g1_5": 5.0, "g6_10": 5.0, "g11_15": 5.0, "payout": 0.5, "exit_multiple": 12.0}
    return {"ticker": "X", "written_at": "2026-12-12", "oe_ps0_usd": 1.0, "fx_drift_pct": 0.0, "wht_pct": 0.0,
            "us_inflation_pct": 2.5, "cases": {k: dict(case) for k in returns.CASES},
            "gates": {"forensic": "pass", "business": "pass", "year10": "pass"}}  # fmt: skip


def test_ledger_only_appends(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append({"ticker": "A", "price_usd": 10.0, "verdict": "WATCH"}, path=path)
    first = path.read_text(encoding="utf-8")
    ledger.append({"ticker": "A", "price_usd": 12.0, "verdict": "OUTPERFORM CANDIDATE"}, "refresh", path)
    assert path.read_text(encoding="utf-8").startswith(first)
    rows = ledger.read(path)
    assert [r["price_usd"] for r in rows] == [10.0, 12.0] and rows[1]["source"] == "refresh"
    assert ledger.backfill(path) == 0  # never re-seeds a ledger that has lines


def test_first_reveal_survives_refreshes():
    first = ledger.first_reveal(None, {"price_usd": 10.0, "verdict": "WATCH"})
    assert first["exact"] and first["price_usd"] == 10.0
    later = ledger.first_reveal({"first_reveal": first, "price_usd": 12.0}, {"price_usd": 14.0})
    assert later == first
    legacy = ledger.first_reveal({"price_usd": 12.0, "verdict": "WATCH"}, {"price_usd": 14.0})
    assert legacy["price_usd"] == 12.0 and legacy["exact"] is False


def test_method_version_moves_with_the_bar(monkeypatch):
    v = ledger.method_version()
    assert len(v) == 12 and v == ledger.method_version()
    monkeypatch.setattr(reveal, "MARGIN", reveal.MARGIN + 1)
    assert ledger.method_version() != v


def test_shrink_pulls_toward_the_cohort():
    app = _app()
    base = returns.case_irr(app, "base", 10.0)
    out = ledger.shrink(app, 10.0, base, base - 3.0, 0.15, -2.0, 2.5)
    assert 0 < out["k"] <= ledger.MAX_SHRINK
    assert out["base_irr"] < base  # 3 points above the bar, the cohort's median 2 below: pulled down
    assert returns.case_irr(app, "base", out["price_equivalent"]) == pytest.approx(out["base_irr"], abs=1e-3)
    assert ledger.shrink(app, 10.0, base, base, math.nan, -2.0, 2.5) == {}


def test_shrunk_max_price_clears_the_bar_after_the_correction():
    app = _app()
    target, med, sdx = 10.0, ledger.COHORT["median_excess"], ledger.COHORT["sd_excess"]
    raw = returns.max_price(app, target, "base")
    p = ledger.shrunk_max_price(app, target, 0.1556, med, sdx)
    assert 0 < p < raw  # a negative cohort median asks for a margin over the bar
    k, _, shrunk = ledger._shrunk_base(app, p, returns.case_irr(app, "base", p), target, 0.1556, med, sdx)
    assert shrunk == pytest.approx(target, abs=0.01)
    # between the two prices the unshrunk base clears the bar but the shrunk one does not: a WATCH now
    mid = (p + raw) / 2
    assert returns.case_irr(app, "base", mid) > target
    assert ledger._shrunk_base(app, mid, returns.case_irr(app, "base", mid), target, 0.1556, med, sdx)[2] < target
    assert math.isnan(ledger.shrunk_max_price(app, target, math.nan, med, sdx))


def test_cohort_is_frozen():
    c = ledger.cohort()
    assert c["frozen_on"] == "2026-12-14" and c["sd_excess"] > 0
    c["median_excess"] = 99
    assert ledger.COHORT["median_excess"] != 99


def test_noise_splits_the_disagreement():
    logs = [0.03 * (i - 10) for i in range(21)]
    revs = [{"lenses": {"earnings": {"max_price_base_usd": 10.0 * math.exp(x)}},
             "pipeline_cross_check": {"ai_passes": [{"base_guarded": 10.0}, {"base_guarded": 10.0}]}}
            for x in logs]  # fmt: skip
    nz = ledger.measured_noise(revs)
    assert nz["sd_log_value_skill"] == pytest.approx(ledger._mad_sd(logs * 2) / math.sqrt(2))
    assert nz["n_pairs"] == 21 and nz["n_skill"] == 42


def test_the_shrinkage_reads_the_noise_frozen_with_the_ai_passes():
    assert ledger.noise()["sd_log_value_skill"] == pytest.approx(0.1556) and ledger.noise()["frozen_on"] == "2026-12-13"


def test_predicted_path_matches_growth():
    path = ledger.predicted_path(_app(), 10.0)
    assert path["base"][0] == pytest.approx(1.05) and path["base"][4] == pytest.approx(1.05**5)
    assert len(path["bear"]) == ledger.PATH_YEARS


def test_reveal_json_is_valid_without_nan(tmp_path):
    rev = {"ticker": "A", "shrunk": {"p_edge": math.nan}}
    ledger.append(reveal._finite(rev), path=tmp_path / "l.jsonl")
    assert json.loads((tmp_path / "l.jsonl").read_text(encoding="utf-8"))["p_edge_shrunk"] is None
