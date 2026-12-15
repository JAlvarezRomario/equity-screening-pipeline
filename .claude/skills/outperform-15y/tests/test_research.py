"""The research trigger: who qualifies, the budget across runs, the cost read back. No network, no model call."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import research  # noqa: E402


def test_cost_since_reads_the_pipeline_files(tmp_path):
    pd.DataFrame({"Ticker": ["A", "A", "B"], "Graded_At": ["2026-12-01", "2026-12-12 10:00", "2026-12-12 10:00"],
                  "Cost_USD": [0.5, 0.3, 9.0]}).to_parquet(tmp_path / "grades.parquet")  # fmt: skip
    pd.DataFrame({"Ticker": ["A"], "Kind": ["earnings"], "Checked_At": ["2026-12-12 11:00"],
                  "Cost_USD": [0.2]}).to_parquet(tmp_path / "checks.parquet")  # fmt: skip
    got = research.cost_since("A", pd.Timestamp("2026-12-12"), tmp_path)
    assert got == pytest.approx(0.5)  # the old grade and the other ticker are not counted


def test_budget_is_kept_across_runs(tmp_path, monkeypatch):
    path = tmp_path / "b.json"
    b = research.load_budget(path)
    assert b["cap_usd"] == pytest.approx(research.BUDGET_EUR * b["eur_usd"], rel=1e-3)
    b["runs"] = [{"ticker": "A", "spent_usd": 1.0}, {"ticker": "B", "spent_usd": 0.5}]
    research.save_budget(b, path)
    again = research.load_budget(path)
    assert research.spent(again) == pytest.approx(1.5) and again["eur_usd"] == b["eur_usd"]


def test_run_refuses_when_spent_or_not_eligible(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "BUDGET_FILE", tmp_path / "b.json")
    monkeypatch.setattr(research, "load_budget", lambda path=None: {"cap_usd": 3.0, "eur_usd": 1.0, "budget_eur": 3,
                                                                    "runs": [{"spent_usd": 2.95}]})  # fmt: skip
    monkeypatch.setattr(
        research, "plan", lambda t, s: {"ok": True, "book": False, "pending": ["x"], "verdict": "WATCH"}
    )
    out = research.run("A", "benchmark")
    assert not out["ran"] and "budget spent" in out["why"]
    monkeypatch.setattr(research, "plan", lambda t, s: {"ok": False, "why": "verdict REJECT"})
    assert research.run("A", "benchmark")["why"] == "verdict REJECT"


def test_plan_needs_an_eligible_reveal(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "WORK", tmp_path)
    assert "no reveal" in research.plan("A", "benchmark")["why"]
    old = {"verdict": "WATCH", "first_reveal": {"revealed_at": "2026-12-01T10:00:00", "exact": False}}
    (tmp_path / "A_reveal.json").write_text(json.dumps(old), encoding="utf-8")
    assert "not a new name" in research.plan("A", "benchmark")["why"]
    now = pd.Timestamp.now().isoformat()
    new = {"verdict": "REJECT", "first_reveal": {"revealed_at": now, "exact": True}}
    (tmp_path / "A_reveal.json").write_text(json.dumps(new), encoding="utf-8")
    assert "REJECT" in research.plan("A", "benchmark")["why"]


def test_old_candidate_qualifies_old_watch_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "WORK", tmp_path)
    first = {"revealed_at": "2026-11-01T10:00:00", "exact": True}
    (tmp_path / "A_reveal.json").write_text(json.dumps({"verdict": "WATCH", "first_reveal": first}), encoding="utf-8")
    assert "not a new name" in research.plan("A", "benchmark")["why"]
    oc = {"verdict": "OUTPERFORM CANDIDATE", "first_reveal": first}
    (tmp_path / "A_reveal.json").write_text(json.dumps(oc), encoding="utf-8")
    monkeypatch.setattr(research.dossier, "findings", lambda t: (None, None))
    monkeypatch.setattr(research.dossier, "load_rows", lambda ts, s: pd.DataFrame())
    assert "not in data/ranked_" in research.plan("A", "benchmark")["why"]  # past the age test
