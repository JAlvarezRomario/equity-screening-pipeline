"""history.py on a temporary analyses folder: valid JSON from non-finite IRRs, refresh on each ticker's own set,
the split flag on a flip. No network, no real data."""

import json
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import history  # noqa: E402


@pytest.fixture
def tmp_history(tmp_path, monkeypatch):
    analyses = tmp_path / "output" / "analyses"
    work = analyses / ".work"
    work.mkdir(parents=True)
    monkeypatch.setattr(history, "ROOT", tmp_path)
    monkeypatch.setattr(history, "ANALYSES", analyses)
    monkeypatch.setattr(history, "WORK", work)
    for name in ("HISTORY_JSON", "HISTORY_CSV", "SUMMARY_MD", "OUTPERFORM_MD"):
        monkeypatch.setattr(history, name, analyses / getattr(history, name).name)
    return work


def _reveal(work: Path, t: str, verdict: str, set_name: str, base=12.0, split=False) -> None:
    (work / f"{t}_appraisal.json").write_text(json.dumps({"ticker": t, "set": set_name, "written_at": "2026-12-10"}))
    rev = {"ticker": t, "set": set_name, "verdict": verdict, "company_irr": {"base": base, "bear": 7.0},
           "sp500_irr": {"base": 6.96}, "p_edge": 0.6, "price_usd": 10.0, "max_buy_price_usd": 12.0,
           "price_to_max": 0.83, "target_irr": 10.96, "bear_floor_irr": 5.96, "split_suspected": split}  # fmt: skip
    (work / f"{t}_reveal.json").write_text(json.dumps(rev))  # json writes inf as Infinity, as old reveals did


def test_sync_writes_valid_json_for_infinite_irr(tmp_history):
    _reveal(tmp_history, "AAA", "OUTPERFORM CANDIDATE", "benchmark", base=float("inf"))
    rows = history.sync()
    assert rows[0]["base_irr"] is None and rows[0]["diff_vs_sp"] is None
    json.loads(history.HISTORY_JSON.read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(c))
    assert "n/a" in history.SUMMARY_MD.read_text(encoding="utf-8")


def test_refresh_uses_each_tickers_set_and_flags_split(tmp_history, monkeypatch):
    _reveal(tmp_history, "AAA", "WATCH", "portfolio")
    _reveal(tmp_history, "BBB", "OUTPERFORM CANDIDATE", "benchmark")
    _reveal(tmp_history, "CCC", "REJECT", "benchmark")
    calls = []

    def fake_run(cmd, **kw):
        t, set_name = cmd[2], cmd[cmd.index("--set") + 1]
        calls.append((t, set_name))
        if t == "AAA":  # the price fell by three quarters: a split, read as a bargain
            _reveal(tmp_history, "AAA", "OUTPERFORM CANDIDATE", set_name, split=True)
        return type("P", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(history.subprocess, "run", fake_run)
    flips = history.refresh(set())
    assert sorted(calls) == [("AAA", "portfolio"), ("BBB", "benchmark")]  # never the REJECT
    assert flips == [("AAA", "WATCH", "OUTPERFORM CANDIDATE", True)]
    assert "split suspected" in history.SUMMARY_MD.read_text(encoding="utf-8")
