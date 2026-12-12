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


def test_refresh_regate_reveals_only_old_year10_rejects(tmp_history, monkeypatch):
    gates = {"OLD": {"forensic": "pass", "business": "pass", "year10": "fail"},
             "BIZ": {"forensic": "pass", "business": "fail", "year10": "fail"},
             "NEW": {"forensic": "pass", "business": "pass", "year10": "fail"}}  # fmt: skip
    for t, g in gates.items():
        _reveal(tmp_history, t, "REJECT", "benchmark")
        when = "2026-12-11T10:00:00Z" if t == "NEW" else "2026-12-10T12:00:00Z"
        (tmp_history / f"{t}_appraisal.json").write_text(json.dumps({"ticker": t, "written_at": when, "gates": g}))
    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd[2], "--regate" in cmd))
        return type("P", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(history.subprocess, "run", fake_run)
    history.refresh(set())
    assert calls == []  # without --regate, REJECTs are never refreshed
    history.refresh(set(), regate=True)
    assert calls == [("OLD", True)]


def test_outperform_md_fills_ten_with_nearest_watch_and_links_each_thesis(tmp_history):
    import pandas as pd

    data_dir = history.ROOT / "data"
    data_dir.mkdir(parents=True)
    pd.DataFrame([{"Ticker": "W_HI", "Moat": 3.5, "Management": 4.0}]).to_parquet(
        data_dir / "grades.parquet", index=False
    )

    def _write_case(t: str, verdict: str, p_edge: float, price: float = 10.0) -> None:
        (tmp_history / f"{t}_appraisal.json").write_text(
            json.dumps(
                {
                    "ticker": t,
                    "set": "benchmark",
                    "written_at": "2026-12-11",
                    "thesis": f"{t} business model summary.",
                    "risks": [f"{t} main risk one", f"{t} main risk two"],
                }
            ),
            encoding="utf-8",
        )
        (tmp_history / f"{t}_reveal.json").write_text(
            json.dumps(
                {
                    "ticker": t,
                    "set": "benchmark",
                    "verdict": verdict,
                    "company_irr": {"base": 12.5, "bear": 5.5},
                    "sp500_irr": {"base": 6.96},
                    "p_edge": p_edge,
                    "price_usd": price,
                    "max_buy_price_usd": 9.5,
                    "price_to_max": 1.05,
                    "target_irr": 10.96,
                    "bear_floor_irr": 6.0,
                }
            ),
            encoding="utf-8",
        )

    _write_case("OC", "OUTPERFORM CANDIDATE", 0.55, price=9.0)
    _write_case("W_HI", "WATCH", 0.62, price=11.0)
    _write_case("W_LO", "WATCH", 0.50, price=10.0)  # lower P, but nearer its maximum buy price
    _write_case("REJ", "REJECT", 0.70)
    for i in range(10):
        _write_case(f"W_FAR{i}", "WATCH", 0.40, price=20.0 + i)

    history.sync()
    md = history.OUTPERFORM_MD.read_text(encoding="utf-8")
    table = md.split("## Theses")[0]
    assert table.index("[OC](#oc)") < table.index("[W_LO](#w_lo)") < table.index("[W_HI](#w_hi)")
    assert "REJ" not in md
    assert "W_FAR6" in md and "W_FAR7" not in md  # ten in all: 1 candidate + 9 WATCH
    assert "\n### W_HI\n" in md and "<a " not in md
    assert "OC business model summary." in table  # the one-sentence summary
    assert "3.50/5" in md and "4/5" in md
    assert "W_HI business model summary." in md
    assert "W_HI main risk one" in md
