"""The screen -> appraise firewall: tickers shown by screen.py --explain are refused by dossier.py for 24 h."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import firewall  # noqa: E402

T0 = datetime(2026, 12, 15, 10, 0)


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("FQ_SKILL_ROOT", str(tmp_path))
    return tmp_path


def test_blocked_within_the_window_only():
    firewall.record(["abc.hk", "XYZ"], now=T0)
    assert set(firewall.blocked(["ABC.HK", "XYZ", "OTHER"], now=T0 + timedelta(hours=23))) == {"ABC.HK", "XYZ"}
    assert firewall.blocked(["ABC.HK"], now=T0 + timedelta(hours=24)) == {}


def test_latest_time_wins():
    firewall.record(["ABC"], now=T0)
    firewall.record(["ABC"], now=T0 + timedelta(hours=20))
    assert firewall.blocked(["ABC"], now=T0 + timedelta(hours=30)) == {"ABC": T0 + timedelta(hours=20)}


def test_missing_or_corrupt_file_blocks_nothing(root):
    assert firewall.blocked(["ABC"], now=T0) == {}
    p = firewall.path()
    p.parent.mkdir(parents=True)
    p.write_text("not json", encoding="utf-8")
    assert firewall.blocked(["ABC"], now=T0) == {}
    p.write_text(json.dumps({"ABC": "not a date"}), encoding="utf-8")
    assert firewall.blocked(["ABC"], now=T0) == {}


def test_refuse_exits_naming_the_ticker_unless_forced():
    firewall.record(["ABC"], now=T0)
    with pytest.raises(SystemExit) as exc:
        firewall.refuse(["ABC", "DEF"], now=T0 + timedelta(hours=1))
    assert "ABC" in str(exc.value) and "DEF" not in str(exc.value)
    firewall.refuse(["ABC"], force=True, now=T0 + timedelta(hours=1))
    firewall.refuse(["DEF"], now=T0 + timedelta(hours=1))
