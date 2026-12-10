"""Verify that screen.py's default output obeys the price-blind information firewall."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / ".claude" / "skills" / "screen-outperform" / "scripts" / "screen.py"

TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,14}$")


def test_default_output_is_tickers_only() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--top", "10", "--seed", "42"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert 1 <= len(lines) <= 10
    for ln in lines:
        assert TICKER_RE.match(ln), f"Non-ticker content leaked into blind output: {ln!r}"
        assert "$" not in ln and "%" not in ln and " " not in ln


def test_line_mode_is_tickers_only() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--top", "5", "--seed", "7", "--line"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    tokens = lines[0].split()
    assert 1 <= len(tokens) <= 5
    for tok in tokens:
        assert TICKER_RE.match(tok), f"Non-ticker token leaked: {tok!r}"
