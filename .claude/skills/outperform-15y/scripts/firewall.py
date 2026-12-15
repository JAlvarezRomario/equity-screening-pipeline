"""The screen -> appraise firewall (Dec 15, 2026).

`screen-outperform`'s `--explain` prints price-aware figures (owner yield, Value score, the prior) for the tickers it
picks. An appraisal of those names soon after would not be blind, and until now only a prose rule stopped it. So
`screen.py --explain` records each ticker it explained here, and `dossier.py` (step 1 of every appraisal and
re-appraisal) refuses a ticker explained within the last `HOURS`, unless the user explicitly asks for `--force`.

Standard library only; nothing happens on import.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

HOURS = 24


def path() -> Path:
    """`output/analyses/.work/explained.json` under the project root (`FQ_SKILL_ROOT` when set, as tests do)."""
    root = Path(os.environ.get("FQ_SKILL_ROOT") or Path(__file__).resolve().parents[4])
    return root / "output" / "analyses" / ".work" / "explained.json"


def _load() -> dict[str, str]:
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def record(tickers, now: datetime | None = None) -> None:
    """Record that `tickers` were explained at `now` (the latest time per ticker is kept)."""
    stamp = (now or datetime.now()).isoformat(timespec="seconds")
    data = _load()
    for t in tickers:
        data[str(t).strip().upper()] = stamp
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")


def blocked(tickers, hours: float = HOURS, now: datetime | None = None) -> dict[str, datetime]:
    """The asked tickers explained within the last `hours`, with when. A missing or corrupt file blocks nothing."""
    now = now or datetime.now()
    data = _load()
    out = {}
    for t in tickers:
        key = str(t).strip().upper()
        try:
            when = datetime.fromisoformat(str(data[key]))
        except (KeyError, ValueError):
            continue
        if now - when < timedelta(hours=hours):
            out[key] = when
    return out


def refuse(tickers, force: bool = False, now: datetime | None = None) -> None:
    """Exit with a message when any ticker was explained within the window, unless `force`."""
    hits = blocked(tickers, now=now)
    if not hits or force:
        return
    lines = [
        f"- {t}: explained {when:%Y-%m-%d %H:%M}, blocked until {when + timedelta(hours=HOURS):%Y-%m-%d %H:%M}"
        for t, when in sorted(hits.items())
    ]
    sys.exit(
        "Refused: screen.py --explain showed price-aware figures for these tickers, so an appraisal now would not be "
        "blind (screen-outperform's firewall rule):\n" + "\n".join(lines) + "\n"
        "Wait for the block to end. Pass --force only when the user explicitly asks for it."
    )
