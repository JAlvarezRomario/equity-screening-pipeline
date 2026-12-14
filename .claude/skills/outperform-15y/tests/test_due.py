"""The re-appraisal policy (Dec 13, 2026): the appraised period survives price refreshes, and `due` flags only an
OUTPERFORM CANDIDATE or a near WATCH, on a newer annual report, a missing one, or another method version. No network."""

import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import history  # noqa: E402
import reveal  # noqa: E402


def test_anchor_new_appraisal_takes_today():
    assert reveal.appraised_anchor(None, "a", "2026-09-30") == "2026-09-30"
    changed = {"appraisal_sha256": "old", "appraised_anchor_end": "2025-12-31"}
    assert reveal.appraised_anchor(changed, "new", "2026-09-30") == "2026-09-30"


def test_anchor_kept_through_refresh():
    prev = {"appraisal_sha256": "a", "appraised_anchor_end": "2026-06-30", "path": {"anchor_end": "2026-09-30"}}
    assert reveal.appraised_anchor(prev, "a", "2027-03-31") == "2026-06-30"
    legacy = {"appraisal_sha256": "a", "path": {"anchor_end": "2026-09-30"}}
    assert reveal.appraised_anchor(legacy, "a", "2027-03-31") == "2026-09-30"


def _rev(verdict="OUTPERFORM CANDIDATE", ratio=0.9, anchor="2026-09-30", version="v1"):
    return {"verdict": verdict, "price_to_max": ratio, "appraised_anchor_end": anchor, "method_version": version}


def test_new_report_flags_candidate():
    assert history.due_reasons(_rev(), "2026-12-31", today="2027-03-01", version="v1") == ["new-report"]
    assert history.due_reasons(_rev(), "2025-12-31", today="2027-03-01", version="v1") == []


def test_watch_only_when_near():
    near, far = _rev("WATCH", 1.4), _rev("WATCH", 1.6)
    assert history.due_reasons(near, "2026-12-31", today="2027-03-01") == ["new-report"]
    assert history.due_reasons(far, "2026-12-31", today="2027-03-01") == []
    assert history.due_reasons(_rev("REJECT", None), "2026-12-31", today="2027-03-01", version="v2") == []


def test_overdue_and_method():
    assert history.due_reasons(_rev(), "2025-12-31", today="2028-01-15", version="v1") == ["overdue"]
    assert history.due_reasons(_rev(), "2025-12-31", today="2027-01-15", version="v2") == ["method"]
