"""The pipeline's missing research for a new WATCH or any current OUTPERFORM CANDIDATE, within the user's budget (Dec
12, 2026; older candidates admitted Dec 14, 2026, so none stands ungraded for want of a batch).

    uv run python .claude/skills/outperform-15y/scripts/research.py status
    uv run python .claude/skills/outperform-15y/scripts/research.py T1 T2 ... [--dry-run]

A ticker qualifies when its reveal's verdict is WATCH or OUTPERFORM CANDIDATE (a WATCH only when first revealed
within `NEW_DAYS`; a current OUTPERFORM CANDIDATE whatever its age) and the pipeline's research is
pending: the moat and management grade, or the earnings check (and the book check where the dossier asks for the NAV
lens). (The two AI value passes were removed from the pipeline on Dec 13, 2026.) For each, `fq research` makes what is missing or due, under a hard cap: what is
left of the budget, at most `PER_COMPANY_USD`. The budget is the user's (`BUDGET_EUR`, converted at the saved
exchange rate) and is kept across runs in `output/analyses/.work/llm_budget.json`; nothing runs once it is spent.
What each run cost is read back from the pipeline's own files (`Cost_USD` of the rows written since it began).
Afterwards the skill appraises the company again (SKILL.md, "Pending research").
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dossier  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "output" / "analyses" / ".work"
BUDGET_FILE = WORK / "llm_budget.json"
BUDGET_EUR = 22.0  # the user's budget: EUR 3 (Dec 12, 2026) + EUR 5 + EUR 4 + EUR 10 (Dec 13, 2026); raise it here, the spent record stays
PER_COMPANY_USD = 1.25  # a grade and two checks cost about $0.40-0.75 (Dec 13, 2026: C07.SI $0.34, TBCG.L $0.72)
ELIGIBLE = ("WATCH", "OUTPERFORM CANDIDATE")
NEW_DAYS = 7  # "new": first revealed (exactly, under the ledger) within this many days
COST_FILES = (("grades.parquet", "Graded_At"), ("checks.parquet", "Checked_At"))


def eur_usd() -> float:
    """USD per euro from the pipeline's saved rates; 1.0 (a smaller cap, never a larger one) when absent."""
    try:
        rate = json.loads((ROOT / "data" / "fx_rates.json").read_text(encoding="utf-8"))["rates"]["EUR"]
        return float(rate) if rate > 0 else 1.0
    except (OSError, ValueError, KeyError, TypeError):
        return 1.0


def load_budget(path: Path = BUDGET_FILE) -> dict:
    if path.exists():
        b = json.loads(path.read_text(encoding="utf-8"))
    else:
        b = {"runs": []}
    rate = b.get("eur_usd") or eur_usd()  # fixed at the first run, so the cap does not move with the rate
    return {**b, "budget_eur": BUDGET_EUR, "eur_usd": rate, "cap_usd": round(BUDGET_EUR * rate, 4)}


def spent(b: dict) -> float:
    return sum(r.get("spent_usd") or 0.0 for r in b.get("runs", []))


def save_budget(b: dict, path: Path = BUDGET_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(b, indent=1, default=str), encoding="utf-8")


def cost_since(ticker: str, since: pd.Timestamp, data: Path = ROOT / "data") -> float:
    """What the pipeline's files record as spent on `ticker` since `since` (grades and checks)."""
    total = 0.0
    for name, at in COST_FILES:
        path = data / name
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["Ticker", at, "Cost_USD"], filters=[("Ticker", "==", ticker)])
        when = pd.to_datetime(df[at], errors="coerce", format="mixed")
        when = when.dt.tz_localize(None) if getattr(when.dt, "tz", None) is not None else when
        total += float(pd.to_numeric(df.loc[when >= since, "Cost_USD"], errors="coerce").fillna(0).sum())
    return total


def plan(ticker: str, set_name: str) -> dict:
    """Whether `ticker` qualifies, and what it would ask for."""
    rev_path = WORK / f"{ticker}_reveal.json"
    if not rev_path.exists():
        return {
            "ok": False,
            "why": "no reveal yet: research is asked only for a revealed WATCH or OUTPERFORM CANDIDATE",
        }
    rev = json.loads(rev_path.read_text(encoding="utf-8"))
    first = rev.get("first_reveal") or {}
    at = pd.to_datetime(first.get("revealed_at"), errors="coerce")
    new = bool(first.get("exact")) and pd.notna(at) and (pd.Timestamp.now() - at).days <= NEW_DAYS
    if not new and rev.get("verdict") != "OUTPERFORM CANDIDATE":  # any current candidate qualifies (Dec 14, 2026)
        return {
            "ok": False,
            "why": f"not a new name (first revealed more than {NEW_DAYS} days ago, or before the ledger) "
            "and not a current OUTPERFORM CANDIDATE",
        }
    if rev.get("verdict") not in ELIGIBLE:
        return {"ok": False, "why": f"verdict {rev.get('verdict')}: research is only for {' or '.join(ELIGIBLE)}"}
    grade, checks = dossier.findings(ticker)
    rows = dossier.load_rows([ticker], set_name)
    if rows.empty:
        return {"ok": False, "why": f"not in data/ranked_{set_name}.parquet"}
    row = rows.iloc[0]
    app = json.loads((WORK / f"{ticker}_appraisal.json").read_text(encoding="utf-8"))
    book = bool(dossier.nav_lens_reasons(row, checks)) or app.get("primary_lens") in ("nav", "both")
    todo = dossier.pending(ticker, grade, checks, book)
    if not todo:
        return {"ok": False, "why": "nothing pending"}
    return {"ok": True, "book": book, "pending": todo, "verdict": rev.get("verdict")}


def run(ticker: str, set_name: str, dry_run: bool = False) -> dict:
    b = load_budget()
    left = b["cap_usd"] - spent(b)
    p = plan(ticker, set_name)
    if not p["ok"]:
        return {"ticker": ticker, "ran": False, "why": p["why"]}
    cap = round(min(left, PER_COMPANY_USD), 2)
    if cap < 0.2:
        return {"ticker": ticker, "ran": False, "why": f"budget spent (${spent(b):.2f} of ${b['cap_usd']:.2f})"}
    cmd = [sys.executable, "-c", "from fq.cli import app; app()", "research", "--tickers", ticker,
           "--max-usd", f"{cap:.2f}", *(["--book", ticker] if p["book"] else []), *(["--dry-run"] if dry_run else [])]  # fmt: skip
    start = pd.Timestamp.now()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    said = {}
    for line in reversed(proc.stdout.strip().splitlines()):
        try:
            said = json.loads(line)
            break
        except ValueError:
            continue
    cost = 0.0 if dry_run else max(cost_since(ticker, start), float(said.get("spent_usd") or 0.0))
    out = {"ticker": ticker, "ran": not dry_run, "at": datetime.now().isoformat(timespec="seconds"),
           "verdict": p["verdict"], "pending_before": p["pending"], "cap_usd": cap, "spent_usd": round(cost, 4),
           "made": {k: said.get(k) for k in ("grades", "checks")}, "estimate_usd": said.get("estimate_usd"),
           "returncode": proc.returncode}  # fmt: skip
    if proc.returncode != 0:
        out["error"] = proc.stderr.strip()[-600:]
    if not dry_run:
        b = load_budget()  # re-read: other sessions may have saved runs while this one was researching
        b["runs"] = [*b.get("runs", []), out]
        save_budget(b)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickers", nargs="+", help="tickers, or `status`")
    ap.add_argument("--set", default="benchmark", choices=["benchmark", "portfolio", "test", "custom"])
    ap.add_argument("--dry-run", action="store_true", help="Count what is due and estimate the cost; spend nothing.")
    a = ap.parse_args()
    b = load_budget()
    if a.tickers == ["status"]:
        print(f"Budget EUR {b['budget_eur']:g} = ${b['cap_usd']:.2f}; spent ${spent(b):.2f}; "
              f"left ${b['cap_usd'] - spent(b):.2f}")  # fmt: skip
        for r in b.get("runs", []):
            print(f"  {r['at']} {r['ticker']}: ${r['spent_usd']:.2f} made {r.get('made')}")
        return
    for t in [x.strip().upper() for x in a.tickers]:
        r = run(t, a.set, a.dry_run)
        if not r.get("ran") and "why" in r:
            print(f"{t}: not run ({r['why']})")
            continue
        made = r.get("made") or {}
        print(f"{t}: {'estimate' if a.dry_run else 'made'} {made}; est. ${r.get('estimate_usd') or 0:.2f}; "
              f"spent ${r['spent_usd']:.2f} of a ${r['cap_usd']:.2f} cap" + (f"; ERROR {r['error']}" if "error" in r else ""))  # fmt: skip
    b = load_budget()
    left = b["cap_usd"] - spent(b)
    print(f"Budget left: ${left:.2f} of ${b['cap_usd']:.2f} (EUR {b['budget_eur']:g})")


if __name__ == "__main__":
    main()
