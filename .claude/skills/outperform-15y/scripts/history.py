"""Persistent history tracker and price-only refresher for `outperform-15y`.

Commands (run from project root):
    uv run python .claude/skills/outperform-15y/scripts/history.py sync
        Rebuild output/analyses/history.json, history.csv and summary.md from all *_reveal.json files.

    uv run python .claude/skills/outperform-15y/scripts/history.py refresh [--exclude T1 T2 ...]
        Re-run reveal.py (live price refresh ONLY — never edits locked appraisals) for all prior
        OUTPERFORM CANDIDATE and WATCH tickers, then sync history files and report any verdict flips.
        With --regate, also re-reveal (with reveal.py --regate) each REJECT whose only failed written gate is a Year-10
        fail written before the durability gate: that gate is recomputed from the same locked figures.

    uv run python .claude/skills/outperform-15y/scripts/history.py report --batch T1 T2 ...
        Print the combined ranked markdown table: all tickers from the new batch PLUS all prior
        OUTPERFORM CANDIDATEs (and any prior WATCH promoted to OUTPERFORM CANDIDATE on live price).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
ANALYSES = ROOT / "output" / "analyses"
WORK = ANALYSES / ".work"
HISTORY_JSON = ANALYSES / "history.json"
HISTORY_CSV = ANALYSES / "history.csv"
SUMMARY_MD = ANALYSES / "summary.md"
OUTPERFORM_MD = ANALYSES / "outperform_candidates.md"
REVEAL_SCRIPT = Path(__file__).resolve().parent / "reveal.py"


def _load_names() -> dict[str, str]:
    """Ticker -> short name from every ranked set on disk (benchmark last, so it wins)."""
    names: dict[str, str] = {}
    for set_name in ("test", "portfolio", "custom", "benchmark"):
        path = ROOT / "data" / f"ranked_{set_name}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["Ticker", "shortName"]).drop_duplicates("Ticker", keep="last")
        names.update(zip(df["Ticker"], df["shortName"].fillna(""), strict=True))
    return names


def _load_grades() -> dict[str, tuple[float | None, float | None]]:
    """Ticker -> (Moat, Management) grades from data/grades.parquet."""
    path = ROOT / "data" / "grades.parquet"
    if not path.exists():
        return {}
    df = pd.read_parquet(path, columns=["Ticker", "Moat", "Management"]).drop_duplicates("Ticker", keep="last")
    return {
        str(t): (_fin(m), _fin(g))
        for t, m, g in zip(df["Ticker"], df["Moat"], df["Management"], strict=True)
    }


def _load_summaries() -> dict[str, str]:
    """Ticker -> Yahoo longBusinessSummary fallback from data/raw.parquet."""
    path = ROOT / "data" / "raw.parquet"
    if not path.exists():
        return {}
    try:
        df = pd.read_parquet(path, columns=["Ticker", "longBusinessSummary"]).drop_duplicates("Ticker", keep="last")
    except (OSError, ValueError, KeyError):
        return {}
    return {str(t): str(s).strip() for t, s in zip(df["Ticker"], df["longBusinessSummary"].fillna(""), strict=True) if str(s).strip()}


def _fmt_grade(v: float | None) -> str:
    return "ungraded" if v is None else f"{v:.2f}/5".replace(".00/", "/")


def _fin(v) -> float | None:
    """A finite float, or None for a missing or non-finite number (JSON has no Infinity or NaN)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _r2(v) -> float | None:
    f = _fin(v)
    return None if f is None else round(f, 2)


def _appraisal(t: str) -> dict:
    path = WORK / f"{t}_appraisal.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        return {}


def _latest_memo(ticker: str) -> str:
    matches = sorted(ANALYSES.glob(f"*_{ticker}.md"))
    return matches[-1].name if matches else ""


def _load_existing_history() -> dict[str, dict]:
    if not HISTORY_JSON.exists():
        return {}
    try:
        rows = json.loads(HISTORY_JSON.read_text(encoding="utf-8"))
        return {r["ticker"]: r for r in rows if isinstance(r, dict) and "ticker" in r}
    except (TypeError, ValueError):
        return {}


def sync() -> list[dict]:
    existing = _load_existing_history()
    names = _load_names()
    rows: list[dict] = []

    for rev_path in sorted(WORK.glob("*_reveal.json")):
        try:
            rev = json.loads(rev_path.read_text(encoding="utf-8"))
        except (TypeError, ValueError):
            continue
        t = rev.get("ticker")
        if not t:
            continue
        app = _appraisal(t)
        written_at = str(app.get("written_at") or "")

        co = rev.get("company_irr") or {}
        sp = rev.get("sp500_irr") or {}
        base_irr, bear_irr, sp_base = _r2(co.get("base")), _r2(co.get("bear")), _r2(sp.get("base"))
        diff = _r2(base_irr - sp_base) if base_irr is not None and sp_base is not None else None
        p_edge = _r2(rev.get("p_edge"))
        prev = existing.get(t, {})
        orig_verdict = prev.get("original_verdict") or rev.get("original_verdict") or rev.get("verdict")
        analysed_at = prev.get("analysed_at") or written_at[:10] or str(rev.get("revealed_at") or "")[:10]
        pending_list = rev.get("pending") or []
        pending_str = "; ".join(pending_list) if isinstance(pending_list, list) and pending_list else "none"

        rows.append({
            "ticker": t,
            "name": names.get(t, prev.get("name", t)),
            "analysed_at": analysed_at,
            "price_updated_at": str(rev.get("price_at") or "")[:10],
            "revealed_at": str(rev.get("revealed_at") or ""),
            "verdict": rev.get("verdict"),
            "original_verdict": orig_verdict,
            "primary_lens": rev.get("primary_lens"),
            "set": rev.get("set") or app.get("set") or "benchmark",
            "base_irr": base_irr,
            "sp500_base_irr": sp_base,
            "diff_vs_sp": diff,
            "bear_irr": bear_irr,
            "target_irr": _r2(rev.get("target_irr")),
            "bear_floor_irr": _r2(rev.get("bear_floor_irr")),
            "p_edge_pct": round(p_edge * 100.0, 1) if p_edge is not None else None,
            "price_usd": _fin(rev.get("price_usd")),
            "max_buy_price_usd": _fin(rev.get("max_buy_price_usd")),
            "price_to_max": _r2(rev.get("price_to_max")),
            "split_suspected": bool(rev.get("split_suspected")),
            "edited_after_reveal": bool(rev.get("edited_after_reveal")),
            "regated": bool(rev.get("regated")),
            "pending": pending_str,
            "memo_file": _latest_memo(t),
            "appraisal_sha256": rev.get("appraisal_sha256"),
        })

    # Sort by p_edge_pct desc, then base_irr desc
    rows.sort(
        key=lambda r: (
            r["p_edge_pct"] if r["p_edge_pct"] is not None else -1.0,
            r["base_irr"] if r["base_irr"] is not None else -999.0,
        ),
        reverse=True,
    )

    ANALYSES.mkdir(parents=True, exist_ok=True)
    HISTORY_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(HISTORY_CSV, index=False)
    _write_summary_md(rows)
    _write_outperform_md(rows)
    return rows


def _fmt_price(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"${v:,.4g}"


def _fmt_table(rows: list[dict], tag_map: dict[str, str] | None = None) -> str:
    hdr = "| Ticker | Company | Status | Verdict | Base IRR | Bar | Diff vs S&P | Bear IRR | P(≥bar) | Price / Max Buy | Pending | Memo |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [hdr, sep]
    for r in rows:
        tag = (tag_map or {}).get(r["ticker"], r.get("analysed_at", ""))
        pm = f"{_fmt_price(r['price_usd'])} / {_fmt_price(r['max_buy_price_usd'])}"
        if r["price_to_max"] is not None:
            pm += f" ({r['price_to_max']:.2f}x)"
        memo = r["memo_file"] or "—"
        lines.append(
            f"| {r['ticker']} | {r['name']} | {tag} | {r['verdict']}{_flags(r)} | {_pct(r['base_irr'])} "
            f"| {_pct(r.get('target_irr'))} | {_pct(r['diff_vs_sp'], '+.2f', '')} | {_pct(r['bear_irr'])} "
            f"| {_pct(r['p_edge_pct'], '.0f')} | {pm} | {r['pending']} | {memo} |"
        )
    return "\n".join(lines)


def _pct(v, spec: str = ".2f", unit: str = "%") -> str:
    return "n/a" if v is None else f"{v:{spec}}{unit}"


def _flags(r: dict) -> str:
    """Warnings shown beside the verdict: a suspected split since the appraisal, an appraisal edited after its reveal,
    a Year-10 gate recomputed under today's rule (`--regate`)."""
    out = []
    if r.get("split_suspected"):
        out.append("split suspected, check")
    if r.get("edited_after_reveal"):
        out.append("edited after reveal")
    if r.get("regated"):
        out.append("re-gated")
    return f" ({'; '.join(out)})" if out else ""


def _write_summary_md(rows: list[dict]) -> None:
    oc = [r for r in rows if r["verdict"] == "OUTPERFORM CANDIDATE"]
    watch = [r for r in rows if r["verdict"] == "WATCH"]
    rej = [r for r in rows if r["verdict"] == "REJECT"]
    parts = [
        "# outperform-15y Persistent History Summary",
        f"\nTotal analysed: **{len(rows)}** — **{len(oc)} OUTPERFORM CANDIDATE**, **{len(watch)} WATCH**, **{len(rej)} REJECT**.\n",
        "## OUTPERFORM CANDIDATEs (live-priced)",
        _fmt_table(oc) if oc else "_None currently._",
        "\n## WATCH list (live-priced)",
        _fmt_table(watch) if watch else "_None currently._",
        "\n## REJECT archive (not price-refreshed)",
        _fmt_table(rej) if rej else "_None._",
        "",
    ]
    SUMMARY_MD.write_text("\n".join(parts), encoding="utf-8")


def _fmt_candidate_table(rows: list[dict], grades: dict[str, tuple[float | None, float | None]]) -> str:
    hdr = "| Ticker | Company | Verdict | Moat | Mgmt | Base IRR | Bar | Diff vs S&P | Bear IRR | P(≥bar) | Price / Max Buy | Pending | Memo |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [hdr, sep]
    for r in rows:
        moat, mgmt = grades.get(r["ticker"], (None, None))
        pm = f"{_fmt_price(r['price_usd'])} / {_fmt_price(r['max_buy_price_usd'])}"
        if r["price_to_max"] is not None:
            pm += f" ({r['price_to_max']:.2f}x)"
        memo = r["memo_file"] or "—"
        lines.append(
            f"| {r['ticker']} | {r['name']} | {r['verdict']}{_flags(r)} | {_fmt_grade(moat)} | {_fmt_grade(mgmt)} "
            f"| {_pct(r['base_irr'])} | {_pct(r.get('target_irr'))} | {_pct(r['diff_vs_sp'], '+.2f', '')} "
            f"| {_pct(r['bear_irr'])} | {_pct(r['p_edge_pct'], '.0f')} | {pm} | {r['pending']} | {memo} |"
        )
    return "\n".join(lines)


def _format_candidate_card(
    r: dict,
    grades: dict[str, tuple[float | None, float | None]],
    summaries: dict[str, str],
) -> list[str]:
    t = r["ticker"]
    app = _appraisal(t)
    rev_path = WORK / f"{t}_reveal.json"
    rev = json.loads(rev_path.read_text(encoding="utf-8")) if rev_path.exists() else {}

    moat, mgmt = grades.get(t, (None, None))
    thesis = str(app.get("thesis") or "").strip()
    summary = summaries.get(t, "")
    business_model = thesis or summary
    lens_notes = str(app.get("lens_notes") or "").strip()
    gate_notes = app.get("gate_notes") or {}
    risks = app.get("risks") or []
    why_math = str(rev.get("why") or "").strip()
    memo = r["memo_file"] or f"{t}_memo.md"

    ratio = f" ({r['price_to_max']:.2f}x)" if r["price_to_max"] is not None else ""
    out = [
        f"### {r['name']} (`{t}`) — {r['verdict']}{_flags(r)}",
        f"- **Moat & Management grades:** Moat **{_fmt_grade(moat)}** · Management **{_fmt_grade(mgmt)}**",
        (
            f"- **Returns & Valuation (as of {r['price_updated_at']}):** "
            f"Base IRR **{_pct(r['base_irr'])}** (bar {_pct(r.get('target_irr'))}; "
            f"{_pct(r['diff_vs_sp'], '+.2f', '')} pts/yr vs S&P {_pct(r['sp500_base_irr'])}), "
            f"Bear IRR **{_pct(r['bear_irr'])}** (floor {_pct(r.get('bear_floor_irr'))}), "
            f"P(≥bar) **{_pct(r['p_edge_pct'], '.0f')}**. "
            f"Price **{_fmt_price(r['price_usd'])}** vs Max Buy **{_fmt_price(r['max_buy_price_usd'])}**{ratio}."
        ),
    ]
    if why_math:
        label = "Why it clears the bar" if r["verdict"] == "OUTPERFORM CANDIDATE" else "Why it is on WATCH"
        out.append(f"- **{label}:** {why_math}.")
    if business_model:
        out.append(f"- **Business model & thesis:** {business_model}")
    if lens_notes:
        out.append(f"- **Lens & anchor (`{r['primary_lens']}`):** {lens_notes}")
    for g in ("forensic", "business", "year10"):
        note = gate_notes.get(g)
        if note:
            out.append(f"- **Gate ({g}):** {note}")
    if risks:
        out.append("- **Main risks:**")
        for item in risks:
            out.append(f"  - {item}")
    out.append(f"- **Pending:** {r['pending']}")
    out.append(f"- **Full memo:** [{memo}]({memo})\n")
    return out


def _write_outperform_md(rows: list[dict]) -> None:
    """Write output/analyses/outperform_candidates.md with every OUTPERFORM CANDIDATE and high-probability WATCH (>50%)."""
    grades = _load_grades()
    summaries = _load_summaries()
    oc = [r for r in rows if r["verdict"] == "OUTPERFORM CANDIDATE"]
    watch_hi = [
        r for r in rows
        if r["verdict"] == "WATCH" and (r.get("p_edge_pct") is not None and r["p_edge_pct"] > 50.0)
    ]

    parts = [
        "# outperform-15y: Outperform Candidates & High-Probability WATCH (>50%)",
        "\nActive **`OUTPERFORM CANDIDATE`s** (all gates pass, Base IRR ≥ bar `max(S&P base + 4, 10%) + country spread`, "
        f"Bear IRR ≥ floor `max(S&P bear, 4%) + spread`): **{len(oc)}**. "
        f"High-probability **`WATCH`** (`P(≥bar) > 50%`): **{len(watch_hi)}** (out of {len(rows)} analysed).\n",
        "## 1. `OUTPERFORM CANDIDATE`",
    ]
    if oc:
        parts.append(_fmt_candidate_table(oc, grades))
        parts.append("")
        for r in oc:
            parts.extend(_format_candidate_card(r, grades, summaries))
    else:
        parts.append("_No companies currently pass the bar._\n")

    parts.append("## 2. High-Probability `WATCH` (`P(≥bar) > 50%`)")
    if watch_hi:
        parts.append(_fmt_candidate_table(watch_hi, grades))
        parts.append("")
        for r in watch_hi:
            parts.extend(_format_candidate_card(r, grades, summaries))
    else:
        parts.append("_No WATCH companies currently exceed 50% probability._\n")

    OUTPERFORM_MD.write_text("\n".join(parts), encoding="utf-8")


def _regate_target(t: str) -> bool:
    """A REJECT that only a Year-10 fail written under the old rule holds back (`reveal.regatable`)."""
    import reveal  # same folder

    app = _appraisal(t)
    if not app.get("gates"):
        return False
    failed = [g for g, v in app["gates"].items() if v == "fail"]
    return failed == ["year10"] and reveal.regatable(app)


def refresh(exclude: set[str], set_name: str | None = None, regate: bool = False) -> list[tuple[str, str, str, bool]]:
    """Re-reveal prior OUTPERFORM CANDIDATE and WATCH tickers at today's price, each on its own set (`set_name`
    overrides). With `regate`, also the REJECTs held back only by a Year-10 fail written under the old rule, re-revealed
    with `reveal.py --regate`. Returns the verdict flips as (ticker, before, after, split suspected): a flip on a
    suspected split is not a promotion until the per-share figures are checked."""
    rows = sync()
    targets = [
        r for r in rows
        if r["ticker"] not in exclude
        and (r["verdict"] in ("OUTPERFORM CANDIDATE", "WATCH")
             or (regate and r["verdict"].startswith("REJECT") and _regate_target(r["ticker"])))
    ]  # fmt: skip
    before = {r["ticker"]: r["verdict"] for r in targets}

    for r in targets:
        t = r["ticker"]
        extra = ["--regate"] if regate and _regate_target(t) else []
        proc = subprocess.run(
            [sys.executable, str(REVEAL_SCRIPT), t, "--set", set_name or r.get("set") or "benchmark", *extra],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"WARN: refresh failed for {t}: {proc.stderr.strip()}", file=sys.stderr)

    after = {r["ticker"]: r for r in sync()}
    flips = []
    for t, old_v in before.items():
        new = after.get(t, {})
        new_v = new.get("verdict", old_v)
        if new_v != old_v:
            flips.append((t, old_v, new_v, bool(new.get("split_suspected"))))
    return flips


def main() -> None:
    ap = argparse.ArgumentParser(description="Persistent history & price-only refresh for outperform-15y.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sync", help="Rebuild history.json, history.csv, summary.md from .work/*_reveal.json")

    p_ref = sub.add_parser("refresh", help="Price-only refresh of prior OUTPERFORM CANDIDATE and WATCH tickers")
    p_ref.add_argument("--exclude", nargs="*", default=[], help="Tickers to skip (e.g. just-analysed new batch)")
    p_ref.add_argument("--set", default=None, help="Override every ticker's own set (default: each appraisal's set)")
    p_ref.add_argument("--regate", action="store_true",
                       help="Also re-reveal REJECTs held back only by a Year-10 fail written under the old 1.5x rule")  # fmt: skip

    p_rep = sub.add_parser("report", help="Print combined table: new batch + prior OUTPERFORM CANDIDATEs")
    p_rep.add_argument("--batch", nargs="+", required=True, help="Tickers in the newly analysed batch")

    args = ap.parse_args()
    if args.cmd == "sync":
        rows = sync()
        oc = sum(1 for r in rows if r["verdict"] == "OUTPERFORM CANDIDATE")
        w = sum(1 for r in rows if r["verdict"] == "WATCH")
        rj = sum(1 for r in rows if r["verdict"] == "REJECT")
        print(f"Synced {len(rows)} tickers -> {HISTORY_JSON} ({oc} OUTPERFORM CANDIDATE, {w} WATCH, {rj} REJECT)")
    elif args.cmd == "refresh":
        flips = refresh(set(args.exclude), set_name=args.set, regate=args.regate)
        print(f"Refreshed prior OUTPERFORM CANDIDATE + WATCH tickers. Verdict flips: {len(flips)}")
        for t, old_v, new_v, split in flips:
            note = " (SPLIT SUSPECTED: live price far from the stored one; check per-share figures before acting)"
            print(f"  FLIP: {t}: {old_v} -> {new_v}{note if split else ''}")
    elif args.cmd == "report":
        rows = sync()
        batch_set = set(args.batch)
        selected = []
        tags: dict[str, str] = {}
        for r in rows:
            t = r["ticker"]
            if t in batch_set:
                selected.append(r)
                tags[t] = "NEW"
            elif r["verdict"] == "OUTPERFORM CANDIDATE":
                selected.append(r)
                tags[t] = "PRIOR OC" if r["original_verdict"] == "OUTPERFORM CANDIDATE" else "PROMOTED (was WATCH)"
        print(_fmt_table(selected, tags))


if __name__ == "__main__":
    main()
