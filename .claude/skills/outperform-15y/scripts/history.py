"""Persistent history tracker and price-only refresher for `outperform-15y`.

Commands (run from project root):
    uv run python .claude/skills/outperform-15y/scripts/history.py sync
        Rebuild output/analyses/history.json, history.csv and summary.md from all *_reveal.json files.

    uv run python .claude/skills/outperform-15y/scripts/history.py refresh [--exclude T1 T2 ...]
        Re-run reveal.py (live price refresh ONLY — never edits locked appraisals) for all prior
        OUTPERFORM CANDIDATE and WATCH tickers, then sync history files and report any verdict flips.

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
REVEAL_SCRIPT = Path(__file__).resolve().parent / "reveal.py"


def _load_names() -> dict[str, str]:
    path = ROOT / "data" / "ranked_benchmark.parquet"
    if not path.exists():
        return {}
    df = pd.read_parquet(path, columns=["Ticker", "shortName"]).drop_duplicates("Ticker", keep="last")
    return dict(zip(df["Ticker"], df["shortName"].fillna(""), strict=True))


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
        app_path = WORK / f"{t}_appraisal.json"
        written_at = ""
        if app_path.exists():
            try:
                app = json.loads(app_path.read_text(encoding="utf-8"))
                written_at = str(app.get("written_at") or "")
            except (TypeError, ValueError):
                pass

        co = rev.get("company_irr") or {}
        sp = rev.get("sp500_irr") or {}
        base_irr = co.get("base")
        bear_irr = co.get("bear")
        sp_base = sp.get("base")
        diff = (base_irr - sp_base) if (base_irr is not None and sp_base is not None) else None
        p_edge = rev.get("p_edge")
        prev = existing.get(t, {})
        orig_verdict = prev.get("original_verdict") or rev.get("verdict")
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
            "base_irr": round(float(base_irr), 2) if base_irr is not None and not math.isnan(base_irr) else None,
            "sp500_base_irr": round(float(sp_base), 2) if sp_base is not None and not math.isnan(sp_base) else None,
            "diff_vs_sp": round(float(diff), 2) if diff is not None and not math.isnan(diff) else None,
            "bear_irr": round(float(bear_irr), 2) if bear_irr is not None and not math.isnan(bear_irr) else None,
            "p_edge_pct": round(float(p_edge) * 100.0, 1) if p_edge is not None and not math.isnan(p_edge) else None,
            "price_usd": rev.get("price_usd"),
            "max_buy_price_usd": rev.get("max_buy_price_usd"),
            "price_to_max": round(float(rev["price_to_max"]), 2) if rev.get("price_to_max") is not None else None,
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
    return rows


def _fmt_price(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"${v:,.4g}"


def _fmt_table(rows: list[dict], tag_map: dict[str, str] | None = None) -> str:
    hdr = "| Ticker | Company | Status | Verdict | Base IRR | Diff vs S&P | Bear IRR | P(≥4) | Price / Max Buy | Pending | Memo |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [hdr, sep]
    for r in rows:
        tag = (tag_map or {}).get(r["ticker"], r.get("analysed_at", ""))
        b = f"{r['base_irr']:.2f}%" if r["base_irr"] is not None else "n/a"
        d = f"{r['diff_vs_sp']:+.2f}" if r["diff_vs_sp"] is not None else "n/a"
        br = f"{r['bear_irr']:.2f}%" if r["bear_irr"] is not None else "n/a"
        p4 = f"{r['p_edge_pct']:.0f}%" if r["p_edge_pct"] is not None else "n/a"
        pm = f"{_fmt_price(r['price_usd'])} / {_fmt_price(r['max_buy_price_usd'])}"
        if r["price_to_max"] is not None:
            pm += f" ({r['price_to_max']:.2f}x)"
        memo = r["memo_file"] or "—"
        lines.append(
            f"| {r['ticker']} | {r['name']} | {tag} | {r['verdict']} | {b} | {d} | {br} | {p4} | {pm} | {r['pending']} | {memo} |"
        )
    return "\n".join(lines)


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


def refresh(exclude: set[str], set_name: str = "benchmark") -> list[tuple[str, str, str]]:
    rows = sync()
    targets = [
        r for r in rows
        if r["verdict"] in ("OUTPERFORM CANDIDATE", "WATCH") and r["ticker"] not in exclude
    ]
    flips: list[tuple[str, str, str]] = []
    before = {r["ticker"]: r["verdict"] for r in targets}

    for r in targets:
        t = r["ticker"]
        proc = subprocess.run(
            [sys.executable, str(REVEAL_SCRIPT), t, "--set", set_name],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"WARN: refresh failed for {t}: {proc.stderr.strip()}", file=sys.stderr)

    after_rows = sync()
    after = {r["ticker"]: r["verdict"] for r in after_rows}
    for t, old_v in before.items():
        new_v = after.get(t, old_v)
        if new_v != old_v:
            flips.append((t, old_v, new_v))
    return flips


def main() -> None:
    ap = argparse.ArgumentParser(description="Persistent history & price-only refresh for outperform-15y.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sync", help="Rebuild history.json, history.csv, summary.md from .work/*_reveal.json")

    p_ref = sub.add_parser("refresh", help="Price-only refresh of prior OUTPERFORM CANDIDATE and WATCH tickers")
    p_ref.add_argument("--exclude", nargs="*", default=[], help="Tickers to skip (e.g. just-analysed new batch)")
    p_ref.add_argument("--set", default="benchmark")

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
        flips = refresh(set(args.exclude), set_name=args.set)
        print(f"Refreshed prior OUTPERFORM CANDIDATE + WATCH tickers. Verdict flips: {len(flips)}")
        for t, old_v, new_v in flips:
            print(f"  FLIP: {t}: {old_v} -> {new_v}")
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
