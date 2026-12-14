"""Persistent history tracker and price-only refresher for `outperform-15y`.

Commands (run from project root):
    uv run python .claude/skills/outperform-15y/scripts/history.py sync
        Rebuild output/analyses/history.json, history.csv, summary.md and outperform_candidates.md (the ten:
        every OUTPERFORM CANDIDATE, then the WATCH names nearest their maximum buy price) from all *_reveal.json.

    uv run python .claude/skills/outperform-15y/scripts/history.py refresh [--exclude T1 T2 ...]
        Re-run reveal.py (live price refresh ONLY — never edits locked appraisals) for all prior
        OUTPERFORM CANDIDATE and WATCH tickers, then sync history files and report any verdict flips.
        With --regate, also re-reveal (with reveal.py --regate) each REJECT whose only failed written gate is a Year-10
        fail written before the durability gate: that gate is recomputed from the same locked figures. A name
        re-gated before is always re-revealed with --regate, so a refresh keeps it re-gated.

    uv run python .claude/skills/outperform-15y/scripts/history.py report --batch T1 T2 ...
        Print the combined ranked markdown table: all tickers from the new batch PLUS all prior
        OUTPERFORM CANDIDATEs (and any prior WATCH promoted to OUTPERFORM CANDIDATE on live price).

    uv run python .claude/skills/outperform-15y/scripts/history.py ledger [--backfill]
    uv run python .claude/skills/outperform-15y/scripts/history.py leak
    uv run python .claude/skills/outperform-15y/scripts/history.py calibrate
        Accountability (`ledger.py`, Dec 12, 2026): the append-only record of reveals (seeded once from the reveals on
        disk with --backfill), whether the blind numbers track the hidden price, and per-share outcomes against the
        bands each reveal predicted.
"""

from __future__ import annotations

import argparse
import json
import math
import re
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger  # noqa: E402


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
    return {str(t): (_fin(m), _fin(g)) for t, m, g in zip(df["Ticker"], df["Moat"], df["Management"], strict=True)}


def _load_summaries() -> dict[str, str]:
    """Ticker -> Yahoo longBusinessSummary fallback from data/raw.parquet."""
    path = ROOT / "data" / "raw.parquet"
    if not path.exists():
        return {}
    try:
        df = pd.read_parquet(path, columns=["Ticker", "longBusinessSummary"]).drop_duplicates("Ticker", keep="last")
    except (OSError, ValueError, KeyError):
        return {}
    return {
        str(t): str(s).strip()
        for t, s in zip(df["Ticker"], df["longBusinessSummary"].fillna(""), strict=True)
        if str(s).strip()
    }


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

        rows.append(
            {
        if isinstance(pending_list, list):
            # The AI value passes (`fq value`) left the pipeline on Dec 13, 2026: nothing can fill them.
            pending_list = [p for p in pending_list if "fq value" not in str(p)]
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
                "reappraise_reason": rev.get("reappraise_reason"),
                "p_edge_shrunk_pct": _pct100((rev.get("shrunk") or {}).get("p_edge")),
                "method_version": rev.get("method_version"),
                "regated": bool(rev.get("regated")),
                "pending": pending_str,
                "memo_file": _latest_memo(t),
                "appraisal_sha256": rev.get("appraisal_sha256"),
            }
        )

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


def _pct100(v) -> float | None:
    f = _fin(v)
    return None if f is None else round(f * 100.0, 1)


def clean(r: dict, version: str | None = None) -> bool:
    """A verdict that stands on its first blind appraisal: never edited after a reveal, never re-gated, and (when
    `version` is given) made under the current method."""
    return (not r.get("edited_after_reveal") and not r.get("regated")
            and (version is None or r.get("method_version") == version))  # fmt: skip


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
    if r.get("method_version") is None:
        out.append("before the ledger")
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


def _reveal(t: str) -> dict:
    path = WORK / f"{t}_reveal.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        return {}


def _governing_lenses(rev: dict) -> list[str]:
    """The lens or lenses whose result decides the verdict (`primary_lens`; `both` means each, the lower deciding)."""
    lenses = rev.get("lenses") or {}
    primary = rev.get("primary_lens") or "earnings"
    wanted = ["earnings", "nav"] if primary == "both" else [primary]
    return [lens for lens in wanted if lens in lenses]


def _exit_075(rev: dict) -> float | None:
    """The base IRR with the exit multiple scaled by 0.75, on the governing lens (the lower of two)."""
    vals = [_fin(((rev.get("lenses") or {}).get(lens) or {}).get("exit_sensitivity", {}).get("0.75"))
            for lens in _governing_lenses(rev)]  # fmt: skip
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


def _year10_line(rev: dict) -> str:
    """The Year-10 gate as the reveal computed it from the locked figures, against today's bars."""
    y10 = rev.get("year10") or {}
    parts = []
    for lens in _governing_lenses(rev) or list(y10):
        m = y10.get(lens)
        if not m:
            continue
        parts.append(f"{lens}: base {m['base']:.2f}x, bear {m['bear']:.2f}x ({m['status']})")
    if not parts:
        return ""
    bars = "bars: base 1.0x, bear 0.7x today's per-share figure in real USD"
    return f"{'; '.join(parts)}; {bars}"


def _short(text: str, sentences: int = 2, limit: int = 320) -> str:
    """The first sentences of a note, cut at `limit` characters; the whole note stays in the memo."""
    text = " ".join(text.split())
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    cut = " ".join(pieces[:sentences])
    if len(cut) > limit:
        cut = cut[:limit].rsplit(" ", 1)[0] + "…"
    return cut + (" (more in the memo)" if cut != text else "")


STALE_DAYS = 30  # an appraisal older than this shows its age on the card


def _age_days(written_at: str) -> int | None:
    """Days since the appraisal was written."""
    try:
        return (pd.Timestamp.today().normalize() - pd.Timestamp(written_at[:10])).days
    except (ValueError, TypeError):
        return None


def _format_candidate_card(
    r: dict,
    grades: dict[str, tuple[float | None, float | None]],
    summaries: dict[str, str],
) -> list[str]:
    t = r["ticker"]
    app = _appraisal(t)
    rev = _reveal(t)

    moat, mgmt = grades.get(t, (None, None))
    thesis = str(app.get("thesis") or "").strip() or summaries.get(t, "")
    lens_notes = str(app.get("lens_notes") or "").strip()
    gate_notes = app.get("gate_notes") or {}
    risks = app.get("risks") or []
    signals = app.get("watch_signals") or []
    memo = r["memo_file"] or f"{t}_memo.md"
    written = str(app.get("written_at") or "")[:10]
    age = _age_days(written)

    ratio = f" ({r['price_to_max']:.2f}x)" if r["price_to_max"] is not None else ""
    split = " (split suspected, check)" if r.get("split_suspected") else ""
    out = [
        f"### {t}",  # the heading is the ticker alone, so its anchor is predictable (`_anchor`)
        f"**{r['name']}** — {r['verdict']}{split} · {_record_label(r)}"
        + (f" · appraised {written}" + (f" ({age} days ago)" if age and age >= STALE_DAYS else "") if written else "")
        + "\n",
        f"- **Moat & Management grades:** Moat **{_fmt_grade(moat)}** · Management **{_fmt_grade(mgmt)}**",
        (
            f"- **Returns & Valuation (as of {r['price_updated_at']}):** "
            f"Base IRR **{_pct(r['base_irr'])}** (bar {_pct(r.get('target_irr'))}; "
            f"{_pct(r['diff_vs_sp'], '+.2f', '')} pts/yr vs S&P {_pct(r['sp500_base_irr'])}), "
            f"Bear IRR **{_pct(r['bear_irr'])}** (floor {_pct(r.get('bear_floor_irr'))}), "
            f"P(≥bar) **{_pct(r['p_edge_pct'], '.0f')}** (shrunk {_pct(r.get('p_edge_shrunk_pct'), '.0f')}). "
            f"Price **{_fmt_price(r['price_usd'])}** vs Max Buy **{_fmt_price(r['max_buy_price_usd'])}**{ratio}."
        ),
    ]
    e75 = _exit_075(rev)
    if e75 is not None:
        holds = "holds" if r.get("target_irr") is not None and e75 >= r["target_irr"] else "does not hold"
        out.append(f"- **Exit multiple × 0.75:** base IRR {e75:.2f}%: the verdict {holds} on a lower exit.")
    if thesis:
        out.append(f"- **Thesis:** {thesis}")
    if lens_notes:
        out.append(f"- **Lens & anchor (`{r['primary_lens']}`):** {_short(lens_notes)}")
    for g in ("forensic", "business"):
        note = gate_notes.get(g)
        if note:
            out.append(f"- **Gate ({g}):** {note}")
    y10 = _year10_line(rev)
    if y10:
        out.append(f"- **Gate (year10, computed):** {y10}")
    if risks:
        out.append("- **Main risks:**")
        out.extend(f"  - {item}" for item in risks)
    if signals:
        out.append("- **What would break it (re-check each annual report):**")
        out.extend(f"  - {item}" for item in signals)
    out.append(f"- **Pending:** {r['pending']}")
    out.append(f"- **Full memo:** [{memo}]({memo})\n")
    return out


CANDIDATE_SLOTS = 10  # every OUTPERFORM CANDIDATE, then the WATCH names nearest the bar until there are ten
INCORPORATION = Path(__file__).resolve().parents[1] / "incorporation.txt"


def _load_incorporation() -> dict[str, str]:
    """Ticker -> country of incorporation from the skill's `incorporation.txt` (Yahoo keeps only the headquarters)."""
    if not INCORPORATION.exists():
        return {}
    out = {}
    for line in INCORPORATION.read_text(encoding="utf-8").splitlines():
        entry = line.split("#")[0].strip()
        if entry:
            ticker, _, country = entry.partition(" ")
            out[ticker.upper()] = country.strip()
    return out


def _load_facts(rows: list[dict]) -> dict[str, dict]:
    """Ticker -> HQ country, market cap ($bn), net cash as % of the cap (net debt negative), dividend yield (%) and
    statutory withholding (%, `fq.universe.dividend_wht` on the HQ country, as the site shows it), from each
    ticker's own ranked set."""
    facts: dict[str, dict] = {}
    wanted = ["Ticker", "country", "Market Cap", "Net_Cash_to_Cap", "Net_Debt", "Dividend_Yield"]
    for set_name in sorted({r.get("set") or "benchmark" for r in rows}):
        path = ROOT / "data" / f"ranked_{set_name}.parquet"
        if not path.exists():
            continue
        try:
            import pyarrow.parquet as pq

            cols = [c for c in wanted if c in pq.read_schema(path).names]
            df = pd.read_parquet(path, columns=cols).drop_duplicates("Ticker", keep="last")
        except (OSError, ValueError):
            continue
        tickers = {r["ticker"] for r in rows if (r.get("set") or "benchmark") == set_name}
        for rec in df[df["Ticker"].isin(tickers)].to_dict("records"):
            cap = _fin(rec.get("Market Cap"))
            net_cash = _fin(rec.get("Net_Cash_to_Cap"))
            net_debt = _fin(rec.get("Net_Debt"))
            if net_cash is None and net_debt is not None and cap:
                net_cash = -net_debt / (cap * 1e9) * 100.0  # banks and holdings carry no Net_Cash_to_Cap
            country = rec.get("country") if isinstance(rec.get("country"), str) else None
            try:
                from fq.universe import dividend_wht

                wht = _fin(dividend_wht(rec["Ticker"], country))
            except ImportError:
                wht = None
            facts[rec["Ticker"]] = {"country": country, "cap_bn": cap, "net_cash_pct": net_cash,
                                    "div_yield": _fin(rec.get("Dividend_Yield")), "wht": wht}  # fmt: skip
    return facts


def _candidate_slots(rows: list[dict]) -> list[dict]:
    """Every OUTPERFORM CANDIDATE (by the shrunk P(beat the bar), the one that corrects for the winner's curse), then the WATCH names whose price stands nearest their maximum
    buy price (price / max buy, lowest first; ties by P) until there are `CANDIDATE_SLOTS`."""

    def ratio(r: dict) -> float:
        p, m = _fin(r.get("price_usd")), _fin(r.get("max_buy_price_usd"))
        return p / m if p is not None and m else math.inf

    def shrunk(r: dict) -> tuple[float, float]:
        s, p = r.get("p_edge_shrunk_pct"), r.get("p_edge_pct")
        return (-(s if s is not None else p or 0.0), -(p or 0.0))

    oc = sorted((r for r in rows if r["verdict"] == "OUTPERFORM CANDIDATE"), key=shrunk)
    watch = sorted(
        (r for r in rows if r["verdict"] == "WATCH"), key=lambda r: (ratio(r), -(r.get("p_edge_pct") or 0.0))
    )
    return oc + watch[: max(0, CANDIDATE_SLOTS - len(oc))]


def _anchor(t: str) -> str:
    """The id GitHub and VS Code give the heading `### <t>`: lower case, punctuation other than `-` and `_` dropped.
    Plain Markdown, as some viewers print raw HTML such as `<a id>` as text."""
    return "".join(ch for ch in t.lower() if ch.isalnum() or ch in "-_")


def _cell(text: str) -> str:
    return text.replace("|", "/")


def _fmt_overview_table(rows: list[dict], facts: dict[str, dict], incorporation: dict[str, str]) -> str:
    """One line per name: who it is, what it pays a foreign holder, and how much room the verdict has (headroom to the
    maximum buy price, the bear case over its floor, the base IRR on a lower exit). The thesis is on the card."""
    hdr = ("| Ticker | Company | Verdict | Blind record | Incorporated | Market cap | Net cash (+) / debt (−), % of cap "
           "| Div. yield | WHT (HQ) | Price / Max buy | Headroom | Bear − floor | Base IRR, exit × 0.75 / bar "
           "| P(≥bar), shrunk |")  # fmt: skip
    lines = [hdr, "|" + "---|" * 14]
    for r in rows:
        t = r["ticker"]
        f = facts.get(t, {})
        cap = f.get("cap_bn")
        cap_s = "n/a" if cap is None else (f"${cap:,.1f}bn" if cap >= 1 else f"${cap * 1000:,.0f}m")
        nc = f.get("net_cash_pct")
        wht = f.get("wht")
        wht_s = "n/a" if wht is None else f"{wht:.3g}%"
        if f.get("country"):
            wht_s += f" ({f['country']})"
        pm = f"{_fmt_price(r['price_usd'])} / {_fmt_price(r['max_buy_price_usd'])}"
        price, max_buy = r["price_usd"], r["max_buy_price_usd"]
        h = (max_buy / price - 1) * 100 if price and max_buy else None
        head = "n/a" if h is None else f"{h:+.1f}%" if abs(h) < 1 else f"{h:+.0f}%"
        bear, floor = r.get("bear_irr"), r.get("bear_floor_irr")
        margin = f"{bear - floor:+.2f} pts" if bear is not None and floor is not None else "n/a"
        e75 = _exit_075(_reveal(t))
        bar = r.get("target_irr")
        e75_s = (
            "n/a" if e75 is None or bar is None else f"{e75:.1f}% / {bar:.1f}% ({'holds' if e75 >= bar else 'fails'})"
        )
        verdict = "OUTPERFORM" if r["verdict"] == "OUTPERFORM CANDIDATE" else r["verdict"]
        lines.append(
            f"| [{t}](#{_anchor(t)}) | {_cell(r['name'])} | {verdict} | {_record_label(r)} "
            f"| {incorporation.get(t.upper(), '?')} | {cap_s} "
            f"| {'n/a' if nc is None else f'{nc:+.0f}%'} | {_pct(f.get('div_yield'), '.1f')} | {wht_s} | {pm} "
            f"| {head} | {margin} | {e75_s} | {_pct(r.get('p_edge_shrunk_pct'), '.0f')} |"
        )
    return "\n".join(lines)


def _headline(chosen: list[dict]) -> str:
    """The two facts a reader needs first: how many candidates stand on a blind first appraisal, and whether the
    shrunk probability puts any of them above even odds."""
    oc = [r for r in chosen if r["verdict"] == "OUTPERFORM CANDIDATE"]
    blind = [r["ticker"] for r in oc if clean(r)]
    shrunk = [r["p_edge_shrunk_pct"] for r in chosen if r.get("p_edge_shrunk_pct") is not None]
    out = [f"- **Blind:** {len(blind)} of {len(oc)} OUTPERFORM CANDIDATEs stand on their first blind appraisal"
           + (f" ({', '.join(blind)})." if blind else "; every one was edited or re-appraised after its price was seen.")]  # fmt: skip
    if shrunk:
        lo, hi = min(shrunk), max(shrunk)
        above = sum(1 for v in shrunk if v > 50)
        out.append(f"- **Odds:** shrunk P(≥bar) runs {lo:.0f}–{hi:.0f}% across the {len(chosen)}; "
                   + (f"{above} above even odds." if above else "none is more likely than not to clear the bar."))  # fmt: skip
    return "\n".join(out) + "\n"


def _record_label(r: dict) -> str:
    """How the verdict was reached: on the first blind appraisal, or after an edit or a re-gate."""
    if r.get("edited_after_reveal"):
        if r.get("reappraise_reason") == "research":
            return "re-appraised on the pipeline's new research"
        return "edited after reveal"
    if r.get("regated"):
        return "re-gated"
    return "first appraisal"


def _write_outperform_md(rows: list[dict]) -> None:
    """Write output/analyses/outperform_candidates.md: a summary table of the ten (`_candidate_slots`), each ticker
    linking to its thesis below."""
    grades = _load_grades()
    summaries = _load_summaries()
    chosen = _candidate_slots(rows)
    n_oc = sum(1 for r in chosen if r["verdict"] == "OUTPERFORM CANDIDATE")
    facts = _load_facts(chosen)
    incorporation = _load_incorporation()

    parts = [
        "# outperform-15y: the ten nearest to beating the S&P 500",
        f"\nEvery **`OUTPERFORM CANDIDATE`** ({n_oc}: the gates pass, base IRR ≥ the bar "
        "`max(S&P base + 4, 10%) + country spread`, bear IRR ≥ `max(S&P bear, 4%) + spread`), then the **`WATCH`** "
        f"names whose price stands nearest their maximum buy price, to {CANDIDATE_SLOTS} "
        f"(out of {len(rows)} analysed). Market data from the pipeline's ranked set; withholding is the statutory "
        "rate on a non-resident individual before treaties, keyed on the headquarters country in brackets.\n",
        "**Blind record** says whether the verdict stands on the first blind appraisal or came after the price was seen "
        "(an appraisal edited after its reveal, or a gate recomputed under a later rule): only the first kind is a "
        "blind result. **P(≥bar), shrunk** corrects for the winner's curse: the top of many noisy appraisals is where "
        "the noise ran most in their favour (`ledger.shrink`); the list is ordered by it. **Headroom** is how far the "
        "price may rise before the maximum buy price; **Bear − floor** how far the bear IRR clears its floor; the exit "
        "column shows whether the base case still clears the bar with the exit multiple cut by a quarter.\n",
    ]
    if chosen:
        parts.append(_headline(chosen))
    parts.append("## Summary")
    if chosen:
        parts.append(_fmt_overview_table(chosen, facts, incorporation))
        parts.append("\n## Theses\n")
        for r in chosen:
            parts.extend(_format_candidate_card(r, grades, summaries))
    else:
        parts.append("_No company passes or stands on WATCH yet._\n")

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
    with `reveal.py --regate`; a name whose last reveal was re-gated always is. Returns the verdict flips as (ticker,
    before, after, split suspected): a flip on a suspected split is not a promotion until the per-share figures are
    checked."""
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
        # A name re-gated before stays re-gated: re-pricing it without --regate would restore the old-rule Year-10
        # fail written in its locked appraisal and flip a WATCH to REJECT for no reason of price (Dec 12, 2026).
        extra = ["--regate"] if (r.get("regated") or regate) and _regate_target(t) else []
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

    p_led = sub.add_parser("ledger", help="Summarise the append-only ledger of reveals")
    p_led.add_argument("--backfill", action="store_true", help="Seed an empty ledger from the reveals on disk, once")
    p_leak = sub.add_parser("leak", help="Do the blind numbers track the hidden price?")
    p_leak.add_argument("--only", choices=["anonymous", "named"], default=None)
    sub.add_parser("calibrate", help="Per-share outcomes against the bands each reveal predicted")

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
    elif args.cmd == "ledger":
        if args.backfill:
            print(f"Backfilled {ledger.backfill()} lines (none when the ledger already had lines)")
        lines = ledger.read()
        version = ledger.method_version()
        rows = list(_load_existing_history().values())  # as of the last sync; nothing is rewritten here
        oc = [r for r in rows if r["verdict"] == "OUTPERFORM CANDIDATE"]
        print(f"{ledger.LEDGER}: {len(lines)} lines, {len({x['ticker'] for x in lines})} tickers; "
              f"current method version {version}")  # fmt: skip
        print(f"OUTPERFORM CANDIDATEs: {len(oc)}; on their first blind appraisal under this method: "
              f"{sum(clean(r, version) for r in oc)}; on their first blind appraisal under any method: "
              f"{sum(clean(r) for r in oc)}")  # fmt: skip
        edited = sum(bool(r.get("edited_after_reveal")) for r in rows)
        print(
            f"All reveals: {len(rows)}; edited after reveal {edited}; re-gated {sum(bool(r.get('regated')) for r in rows)}"
        )
    elif args.cmd == "leak":
        out = ledger.leak(args.only)
        print(f"Blind numbers against the hidden price (n {out['n']}, {args.only or 'all'} appraisals): partial "
              f"correlation of the base exit multiple with log(price / start) {out['exit']:+.2f}; of the base growth "
              f"{out['growth']:+.2f}. Controls: moat, Quality score, normal ROIC, recorded per-share growth (and, for "
              "the exit, the growth chosen). Near 0 is blind; above about 0.2 the price, or the fame that goes with "
              "it, reaches the numbers.")  # fmt: skip
    elif args.cmd == "calibrate":
        out = ledger.calibrate()
        if not out["n"]:
            print("No reveal has a year of reported figures after it yet: nothing to calibrate.")
        else:
            print(f"{out['n']} reveals with a year or more of figures after them: {out['coverage']:.0%} inside the "
                  f"bear-bull band (about 80% if calibrated); {out['share_above_base']:.0%} at or above the base path "
                  "(about 50%; below it, the bases were optimistic).")  # fmt: skip
            for r in out["rows"]:
                print(
                    f"  {r['ticker']}: {r['years']}y, actual {r['actual']:.4g} against "
                    f"{r['bear']:.4g} / {r['base']:.4g} / {r['bull']:.4g}{'' if r['inside'] else '  OUTSIDE'}"
                )


if __name__ == "__main__":
    main()
