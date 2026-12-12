"""The run, step by step, as plain functions (no command line here): fetch, rank, report, grade, holders, forward
test, evaluation. `fq.cli` parses options and calls these; a script, a notebook or a test can call them directly.

Functions take a `Settings` (and a `Selection` where they work on a run's tickers) and read and write the cache under
`cfg.data_dir`. A problem the user can fix (a missing cache, a bad set name) raises `PipelineError`.
"""

import fnmatch
import logging
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd

from fq import evaluate as evaluate_mod
from fq import fetch as fetch_mod
from fq import forward, fx, grading, health, history, macro, refresh
from fq.filters import clean_and_filter
from fq.metrics import calculate_metrics
from fq.ranking import apply_dual_ranking
from fq.report.format import report_periods
from fq.report.forward_page import build_forward, build_placeholder
from fq.report.highlights import Highlights
from fq.report.html import build_site
from fq.report.macro_page import build_macro
from fq.report.notes import data_notes
from fq.report.pills import tags
from fq.settings import BENCHMARK_MIN_CACHED, DEFAULT_BENCHMARK, SELF_BENCHMARKED, Settings
from fq.universe import Selection, resolve_selection

log = logging.getLogger("fq")
Mode = Literal["auto", "full", "prices", "new"]


class PipelineError(Exception):
    """Something the user can fix (a missing cache or a set that does not exist); the command line shows it."""


# What `clean --cache` never deletes (Nov 3, 2026): records that cannot be downloaded again. The forward test is
# dated as it happened, the grades cost real money, and the score snapshots and raw archives are what `fq
# evaluate` and `--rescore` follow forward. Delete them by hand if ever needed.
PROTECTED_DATA = (
    "forward",
    "forward_backup_*",
    "snapshots",
    "grades*.parquet",
    "grade_gate*.parquet",
    "checks*.parquet",
    "intrinsic*.parquet",
    "macro*.parquet",
    "statements",
)  # the checks cost money too (Nov 8, 2026); macro yields store decades of history; `statements` holds the annual
# reports Yahoo no longer serves (Dec 4, 2026)
# `fq grade` without a cap: rounds of grading, each on the lists recomputed with the grades before it (Nov 7, 2026:
# a full re-grade ran 333, then 4, then 0). Later waves are small; the bound keeps a loop that never settles finite.
GRADE_WAVES = 5


def clean(output_dir: Path, data_dir: Path, cache: bool = False) -> tuple[list[Path], list[Path]]:
    """Delete the generated site (`output_dir`) and, with `cache`, everything in `data_dir` that can be rebuilt
    (downloads, rankings, rates), keeping `PROTECTED_DATA`. Returns (removed, kept)."""
    removed, kept = [], []

    def remove(path: Path) -> None:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
        removed.append(path)

    if output_dir.exists():
        remove(output_dir)
    if cache and data_dir.exists():
        for path in sorted(data_dir.iterdir()):
            if any(fnmatch.fnmatch(path.name, pattern) for pattern in PROTECTED_DATA):
                kept.append(path)
            else:
                remove(path)
    return removed, kept


def portfolio() -> frozenset[str]:
    """Holdings are never dropped for their industry; empty when portfolio.txt does not exist."""
    try:
        return frozenset(resolve_selection("portfolio").tickers)
    except ValueError:
        return frozenset()


def watchlist() -> frozenset[str]:
    """Watchlist tickers are never dropped for their industry; empty when watchlist.txt does not exist."""
    try:
        return frozenset(resolve_selection("watchlist").tickers)
    except ValueError:
        return frozenset()


def benchmark_selection(sel: Selection, token: str | None) -> Selection | None:
    """The set the run is scored against, or None to rank the run on its own."""
    if token is None:
        token = "none" if sel.label in SELF_BENCHMARKED else DEFAULT_BENCHMARK
    if token.strip().lower() == "none":
        return None
    try:
        bench = resolve_selection(token)
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc
    return None if set(bench.tickers) <= set(sel.tickers) else bench


def fetch_data(sel: Selection, cfg: Settings, mode: Mode = "auto", bench: Selection | None = None) -> None:
    """Fetch fundamentals for the tickers that need them and refresh prices of the rest.

    `full`: every ticker; `new`: only uncached tickers, no prices; `prices`: uncached tickers plus
    prices; `auto`: uncached tickers and those `refresh.plan` finds due (new report, new fields, old,
    incomplete), the benchmark's included, within `cfg.max_full_fetches` by priority (`refresh.select`).
    Cached run and `bench` tickers not fetched get new prices (auto / prices), once a week at most.
    """
    existing = fetch_mod.load_raw(cfg.raw_path) if cfg.raw_path.exists() else None
    if existing is not None:
        try:
            health.check_schema(existing)
        except health.CacheError as exc:
            log.warning("Discarding old cache: %s", exc)
            existing = None
    cached = set(existing["Ticker"]) if existing is not None else set()
    run = set(sel.tickers)
    extra = [t for t in (bench.tickers if bench else []) if t not in run]
    if mode == "full":
        todo = list(sel.tickers)
    elif mode == "auto":
        now = pd.Timestamp.now()
        targets = probe_targets(cfg) & cached & (run | set(extra))
        run_due = refresh.plan(existing, sel.tickers, cfg, now, probed=targets)
        bench_due = refresh.plan(existing, extra, cfg, now, probed=targets) if extra else {}
        existing = probe_step(existing, targets, run, run_due, bench_due, cfg, now)
        todo, deferred = refresh.select(run_due, bench_due, cfg.max_full_fetches)
        due = {**bench_due, **run_due}
        counts = Counter(due[t] for t in todo)
        detail = ", ".join(f"{counts[r]} {r}" for r in refresh.REASONS if counts[r])
        n_bench = sum(t in bench_due for t in todo)
        log.info("Auto refresh: %d full%s%s", len(todo), f" ({detail})" if detail else "",
                 f", {n_bench} of them for the {bench.label} benchmark" if n_bench else "")  # fmt: skip
        if deferred:
            log.info("%d due companies wait for a later run (max %d full fetches per run; `--full` fetches all)",
                     len(deferred), cfg.max_full_fetches)  # fmt: skip
        for why in refresh.REASONS:
            if counts[why]:
                log.debug("  %s: %s", why, ", ".join(t for t in todo if due[t] == why))
    else:
        todo = [t for t in sel.tickers if t not in cached]
        log.info("%d new tickers to fetch (%d cached)", len(todo), len(sel.tickers) - len(todo))
    chunk_size = 100
    df = existing
    for i in range(0, len(todo), chunk_size):
        chunk = todo[i : i + chunk_size]
        df = fetch_mod.fetch_universe(chunk, cfg, df)
        fetch_mod.save_raw(df, cfg.raw_path)
    if df is None:
        df = pd.DataFrame()
    if mode in ("auto", "prices"):
        fetched = set(todo)
        stale = [t for t in [*sel.tickers, *extra] if t in cached and t not in fetched]
        df = fetch_mod.refresh_prices(df, list(dict.fromkeys(stale)), cfg)
        fetch_mod.save_raw(df, cfg.raw_path)
    log.info("Cache holds %d companies (%s)", len(df), cfg.raw_path)


def probe_targets(cfg: Settings) -> set[str]:
    """The companies whose new reports are found by the probe (`refresh.probe_reason`) instead of the date guesses:
    the latest published tabs of the benchmark and the holdings and watchlist (Dec 5, 2026, user's choice: the
    listed companies first; the whole benchmark once it has proved itself)."""
    bench = Settings(data_dir=cfg.data_dir, output_dir=cfg.output_dir, label=DEFAULT_BENCHMARK)
    tabs = evaluate_mod.load_published(bench.snapshot_dir, bench.label)
    listed = set(tabs[max(tabs)]["Ticker"]) if tabs else set()
    return listed | set(portfolio()) | set(watchlist())


def probe_step(existing: pd.DataFrame | None, targets: set[str], run: set[str], run_due: dict[str, str],
               bench_due: dict[str, str], cfg: Settings, now: pd.Timestamp) -> pd.DataFrame | None:  # fmt: skip
    """Probe the `targets` not already due and not probed lately (`refresh.probe_due`), one light request each
    (`fetch.probe`); add "new report" to `run_due` / `bench_due` (in place) where Yahoo names a newer period. A
    company whose probe failed falls back to the date guesses. Returns `existing` with `Probed_At` and the
    `earningsTimestamp` of each answered probe."""
    if existing is None or existing.empty or not targets:
        return existing
    rows = {r["Ticker"]: r for _, r in existing[existing["Ticker"].isin(targets)].iterrows()}
    ask = [t for t in sorted(targets) if t in rows and t not in run_due and t not in bench_due
           and refresh.probe_due(rows[t], now)]  # fmt: skip
    if not ask:
        return existing
    answers = fetch_mod.probe(ask, cfg)
    found = 0
    for ticker in ask:
        due = run_due if ticker in run else bench_due
        why = (refresh.probe_reason(rows[ticker], answers[ticker], cfg, now) if ticker in answers
               else refresh.reason(rows[ticker], cfg, now))  # fmt: skip
        if why:
            due[ticker] = why
            found += why == "new report"
    out = existing.copy()
    if "Probed_At" not in out.columns:
        out["Probed_At"] = None
    stamp = now.strftime("%Y-%m-%d %H:%M")
    for ticker, answer in answers.items():
        mask = out["Ticker"] == ticker
        out.loc[mask, "Probed_At"] = stamp
        if answer.get("earningsTimestamp") is not None and "earningsTimestamp" in out.columns:
            out.loc[mask, "earningsTimestamp"] = answer["earningsTimestamp"]
    log.info("Probe: %d listed or held companies asked, %d answered, %d with a new report", len(ask), len(answers),
             found)  # fmt: skip
    return out


def rank_benchmark(
    bench: Selection | None, raw: pd.DataFrame, metrics: pd.DataFrame, cfg: Settings
) -> pd.DataFrame | None:
    """The benchmark ranked on its own, or None if unusable. Filtered exactly as its own run (portfolio
    holdings kept), so a company scores the same here as in the benchmark's report."""
    if bench is None:
        return None
    present = [t for t in bench.tickers if t in set(metrics["Ticker"])]
    if len(present) < BENCHMARK_MIN_CACHED * len(bench.tickers):
        log.warning("Benchmark '%s': only %d of %d tickers cached; ranking the run on its own "
                    "(run `fq run -u %s` once to use it)", bench.label, len(present), len(bench.tickers),
                    bench.label)  # fmt: skip
        return None
    age = health.cache_age_days(raw[raw["Ticker"].isin(present)])
    if age is not None and age > cfg.max_cache_age_days:
        log.warning("Benchmark '%s' fundamentals are up to %d days old; `fq run -u %s` refreshes them",
                    bench.label, age, bench.label)  # fmt: skip
    kept, _ = clean_and_filter(metrics, present, protected=portfolio() | watchlist(), verbose=False)
    ranked = apply_dual_ranking(kept, cfg)
    log.info("Scoring against benchmark '%s' (%d companies)", bench.label, int(ranked["Value_Score"].notna().sum()))
    return ranked


def rank_run(sel: Selection, cfg: Settings, bench: Selection | None = None) -> None:
    if not cfg.raw_path.exists():
        raise PipelineError(f"{cfg.raw_path} not found; run `fq fetch` first.")
    raw = fetch_mod.load_raw(cfg.raw_path)
    try:
        health.check_schema(raw)
    except health.CacheError as exc:
        raise PipelineError(str(exc)) from exc
    health.report(raw, cfg)
    metrics = calculate_metrics(raw, cfg)
    health.warn_pricing_power(metrics)
    kept, removed = clean_and_filter(metrics, sel.tickers, protected=portfolio() | watchlist())
    missing = sorted(set(sel.tickers) - set(metrics["Ticker"]))
    if missing:
        log.warning("Not fetched / no data: %s", ", ".join(missing))
    reference = rank_benchmark(bench, raw, metrics, cfg)
    ranked = apply_dual_ranking(kept, cfg, reference, bench.label if reference is not None else None)
    fetch_mod.save_raw(ranked, cfg.ranked_path)
    now = pd.Timestamp.now()
    snap = evaluate_mod.save_snapshot(ranked, cfg.snapshot_dir, cfg.label, now)
    archive = evaluate_mod.save_raw_archive(raw, cfg.snapshot_dir, now, resolve_selection(DEFAULT_BENCHMARK).tickers)
    log.debug("Snapshot saved to %s (method %s), raw cache archived to %s", snap,
              evaluate_mod.method_fingerprint(), archive)  # fmt: skip
    if reference is not None:
        fetch_mod.save_raw(reference, cfg.bench_path)
    else:
        cfg.bench_path.unlink(missing_ok=True)  # never draw a cloud left over from an earlier run
    requested = set(sel.tickers)
    dropped = [t for t, _ in removed if t in requested]
    log.info("Ranked %d of %d requested tickers (%d filtered out)", len(ranked), len(sel.tickers), len(dropped))


def gate_grades(cfg: Settings) -> pd.DataFrame:
    """Today's grades with the gate's verdict, for the forward test's frozen gate."""
    grades = grading.load(cfg.data_dir / "grades.parquet")
    return grades.assign(
        Passes=[grading.passes(m, g) for m, g in zip(grades["Moat"], grades["Management"], strict=True)]
    )


def gate_checks(cfg: Settings) -> pd.DataFrame:
    """Today's checks (Ticker, Kind, Pass, Checked_At, and the topics and net asset estimate the book lists' verdict
    needs, `grading.nav_verdict`; left out until Nov 29, 2026), for the forward test's frozen check gate."""
    checks = grading.load_checks(cfg.data_dir / "checks.parquet")
    return checks[[c for c in ("Ticker", "Kind", "Pass", "Checked_At", "Topics", "NAV_Base") if c in checks.columns]]


def forward_step(cfg: Settings, ranked: pd.DataFrame, h: Highlights, offline: bool = False):
    """The backward and forward test (`fq.forward`) of the benchmark run: (cohort, ledger, today's lists), or None for
    other runs, when nothing is stored offline, or when it fails (the report goes on without it).

    The cohort is frozen only from the lists published on `forward.FROZEN_ON` (the last report of that day): before
    they exist, nothing is frozen and None is returned (the site shows a placeholder)."""
    if cfg.label != DEFAULT_BENCHMARK:
        return None
    try:
        live = h.published()
        published, published_on = live, None
        saved = {d: p for d, p in evaluate_mod.load_published(cfg.snapshot_dir, cfg.label).items()
                 if d.normalize() == forward.FROZEN_ON}  # fmt: skip
        if saved:
            published_on = max(saved)
            published = saved[published_on][["Ticker", "List"]]
            published_on = published_on.normalize()
        elif not (cfg.data_dir / "forward" / "cohort.parquet").exists():
            return None  # never frozen from any other day's lists
        tabs = evaluate_mod.load_published(cfg.snapshot_dir, cfg.label)
        late = {name: frame for name, when in forward.LATE_LISTS.items() for d, frame in tabs.items()
                if d.normalize() == when and name in set(frame["List"])}  # fmt: skip
        result = forward.step(cfg.data_dir / "forward", published, ranked, portfolio(), pd.Timestamp.now(),
                              fetch_mod.total_and_price_history, fx._usd_history, method=evaluate_mod.method_fingerprint(),
                              published_on=published_on, offline=offline, grades=gate_grades(cfg), late=late,
                              checks=gate_checks(cfg))  # fmt: skip
    except Exception as exc:  # never lose the report to the forward test
        log.warning("Forward test skipped: %s", exc, exc_info=True)
        return None
    return None if result is None else (*result, live)


def grade_companies(
    cfg: Settings,
    ranked: pd.DataFrame,
    h: Highlights,
    max_grades: int = 0,
    dry_run: bool = False,
    resynthesize_only: bool = False,
    new_only: bool = False,
    budget: grading.Budget | None = None,
) -> int:
    """Grade the companies the highlight lists show (`Highlights.grade_pool`), and
    the holdings whose grade is missing or due
    (`grading.due`), at most `max_grades` (0 = no cap), from their rows (`grading.grade_input`, no price); then rewrite
    every synthesis written with an older synthesis prompt (`grading.resynthesize`, the cheap model only).
    `resynthesize_only` skips the grading; `new_only` grades only companies never graded and rewrites no synthesis
    (no re-grade is spent); `budget` (`grading.Budget`) is a hard cap in USD on the grading. Returns how many grades or
    syntheses changed; never fails the report (an error is logged)."""
    path = cfg.data_dir / "grades.parquet"
    now = pd.Timestamp.now()
    tickers = set(ranked["Ticker"])
    held = [
        t for t in sorted(portfolio() | watchlist()) if t in tickers
    ]  # every holding and watchlist ticker is graded too
    candidates = list(dict.fromkeys([*h.grade_pool(), *held]))
    stored = grading.load(path)
    todo = [] if resynthesize_only else grading.due(candidates, ranked, stored, now)
    if new_only:
        known = set(stored["Ticker"]) if not stored.empty else set()
        todo = [t for t in todo if t not in known]
    if max_grades:
        todo = todo[:max_grades]
    log.info("Moat and management grades: %d listed or held, %d due, est. $%.2f", len(candidates), len(todo),
             grading.estimate_usd(len(todo), now))  # fmt: skip
    changed = 0
    if todo and not dry_run:
        try:
            new = grading.run(todo, ranked, path, budget=budget)
            log.info("Graded %d companies for $%.2f", len(new), new["Cost_USD"].sum() if len(new) else 0.0)
            changed += len(new)
        except Exception as exc:  # never lose the report to the grading
            log.warning("Grading skipped: %s", exc)
    stale = [] if new_only else grading.synthesis_due(grading.load(path))
    log.info("Syntheses written with an older prompt: %d (synthesis model only, about $0.01-0.02 each)", len(stale))
    if stale and not dry_run:
        try:
            changed += grading.resynthesize(stale, ranked, path)
        except Exception as exc:
            log.warning("Synthesis rewrite skipped: %s", exc)
    return changed


# The warning flags (`pills.tags` words) a check reads: what may make the figures mislead, never a price-based tag
# (net cash, net-net, 0% WHT) nor a positive verdict of ours (compounder, buyback) that would anchor it.
CHECK_FLAG_WORDS = frozenset({"cyclical", "peak margin", "distress", "revenue ↓", "accruals", "check data",
                              "model to confirm", "loss-making", "owner-led"})  # fmt: skip


def check_notes(row: pd.Series, cfg: Settings, periods: list[str]) -> list[str]:
    """What a check reads beside the figures: the company page's data notes and its warning flags (`CHECK_FLAG_WORDS`),
    before `grading.price_free` takes every priced clause out. The mood line ("Cheap (Value ...)") and the
    acquisition note (over the market value) are left out here."""
    mood = row.get("Mood_Check")
    notes = [n for n in data_notes(row, cfg, periods) if n != mood and not n.startswith("Acquisitions average")]
    flags = [f"{t['word'][0].upper()}{t['word'][1:]}: {t['why']}" for t in tags(row) if t["word"] in CHECK_FLAG_WORDS]
    return notes + flags


def check_companies(cfg: Settings, ranked: pd.DataFrame, h: Highlights, max_checks: int = 0,
                    dry_run: bool = False, budget: grading.Budget | None = None) -> int:  # fmt: skip
    """Check the companies the lists need (`Highlights.check_pool`: past their tab's moat and management bar, on
    their book on Balance sheet plays, their earnings elsewhere) and every holding (its book when it is a Balance
    sheet play, else its earnings), where missing or due (`grading.checks_due`), at most `max_checks` (0 = no cap).
    Returns how many checks were made; never fails the report (an error is logged)."""
    path = cfg.data_dir / "checks.parquet"
    now = pd.Timestamp.now()
    tickers = set(ranked["Ticker"])
    on_book = {t for name in sorted(grading.BOOK_LISTS) if name in h.picks for t in h.shown(name)["Ticker"]}
    held = [
        (t, grading.BOOK if t in on_book else grading.EARNINGS)
        for t in sorted(portfolio() | watchlist())
        if t in tickers
    ]
    candidates = list(dict.fromkeys([*h.check_pool(), *held]))
    todo = grading.checks_due(candidates, ranked, grading.load_checks(path), now)
    if max_checks:
        todo = todo[:max_checks]
    log.info("Checks of the numbers: %d needed (%d book), %d due, est. $%.2f", len(candidates),
             sum(k == grading.BOOK for _, k in candidates), len(todo), grading.estimate_checks_usd(len(todo), now))  # fmt: skip
    if not todo or dry_run:
        return 0
    rows = h.frame.drop_duplicates("Ticker").set_index("Ticker", drop=False)
    periods = report_periods(h.frame, cfg)
    notes = {t: check_notes(rows.loc[t], cfg, periods) for t in {t for t, _ in todo} if t in rows.index}
    try:
        new = grading.run_checks(todo, ranked, notes, path, budget=budget)
        log.info("Made %d checks for $%.2f", len(new), new["Cost_USD"].sum() if len(new) else 0.0)
        return len(new)
    except Exception as exc:  # never lose the report to the checks
        log.warning("Checks skipped: %s", exc)
        return 0


def write_report(
    cfg: Settings,
    open_after: bool = False,
    index_only: bool = False,
    companies_only: bool = False,
    tickers: set[str] | None = None,
    offline: bool = False,
) -> None:
    if not cfg.ranked_path.exists():
        raise PipelineError(f"{cfg.ranked_path} not found; run `fq rank` first.")
    ranked = pd.read_parquet(cfg.ranked_path)
    bench = pd.read_parquet(cfg.bench_path) if cfg.bench_path.exists() else None
    h = Highlights.compute(ranked, cfg, bench)  # every list once: the page, the forward test, the grading
    fw = forward_step(cfg, ranked, h, offline) if not companies_only and tickers is None else None
    soon = fw is None and cfg.label == DEFAULT_BENCHMARK and not companies_only and tickers is None
    forward_link = "Forward test" if fw is not None or soon else None
    macro_yields = (
        macro.load_macro_yields(
            cfg.data_dir / macro.CACHE_FILE,
            max_age_days=macro.MACRO_MAX_AGE_DAYS,
            offline=offline,
        )
        if not companies_only and tickers is None
        else pd.DataFrame()
    )
    japan_yields = (
        macro.load_japan_yields(
            cfg.data_dir / macro.JPX_CACHE_FILE,
            max_age_days=macro.MACRO_MAX_AGE_DAYS,
            offline=offline,
        )
        if not companies_only and tickers is None
        else pd.DataFrame()
    )
    macro_link = "Market yields" if (not macro_yields.empty or not japan_yields.empty) else None
    index = build_site(
        ranked,
        cfg,
        bench=bench,
        held=portfolio(),
        watched=watchlist(),
        index_only=index_only,
        companies_only=companies_only,
        tickers=tickers,
        forward=forward_link,
        macro=macro_link,
        highlights=h,
    )
    # The benchmark's listed companies are graded from the pages just written; a new grade re-renders its page and
    # the index (unchanged pages are skipped by their fingerprint).
    grade = (cfg.label == DEFAULT_BENCHMARK and not offline and not companies_only and tickers is None
             and bool(os.environ.get("GEMINI_API_KEY")))  # fmt: skip
    graded = grade and grade_companies(cfg, ranked, h, max_grades=grading.MAX_PER_RUN)
    if graded:
        h = Highlights.compute(ranked, cfg, bench)  # the new grades decide who is checked
    checked = grade and check_companies(cfg, ranked, h, max_checks=grading.MAX_PER_RUN)
    if graded or checked:
        h = Highlights.compute(ranked, cfg, bench)  # new grades and checks move rows below the bar, fill the walks
        index = build_site(ranked, cfg, bench=bench, held=portfolio(), watched=watchlist(),
                           forward=forward_link, macro=macro_link, highlights=h)  # fmt: skip
    if fw is not None:
        cohort, ledger, live = fw
        log.info("Forward test written to %s", build_forward(cfg.site_dir, cohort, ledger, live=live))
    elif soon:
        log.info("Forward test not started: placeholder written to %s", build_placeholder(cfg.site_dir))
    if not macro_yields.empty or not japan_yields.empty:
        log.info("Macro yields written to %s", build_macro(cfg.site_dir, macro_yields, japan_yields=japan_yields))
    if not companies_only and tickers is None:  # the tabs as shown, for `fq evaluate`
        tabs = evaluate_mod.save_published(h.published(), cfg.snapshot_dir, cfg.label,
                                           pd.Timestamp.now())  # fmt: skip
        log.debug("Published lists saved to %s", tabs)
    print(f"\nOpen {index.resolve()}")
    if open_after and hasattr(os, "startfile"):
        os.startfile(index.resolve())  # noqa: S606 - Windows: open in the default browser


HOLDERS_FRESH_DAYS = 30  # `fq holders` skips companies whose holders are younger than this (a stopped run resumes)


def holder_targets(sel: Selection, cfg: Settings, raw: pd.DataFrame, every: bool) -> list[str]:
    """The companies `fq holders` fetches: every cached ticker of the run; for the benchmark (unless `every`) only those
    the site's lists can show, the best fifth of the combined ranking (`screens.in_best_fraction`), the latest
    published tabs (Cheapest and Best businesses are not cut to it) and the holdings."""
    cached = set(raw["Ticker"])
    tickers = [t for t in sel.tickers if t in cached]
    if every or sel.label != DEFAULT_BENCHMARK or not cfg.ranked_path.exists():
        return tickers
    from fq.report.screens import in_best_fraction

    ranked = pd.read_parquet(cfg.ranked_path, columns=["Ticker", "Rank"])
    wanted = set(ranked.loc[in_best_fraction(ranked), "Ticker"]) | set(portfolio()) | set(watchlist())
    tabs = evaluate_mod.load_published(cfg.snapshot_dir, cfg.label)
    if tabs:
        wanted |= set(tabs[max(tabs)]["Ticker"])
    return [t for t in tickers if t in wanted]


def rescore(cfg: Settings, snapshots: dict[pd.Timestamp, pd.DataFrame], until: pd.Timestamp) -> dict:
    """Today's method on every raw cache archived up to `until`: {date: snapshot}.

    The companies are those of the stored snapshot of that date (the benchmark run: that day's members, also
    without one), scored against the benchmark it used (`Benchmark`; older snapshots: the default). Archives
    from another cache schema cannot be read by today's code and are skipped.
    """
    method = evaluate_mod.method_fingerprint()
    out = {}
    for day, path in evaluate_mod.load_raw_archives(cfg.snapshot_dir).items():
        stored = snapshots.get(day)
        if day > until or (stored is None and cfg.label != DEFAULT_BENCHMARK):
            continue
        raw = fetch_mod.load_raw(path)
        try:
            health.check_schema(raw)
        except health.CacheError as exc:
            log.warning("Archive %s skipped: %s", path.name, exc)
            continue
        members = raw.loc[raw.pop("In_Benchmark").astype(bool), "Ticker"].tolist()
        tickers = list(stored["Ticker"]) if stored is not None else members
        token = None if cfg.label in SELF_BENCHMARKED else DEFAULT_BENCHMARK
        if stored is not None and "Benchmark" in stored.columns:
            token = stored["Benchmark"].dropna().iloc[0] if stored["Benchmark"].notna().any() else None
        bench = None
        if token is not None:
            bench_tickers = members if token == DEFAULT_BENCHMARK else resolve_selection(token).tickers
            bench = Selection(token, bench_tickers) if bench_tickers else None
        metrics = calculate_metrics(raw, cfg)
        kept, _ = clean_and_filter(metrics, tickers, protected=portfolio() | watchlist(), verbose=False)
        reference = rank_benchmark(bench, raw, metrics, cfg)
        ranked = apply_dual_ranking(kept, cfg, reference, token if reference is not None else None)
        out[day] = evaluate_mod.snapshot(ranked, method)
        log.info("Rescored %s with method %s (%d companies)", f"{day:%Y-%m-%d}", method, len(ranked))
    return out


def quality_history(cfg: Settings) -> pd.DataFrame | None:
    """Did Quality foresee what happened to the fundamentals? The benchmark scored as it stood `history.LAGS` years
    ago (filtered as its own run) against what its statements did since; saved to `cfg.history_path`."""
    if not cfg.raw_path.exists():
        return None
    raw = fetch_mod.load_raw(cfg.raw_path)
    try:
        health.check_schema(raw)
    except health.CacheError as exc:
        log.warning("Quality history skipped: %s", exc)
        return None
    tickers = [t for t in resolve_selection(DEFAULT_BENCHMARK).tickers if t in set(raw["Ticker"])]
    raw = raw[raw["Ticker"].isin(tickers)].reset_index(drop=True)
    now = calculate_metrics(raw, cfg)
    tables = []
    for lag in history.LAGS:
        lagged = calculate_metrics(history.lag_raw(raw, lag, cfg), cfg)
        kept, _ = clean_and_filter(lagged, tickers, protected=portfolio() | watchlist(), verbose=False)
        ranked = apply_dual_ranking(kept, cfg)
        tables.append(history.quality_ic(ranked, history.outcomes(now, lagged, lag, cfg), lag, cfg))
    out = pd.concat(tables, ignore_index=True)
    out.to_parquet(cfg.history_path, index=False)
    wide = out.pivot_table(index="Measure", columns=["Outcome", "Lag"], values="IC", sort=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:+.2f}".format):
        print(f"\nQuality scored {', '.join(map(str, history.LAGS))} years back vs what its statements did "
                   f"since (rank correlation, {DEFAULT_BENCHMARK}, N ~{int(out['N'].median())}):\n{wide}")  # fmt: skip
    return out


def evaluate_run(cfg: Settings, rescore: bool = False) -> None:
    snapshots = evaluate_mod.load_snapshots(cfg.snapshot_dir, cfg.label)
    oldest_due = pd.Timestamp.now() - pd.DateOffset(months=min(evaluate_mod.HORIZONS_MONTHS))
    if rescore:  # today's method replaces the stored scores on every archived date
        snapshots = dict(sorted((snapshots | rescore(cfg, snapshots, oldest_due)).items()))
    quality_history(cfg)  # instant: on the history in the cache, no snapshots or prices needed
    due = [d for d in snapshots if d + pd.DateOffset(months=min(evaluate_mod.HORIZONS_MONTHS)) <= pd.Timestamp.now()]
    if not due:
        first = f"; the first was taken {min(snapshots):%Y-%m-%d}" if snapshots else ""
        log.info("No '%s' snapshot is %d months old yet%s. Every `fq rank` saves one.", cfg.label,
                 min(evaluate_mod.HORIZONS_MONTHS), first)  # fmt: skip
        return
    tickers = sorted({t for d in due for t in snapshots[d]["Ticker"]})
    log.info("Evaluating %d snapshots (%d tickers)", len(due), len(tickers))
    # The market (`evaluate.MARKET`, USD) comes in the same batch.
    prices = fetch_mod.total_return_history([*tickers, evaluate_mod.MARKET], min(due) - pd.Timedelta(days=7))
    # Quote currency per ticker: the snapshots keep it; older ones fall back to the shared cache.
    currencies = {}
    if cfg.raw_path.exists():
        raw = fetch_mod.load_raw(cfg.raw_path)
        if "currency" in raw.columns:
            currencies = dict(zip(raw["Ticker"], raw["currency"], strict=True))
    for d in due:
        if "currency" in snapshots[d].columns:
            currencies |= dict(zip(snapshots[d]["Ticker"], snapshots[d]["currency"], strict=True))
    needed = {"GBP" if c == "GBp" else c for t, c in currencies.items() if t in tickers and c and c != "USD"}
    prices = evaluate_mod.to_usd(prices, currencies, {c: fx._usd_history(c) for c in needed})
    published = evaluate_mod.load_published(cfg.snapshot_dir, cfg.label)
    lists, ic = evaluate_mod.evaluate({d: snapshots[d] for d in due}, prices, published=published)
    lists_path, ic_path = cfg.evaluation_paths
    lists.to_parquet(lists_path, index=False)
    ic.to_parquet(ic_path, index=False)
    stable = evaluate_mod.stability(snapshots)
    with pd.option_context("display.width", 160, "display.float_format", "{:.2f}".format):
        print(f"\nForward returns vs the median company and vs {evaluate_mod.MARKET} (%, USD, dividends "
                   f"included):\n{lists}")  # fmt: skip
        print(f"\nInformation coefficient (rank correlation with the forward return; IC_t Newey-West):\n{ic}")
        print(f"\nRank stability between consecutive snapshots (Spearman):\n{stable}")
    for r in stable[stable["Rank"] < evaluate_mod.STABLE_RANKS].itertuples():
        log.warning("Ranks of %s moved a lot since %s (Spearman %.2f, %d companies): a data break?",
                    f"{r.Snapshot:%Y-%m-%d}", f"{r.Previous:%Y-%m-%d}", r.Rank, r.N)  # fmt: skip


def load_benchmark_run(cfg: Settings) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The benchmark run as `rank_run` last saved it: (ranked, the benchmark it was scored against or None)."""
    if not cfg.ranked_path.exists():
        raise PipelineError(f"{cfg.ranked_path} not found; run `fq run -u benchmark` first.")
    ranked = pd.read_parquet(cfg.ranked_path)
    bench = pd.read_parquet(cfg.bench_path) if cfg.bench_path.exists() else None
    return ranked, bench


def grade_only(cfg: Settings, max_grades: int = 0, dry_run: bool = False, resynthesize_only: bool = False,
               report: bool = True, new_only: bool = False, check: bool = True, checks_only: bool = False,
               max_usd: float = 0.0) -> None:  # fmt: skip
    """`fq grade`: grades (or syntheses) alone, then the checks of the numbers (`check_companies`, unless `check` is
    off; `checks_only` skips the grading), then the site again from the cache when something changed. Without a
    cap it grades in waves: new grades move companies onto the lists filled from graded names (Cheapest, Best businesses),
    which are then due themselves, so the lists are recomputed and graded again until a wave changes nothing, at most
    `GRADE_WAVES`. A cap (`max_grades`, also the checks' cap) or `dry_run` is one wave. `max_usd` (0 = none) is one
    hard cap in USD over the grades and checks of every wave (`grading.Budget`, calls in flight counted)."""
    ranked, bench = load_benchmark_run(cfg)
    budget = grading.Budget(max_usd, wait=True) if max_usd > 0 else None
    waves = 1 if (max_grades or dry_run or resynthesize_only) else GRADE_WAVES
    checking = (check or checks_only) and not resynthesize_only
    changed = 0
    # Each wave grades, then checks (Nov 9, 2026): a failed check makes the score lists walk further down, onto
    # companies due in turn, so a wave repeats until it changes nothing.
    for _ in range(waves):
        n = 0
        if not checks_only:
            h = Highlights.compute(ranked, cfg, bench)  # reads the grades saved so far
            n += grade_companies(cfg, ranked, h, max_grades=max_grades, dry_run=dry_run,
                                 resynthesize_only=resynthesize_only, new_only=new_only, budget=budget)  # fmt: skip
        if checking:
            h = Highlights.compute(ranked, cfg, bench)  # who is checked follows the grades just made
            n += check_companies(cfg, ranked, h, max_checks=max_grades, dry_run=dry_run, budget=budget)
        changed += n
        if not n or checks_only:
            break
    if budget is not None:
        log.info("Grades and checks spent $%.2f of the $%.2f cap", budget.spent, budget.cap)
    if changed and report:
        write_report(cfg, offline=True)


def hopeless(todo: list[str], frame: pd.DataFrame, ranked: pd.DataFrame, values: pd.DataFrame, grades: pd.DataFrame,
             checks: pd.DataFrame, now: pd.Timestamp) -> set[str]:  # fmt: skip
    """The due companies a valuation cannot put on the Margin of safety list, so it is not paid for: a failed earnings
    check, or no margin after the guards from an answer due again only because the prompt changed or a newer twelve
    months came in (Dec 6, 2026: the guards re-read the record, TTM included, at every report, so a quarter is priced
    without a call; a new annual report, grade or check still asks again)."""
    rows = frame.drop_duplicates("Ticker").set_index("Ticker")
    failed = rows.get("Check_Earnings_Pass", pd.Series(dtype=object)).map(lambda v: v is False or v == False)  # noqa: E712
    out = {t for t in todo if t in failed.index and bool(failed[t])}
    if not values.empty:
        ttm = ranked.drop_duplicates("Ticker").set_index("Ticker").get("PeriodEnd_TTM", pd.Series(dtype=object))
        latest = pd.to_datetime(values["Ticker"].map(ttm), errors="coerce")
        still = values.assign(
            Value_Hash=grading.value_hash(),
            TTM_End=latest.where(latest.notna(), pd.to_datetime(values["TTM_End"], errors="coerce")),
        )
        only_prompt = set(todo) - set(grading.values_due(todo, ranked, still, grades, checks, now))
        mos = pd.to_numeric(rows.reindex(columns=["MoS"])["MoS"], errors="coerce")
        worth = pd.to_numeric(rows.reindex(columns=["IV"])["IV"], errors="coerce")
        out |= {t for t in only_prompt if t in mos.index and (mos[t] <= 0 or worth[t] <= 0)}
    return out


def value_only(cfg: Settings, max_usd: float, max_n: int = 0, dry_run: bool = False, report: bool = True,
               tickers: list[str] | None = None) -> int:  # fmt: skip
    """`fq value`: the intrinsic values (`grading.run_values`) of the companies that pass a list's grade and check
    (`Highlights.value_pool`; `tickers` keeps only those of them), where due, never past `max_usd`; then the site from
    the cache. Alone, never part of `fq run`: a price refresh spends nothing. Returns how many were valued."""
    ranked, bench = load_benchmark_run(cfg)
    h = Highlights.compute(ranked, cfg, bench)
    pool = h.value_pool()
    path, now = cfg.data_dir / "intrinsic.parquet", pd.Timestamp.now()
    grades = grading.load(cfg.data_dir / "grades.parquet")
    checks = grading.load_checks(cfg.data_dir / "checks.parquet")
    if tickers:
        outside = [t for t in tickers if t not in pool]
        if outside:
            log.warning("Not in the pool, not valued: %s", ", ".join(outside))
        pool = [t for t in tickers if t in pool]
    values = grading.load_values(path)
    todo = grading.values_due(pool, ranked, values, grades, checks, now)
    skip = hopeless(todo, h.frame, ranked, values, grades, checks, now)
    if skip:
        log.info("%d not asked again (no margin after the guards, or a failed earnings check)", len(skip))
    todo = [t for t in todo if t not in skip]
    todo = todo[:max_n] if max_n else todo
    log.info("Intrinsic values: %d companies pass a list, %d due, est. $%.2f, cap $%.2f", len(pool), len(todo),
             grading.estimate_values_usd(len(todo), now), max_usd)  # fmt: skip
    if dry_run or not todo:
        return 0
    done = len(grading.run_values(todo, ranked, grades, checks, path, max_usd))
    if done and report:
        write_report(cfg, offline=True)
    return done


def research_only(cfg: Settings, tickers: list[str], book: list[str], max_usd: float, value: bool = True,
                  dry_run: bool = False) -> dict:  # fmt: skip
    """`fq research`: the moat and management grade, the checks of the numbers and the intrinsic values of named
    companies, where missing or due, whether or not a list shows them, never past `max_usd` (one `grading.Budget`
    over all three, calls in flight counted). Every company gets the earnings check; those in `book` get the book
    check too. Values follow the pipeline's own rule: none after a failed earnings check (`hopeless`). The site is
    not rebuilt. Asked by the `outperform-15y` skill for a company whose verdict lacks this research (user, Dec 12,
    2026). Returns what was made and spent, in USD."""
    ranked, bench = load_benchmark_run(cfg)
    known = set(ranked["Ticker"])
    missing = [t for t in tickers if t not in known]
    if missing:
        log.warning("Not in the ranked benchmark, skipped: %s", ", ".join(missing))
    tickers = [t for t in dict.fromkeys(tickers) if t in known]
    now = pd.Timestamp.now()
    grades_path, checks_path, values_path = (cfg.data_dir / f for f in ("grades.parquet", "checks.parquet",
                                                                          "intrinsic.parquet"))  # fmt: skip
    g_todo = grading.due(tickers, ranked, grading.load(grades_path), now)
    pairs = [(t, grading.EARNINGS) for t in tickers] + [(t, grading.BOOK) for t in book if t in tickers]
    c_todo = grading.checks_due(pairs, ranked, grading.load_checks(checks_path), now)
    v_due = set(grading.values_due(tickers, ranked, grading.load_values(values_path), grading.load(grades_path),
                                   grading.load_checks(checks_path), now))  # fmt: skip
    v_n = len(v_due | set(g_todo) | {t for t, _ in c_todo}) if value else 0  # a new grade or check makes it due
    est = (grading.estimate_usd(len(g_todo), now) + grading.estimate_checks_usd(len(c_todo), now)
           + grading.estimate_values_usd(v_n, now))  # fmt: skip
    log.info("Research for %s: %d grades, %d checks due, values %s; est. at most $%.2f, cap $%.2f", ", ".join(tickers),
             len(g_todo), len(c_todo), "if due" if value else "off", est, max_usd)  # fmt: skip
    out = {"grades": 0, "checks": 0, "values": 0, "spent_usd": 0.0, "estimate_usd": est}
    if dry_run or not tickers:
        return out
    budget = grading.Budget(max_usd, wait=True)
    spent = 0.0
    if g_todo:
        try:
            new = grading.run(g_todo, ranked, grades_path, budget=budget)
            out["grades"], spent = len(new), spent + (float(new["Cost_USD"].sum()) if len(new) else 0.0)
        except grading.BudgetSpent as exc:
            log.warning("Grades stopped at the cap: %s", exc)
    if c_todo:
        h = Highlights.compute(ranked, cfg, bench)
        rows = h.frame.drop_duplicates("Ticker").set_index("Ticker", drop=False)
        periods = report_periods(h.frame, cfg)
        notes = {t: check_notes(rows.loc[t], cfg, periods) for t in {t for t, _ in c_todo} if t in rows.index}
        try:
            new = grading.run_checks(c_todo, ranked, notes, checks_path, budget=budget)
            out["checks"], spent = len(new), spent + (float(new["Cost_USD"].sum()) if len(new) else 0.0)
        except grading.BudgetSpent as exc:
            log.warning("Checks stopped at the cap: %s", exc)
    left = max_usd - max(budget.spent, spent)
    if value and left > 0:
        grades, checks = grading.load(grades_path), grading.load_checks(checks_path)
        values = grading.load_values(values_path)
        v_todo = grading.values_due(tickers, ranked, values, grades, checks, now)
        h = Highlights.compute(ranked, cfg, bench)  # the checks just made
        skip = hopeless(v_todo, h.frame, ranked, values, grades, checks, now)
        v_todo = [t for t in v_todo if t not in skip]
        if skip:
            log.info("Not valued (failed earnings check, or no margin after the guards): %s", ", ".join(sorted(skip)))
        if v_todo:
            try:
                new = grading.run_values(v_todo, ranked, grades, checks, values_path, left)
                out["values"], spent = len(new), spent + (float(new["Cost_USD"].sum()) if len(new) else 0.0)
            except grading.BudgetSpent as exc:
                log.warning("Values stopped at the cap: %s", exc)
    out["spent_usd"] = round(spent, 4)
    log.info("Research made %d grades, %d checks, %d values for $%.2f", out["grades"], out["checks"], out["values"],
             spent)  # fmt: skip
    return out


def forward_only(cfg: Settings, offline: bool = False) -> None:
    """`fq forward`: the backward and forward test alone (freeze once, add the month-ends passed, write forward.html)."""
    ranked, bench = load_benchmark_run(cfg)
    fw = forward_step(cfg, ranked, Highlights.compute(ranked, cfg, bench), offline)
    if fw is None:
        print(f"Not started yet: placeholder written to {build_placeholder(cfg.site_dir).resolve()}")
        return
    cohort, ledger, live = fw
    print(f"\nOpen {build_forward(cfg.site_dir, cohort, ledger, live=live).resolve()}")


def fetch_holders_run(sel: Selection, cfg: Settings, every: bool = False, max_n: int = 0, force: bool = False) -> int:
    """`fq holders`: the largest holders alone into the cache (`holder_targets`, none younger than
    `HOLDERS_FRESH_DAYS` unless `force`, at most `max_n` when above 0). Returns how many companies were fetched."""
    if not cfg.raw_path.exists():
        raise PipelineError(f"{cfg.raw_path} not found; run `fq fetch` first.")
    raw = fetch_mod.load_raw(cfg.raw_path)
    todo = holder_targets(sel, cfg, raw, every)
    if not force and "Holders_At" in raw.columns:
        at = pd.to_datetime(raw.set_index("Ticker")["Holders_At"], errors="coerce")
        fresh = set(at[at >= pd.Timestamp.now().normalize() - pd.Timedelta(days=HOLDERS_FRESH_DAYS)].index)
        todo = [t for t in todo if t not in fresh]
    if max_n > 0:
        todo = todo[:max_n]
    log.info("Holders to fetch: %d companies", len(todo))
    if todo:
        fetch_mod.fetch_holders(raw, todo, cfg, save_to=cfg.raw_path)
    return len(todo)


def seed_archive(cfg: Settings, batch: int = 2000) -> tuple[int, int]:
    """Fill the archive of annual statements (`fq.statements`) with the years already in hand: the dated copies of
    the cache in `data/snapshots/raw/` (oldest first) and `raw.parquet` last, so a later copy's value of a period
    wins (a restatement) and `First_Seen` is the earliest copy holding it. What a company's archive already has from
    Yahoo itself is kept (`merge(..., overwrite=False)`). Run once (Dec 4, 2026): companies whose oldest year Yahoo
    dropped since the first copy (October) get it back. Returns (companies written, rows added)."""
    from fq import settings as S
    from fq import statements

    sources = [p for p in sorted((cfg.data_dir / "snapshots" / "raw").glob("*.parquet"))
               if pd.notna(pd.to_datetime(p.stem, format="%Y-%m-%d", errors="coerce"))]  # fmt: skip
    if cfg.raw_path.exists():
        sources.append(cfg.raw_path)
    if not sources:
        raise PipelineError(f"Nothing to seed from: no {cfg.raw_path} and no copies in data/snapshots/raw/")
    concepts = {"income": S.CONCEPTS_INCOME, "balance": S.CONCEPTS_BALANCE, "cashflow": S.CONCEPTS_CASHFLOW}
    wanted = {"Ticker", "Fin_Rate", "financialCurrency", "CapEx_Estimated", "Share_Basis_Ratio", "Share_Class_Factor"}
    for p in cfg.annual_years:
        wanted |= {f"PeriodEnd_{p}", *(f"{c}_{p}" for names in concepts.values() for c in names)}

    def read(path: Path) -> pd.DataFrame:
        import pyarrow.parquet as pq

        have = set(pq.read_schema(path).names)
        return pd.read_parquet(path, columns=sorted(wanted & have))

    tickers = sorted({t for path in sources for t in read(path)["Ticker"].dropna()})
    log.info("Seeding the statement archive for %d companies from %d cached copies", len(tickers), len(sources))
    written = added = 0
    for i in range(0, len(tickers), batch):
        chunk = set(tickers[i : i + batch])
        seed = statements.empty()
        for path in sources:
            frame = read(path)
            day = pd.Timestamp(path.stem) if path != cfg.raw_path else pd.Timestamp.now()
            rows = statements.seed_from_rows(frame[frame["Ticker"].isin(chunk)], concepts, cfg.annual_years,
                                             S.SHARE_COUNT_CONCEPTS, day, f"seed:{path.stem}")  # fmt: skip
            seed = statements.merge(seed, rows)
        for ticker, rows in seed.groupby("Ticker", sort=False):
            old = statements.load(cfg.data_dir, ticker)
            merged = statements.merge(old, rows, overwrite=False)
            if len(merged) > len(old):
                statements.save(cfg.data_dir, ticker, merged)
                written += 1
                added += len(merged) - len(old)
        log.info("  %d / %d companies", min(i + batch, len(tickers)), len(tickers))
    return written, added
