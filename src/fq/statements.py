"""The archive of annual statements: every annual report Yahoo has ever served for a company, kept after Yahoo
drops it (Dec 4, 2026, user's request: new years are added, old years are never removed).

Yahoo serves a rolling window of about five annual reports, and each full fetch rebuilds the cached row from that
window, so a new report pushed the oldest year out. The archive keeps one small parquet per company
(`data/statements/annual/<slug>.parquet`, one file per company so a fetch reads and writes only its own), in long
form: `Ticker, Statement, PeriodEnd, Item, Value, Currency, First_Seen, Last_Seen, Source`.

- Values are as Yahoo serves them: the reporting currency, no FX, no split or share-basis adjustment, Yahoo's own
  row names, every row. So the archive does not depend on `settings` (concepts, aliases, `SCHEMA_VERSION`) or on
  any rate, and a concept added later still finds its old years.
- `merge`: a value Yahoo serves again replaces the stored one (restatements); a period or row Yahoo stops serving
  stays. Nothing is ever deleted.
- `extend` puts the archived values back into Yahoo's statement frames before `fetch` reads them, so every rule of
  `fetch` (aliases, composites, the annual anchor, splits, FX per period) applies to the longer record unchanged.

No network and no side effects on import; `fetch.fetch_ticker` reads and writes a company's file, `seed_from_rows`
recovers the years already in hand from cached rows (`fq archive --seed`).
"""

import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = ("Ticker", "Statement", "PeriodEnd", "Item", "Value", "Currency", "First_Seen", "Last_Seen", "Source")
KEY = ["Ticker", "Statement", "PeriodEnd", "Item"]
STATEMENTS = ("income", "balance", "cashflow")
# An archived period this close to one Yahoo serves is the same fiscal year (a 52/53-week year, a moved year end):
# it never becomes a period of its own.
SAME_YEAR_DAYS = 183


def directory(data_dir: Path) -> Path:
    return Path(data_dir) / "statements" / "annual"


def _file_name(ticker: str) -> str:
    # The page slug rule (`report.links.slug`), repeated so the fetch layer does not import the site; the stored
    # `Ticker` column is checked on read, so two tickers with one file name cannot mix.
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", ticker) + ".parquet"


def path(data_dir: Path, ticker: str) -> Path:
    return directory(data_dir) / _file_name(ticker)


def empty() -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS})
    frame["Value"] = frame["Value"].astype(float)
    for c in ("PeriodEnd", "First_Seen", "Last_Seen"):
        frame[c] = pd.to_datetime(frame[c])
    return frame


def load(data_dir: Path, ticker: str) -> pd.DataFrame:
    """The company's archived rows (an empty frame when it has none)."""
    p = path(data_dir, ticker)
    if not p.exists():
        return empty()
    frame = pd.read_parquet(p)
    return frame[frame["Ticker"] == ticker].reset_index(drop=True)


def save(data_dir: Path, ticker: str, frame: pd.DataFrame) -> None:
    """Write the company's rows to a temporary file and rename it over the old one (a stopped run leaves it whole)."""
    p = path(data_dir, ticker)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    try:
        frame.loc[:, list(COLUMNS)].sort_values(KEY).to_parquet(tmp, index=False)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def to_long(ticker: str, statement: str, frame: pd.DataFrame, currency: str, today: pd.Timestamp,
            source: str = "yahoo") -> pd.DataFrame:  # fmt: skip
    """Yahoo's statement frame (rows = items, columns = period ends) as archive rows; empty cells are left out."""
    if frame is None or frame.empty:
        return empty()
    t = frame.T.copy()
    t.index = pd.to_datetime(t.index, errors="coerce")
    t = t[t.index.notna()]
    if t.empty:
        return empty()
    t.index.name = "PeriodEnd"
    t.columns = [str(c) for c in t.columns]
    long = t.reset_index().melt(id_vars="PeriodEnd", var_name="Item", value_name="Value")
    long["Value"] = pd.to_numeric(long["Value"], errors="coerce")
    long = long[long["Value"].notna() & np.isfinite(long["Value"])]
    day = pd.Timestamp(today).normalize()
    long = long.assign(Ticker=ticker, Statement=statement, Currency=currency, First_Seen=day, Last_Seen=day,
                       Source=source)  # fmt: skip
    long["PeriodEnd"] = pd.to_datetime(long["PeriodEnd"]).dt.tz_localize(None).dt.normalize()
    return long.loc[:, list(COLUMNS)].reset_index(drop=True)


def merge(archive: pd.DataFrame, new: pd.DataFrame, overwrite: bool = True) -> pd.DataFrame:
    """`archive` with `new` added. `overwrite`: a key in both takes `new`'s value, currency, source and `Last_Seen`
    (Yahoo's latest word on a period, a restatement); otherwise the archived one stays (a seed only fills gaps).
    `First_Seen` keeps the earlier date. No row of `archive` is ever dropped."""
    parts = [f for f in (archive, new) if f is not None and not f.empty]
    if not parts:
        return empty()
    if len(parts) == 1:
        return parts[0].loc[:, list(COLUMNS)].reset_index(drop=True)
    both = pd.concat([archive.loc[:, list(COLUMNS)], new.loc[:, list(COLUMNS)]], ignore_index=True)
    first = both.groupby(KEY, dropna=False)["First_Seen"].transform("min")
    both = both.assign(First_Seen=first)
    return both.drop_duplicates(KEY, keep="last" if overwrite else "first").reset_index(drop=True)


def extend(frame: pd.DataFrame, rows: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Yahoo's statement `frame` with the archived `rows` of the same statement and currency put back. Returns the
    frame and the period ends restored whole (ISO dates): years Yahoo no longer serves. Filled cells of a served
    year are not counted (Dec 5, 2026: seeded rows carry the concept's name where Yahoo serves an alias, so nearly
    every year was "filled" with the same figure).

    - A period Yahoo serves keeps every value it serves; only its empty or missing items are filled.
    - An archived period becomes a column only when it is older than Yahoo's newest one and not within
      `SAME_YEAR_DAYS` of a period Yahoo serves, so the archive never creates a newer latest year.
    - An empty `frame` (a failed download) is left empty: the archive alone must not pass for a fetch.
    """
    if frame is None or frame.empty or rows is None or rows.empty:
        return frame, []
    served = pd.to_datetime(frame.columns, errors="coerce")
    if served.tz is not None:
        served = served.tz_localize(None)
    valid = served[served.notna()]
    if valid.empty:
        return frame, []
    out = frame.copy()
    out.columns = served
    out = out.loc[:, out.columns.notna()]
    newest = valid.max()
    wide = rows.pivot_table(index="Item", columns="PeriodEnd", values="Value", aggfunc="last")
    touched = []
    for when in wide.columns:
        values = wide[when].dropna()
        if values.empty:
            continue
        if when in out.columns:
            have = out[when]
            gaps = [i for i in values.index if i not in out.index or pd.isna(have.get(i))]
            if not gaps:
                continue
            out = out.reindex(out.index.union(gaps))
            out.loc[gaps, when] = values[gaps].to_numpy()
            continue
        if when < newest and min(abs((when - v).days) for v in valid) >= SAME_YEAR_DAYS:
            out = out.reindex(out.index.union(values.index))
            out[when] = values.reindex(out.index)
            touched.append(f"{when:%Y-%m-%d}")
    out = out[sorted(out.columns, reverse=True)]
    return out, sorted(touched, reverse=True)


def relabel(archive: pd.DataFrame, wrong, right: str) -> pd.DataFrame:
    """`archive` with the rows tagged with any currency in `wrong` tagged `right`: Yahoo served the same numbers
    under a misreported currency (`universe.financial_currency_overrides`). No row is dropped."""
    wrong = {wrong} if isinstance(wrong, str) else set(wrong)
    wrong = {c for c in wrong if isinstance(c, str) and c} - {right}
    if archive is None or archive.empty or not wrong:
        return archive
    return archive.assign(Currency=archive["Currency"].where(~archive["Currency"].isin(wrong), right))


def rows_for(archive: pd.DataFrame, statement: str, currency: str) -> pd.DataFrame:
    """The archived rows of one statement in `currency` (a company that changed its reporting currency keeps its
    older years in the archive, but they are not mixed into the new currency's statements)."""
    if archive is None or archive.empty:
        return empty()
    keep = (archive["Statement"] == statement) & (archive["Currency"] == currency)
    return archive[keep]


def seed_from_rows(cached: pd.DataFrame, concepts: dict[str, list[str]], annual_years: list[str],
                   share_concepts: tuple[str, ...], day: pd.Timestamp, source: str) -> pd.DataFrame:  # fmt: skip
    """Archive rows recovered from cached rows (`raw.parquet` or a dated copy in `data/snapshots/raw/`): each
    `<concept>_<Yk>` back in the reporting currency (/ `Fin_Rate`), at its `PeriodEnd_<Yk>`, under the concept's
    name. `concepts` maps a statement to its concepts (`settings.CONCEPTS_*`).

    What the cache changed is undone or left out:
    - CapEx and free cash flow of the periods in `CapEx_Estimated` are a proxy, not a report: left out.
    - Share counts (`share_concepts`, never converted to USD): the ADR rescale (`Share_Basis_Ratio`) and the class
      units (`Share_Class_Factor`) are undone. Split adjustments stay: `fetch._apply_splits` keeps a count already on
      today's basis as it is.
    - Rows without `Fin_Rate` or `financialCurrency` are skipped (the currency would be a guess).
    """
    need = {"Ticker", "Fin_Rate", "financialCurrency"}
    if cached is None or cached.empty or not need <= set(cached.columns):
        return empty()
    base = cached.copy()
    base["Fin_Rate"] = pd.to_numeric(base["Fin_Rate"], errors="coerce")
    base = base[base["Fin_Rate"].gt(0) & base["financialCurrency"].map(lambda v: isinstance(v, str))
                & base["Ticker"].map(lambda v: isinstance(v, str))]  # fmt: skip
    if base.empty:
        return empty()
    ratio = base.get("Share_Basis_Ratio", pd.Series(np.nan, index=base.index)).map(_factor)
    units = base.get("Share_Class_Factor", pd.Series(np.nan, index=base.index)).map(_factor)
    estimated = base.get("CapEx_Estimated", pd.Series(None, index=base.index)).map(
        lambda v: {p.strip() for p in str(v).split(",")} if isinstance(v, str) else set()
    )
    statement_of = {c: s for s, names in concepts.items() for c in names}
    parts = []
    for period in annual_years:
        end_col = f"PeriodEnd_{period}"
        cols = {f"{c}_{period}": c for c in statement_of if f"{c}_{period}" in base.columns}
        if end_col not in base.columns or not cols:
            continue
        ends = pd.to_datetime(base[end_col], errors="coerce").dt.normalize()
        values = base[list(cols)].apply(pd.to_numeric, errors="coerce").rename(columns=cols)
        values.index = base.index
        long = values.stack().rename("Value").reset_index(level=1).rename(columns={"level_1": "Item"})
        long = long[np.isfinite(long["Value"])]
        long["PeriodEnd"] = ends.reindex(long.index).to_numpy()
        long = long[long["PeriodEnd"].notna()]
        shares = long["Item"].isin(share_concepts)
        rate = base["Fin_Rate"].reindex(long.index).to_numpy()
        factor = (ratio / units).reindex(long.index).to_numpy()
        long["Value"] = np.where(shares, long["Value"] * factor, long["Value"] / rate)
        proxy = long["Item"].isin(("Capital Expenditure", "Free Cash Flow")) & estimated.reindex(long.index).map(
            lambda e, p=period: p in e
        )
        long = long[~proxy]
        long["Ticker"] = base["Ticker"].reindex(long.index).to_numpy()
        long["Currency"] = base["financialCurrency"].reindex(long.index).to_numpy()
        long["Statement"] = long["Item"].map(statement_of)
        parts.append(long)
    if not parts:
        return empty()
    day = pd.Timestamp(day).normalize()
    out = pd.concat(parts, ignore_index=True).assign(First_Seen=day, Last_Seen=day, Source=source)
    return out.loc[:, list(COLUMNS)]


def _factor(value) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 1.0
    return f if np.isfinite(f) and f > 0 else 1.0
