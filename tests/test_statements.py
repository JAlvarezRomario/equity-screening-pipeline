"""The archive of annual statements: Yahoo's dropped years are kept and put back, nothing is ever deleted."""

from dataclasses import replace

import numpy as np
import pandas as pd

from conftest import make_raw
from fq import fetch, pipeline, statements
from fq import settings as S

DAY1, DAY2 = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-01")


def yahoo(ends: list[str], revenue: list[float], extra: dict[str, list[float]] | None = None) -> pd.DataFrame:
    """A Yahoo statement frame: rows = items, columns = period ends, newest first."""
    data = {"Total Revenue": revenue, **(extra or {})}
    return pd.DataFrame(data, index=pd.to_datetime(ends)).T


def test_to_long_leaves_out_empty_cells():
    frame = yahoo(["2025-12-31", "2024-12-31"], [10.0, np.nan], {"Net Income": [1.0, 0.5]})
    long = statements.to_long("A", "income", frame, "EUR", DAY1)
    assert len(long) == 3 and set(long["Currency"]) == {"EUR"}
    assert long["PeriodEnd"].min() == pd.Timestamp("2024-12-31")


def test_merge_takes_restatements_and_never_drops():
    old = statements.to_long("A", "income", yahoo(["2025-12-31", "2021-12-31"], [10.0, 6.0]), "EUR", DAY1)
    new = statements.to_long("A", "income", yahoo(["2026-12-31", "2025-12-31"], [12.0, 10.5]), "EUR", DAY2)
    merged = statements.merge(old, new).set_index("PeriodEnd")
    assert len(merged) == 3  # 2021 is kept though Yahoo no longer serves it
    assert merged.loc["2025-12-31", "Value"] == 10.5  # Yahoo's restatement wins
    assert merged.loc["2025-12-31", "First_Seen"] == DAY1 and merged.loc["2025-12-31", "Last_Seen"] == DAY2
    assert merged.loc["2021-12-31", "Value"] == 6.0


def test_a_seed_only_fills_gaps():
    have = statements.to_long("A", "income", yahoo(["2025-12-31"], [10.0]), "EUR", DAY2)
    seed = statements.to_long("A", "income", yahoo(["2025-12-31", "2020-12-31"], [9.0, 5.0]), "EUR", DAY1, "seed")
    merged = statements.merge(have, seed, overwrite=False).set_index("PeriodEnd")
    assert merged.loc["2025-12-31", "Value"] == 10.0 and merged.loc["2020-12-31", "Value"] == 5.0


def test_extend_puts_back_dropped_years_and_fills_empty_cells():
    served = yahoo(["2026-12-31", "2025-12-31"], [12.0, np.nan], {"Net Income": [2.0, 1.0]})
    archived = statements.to_long(
        "A", "income",
        yahoo(["2027-12-31", "2026-06-30", "2025-12-31", "2021-12-31"], [99.0, 50.0, 10.0, 6.0]),
        "EUR", DAY1,
    )  # fmt: skip
    out, touched = statements.extend(served, archived)
    assert list(out.columns) == list(pd.to_datetime(["2026-12-31", "2025-12-31", "2021-12-31"]))
    assert out.loc["Total Revenue", pd.Timestamp("2025-12-31")] == 10.0  # an empty cell filled
    assert out.loc["Total Revenue", pd.Timestamp("2026-12-31")] == 12.0  # Yahoo's value kept
    assert out.loc["Net Income", pd.Timestamp("2025-12-31")] == 1.0
    assert out.loc["Total Revenue", pd.Timestamp("2021-12-31")] == 6.0  # a dropped year back
    assert touched == ["2021-12-31"]  # only a year restored whole; never a newer one or a half-year beside one


def test_extend_leaves_a_failed_download_empty():
    archived = statements.to_long("A", "income", yahoo(["2021-12-31"], [6.0]), "EUR", DAY1)
    out, touched = statements.extend(pd.DataFrame(), archived)
    assert out.empty and touched == []


def test_another_currency_is_not_mixed_in():
    archived = pd.concat([
        statements.to_long("A", "income", yahoo(["2021-12-31"], [6.0]), "EUR", DAY1),
        statements.to_long("A", "balance", yahoo(["2021-12-31"], [6.0]), "USD", DAY1),
    ])  # fmt: skip
    assert len(statements.rows_for(archived, "income", "EUR")) == 1
    assert statements.rows_for(archived, "income", "USD").empty


def test_the_extended_record_fills_the_slots_and_keeps_the_anchor(cfg):
    served = yahoo(["2026-12-31", "2025-12-31", "2024-12-31", "2023-12-31"], [14.0, 13.0, 12.0, 11.0])
    archived = statements.to_long("A", "income", yahoo(["2022-12-31", "2021-12-31"], [10.0, 9.0]), "EUR", DAY1)
    out, _ = statements.extend(served, archived)
    anchor = fetch._annual_anchor(out)
    assert anchor == pd.Timestamp("2026-12-31")
    slots = fetch.annual_slots(fetch._by_date(out), cfg.n_years, anchor)
    assert slots["Y4"] == pd.Timestamp("2022-12-31") and len(slots) == cfg.n_years  # 2021 kept, not yet read


def test_a_wider_window_fills_from_the_archive(cfg):
    """Years from now the archive holds more reports than Yahoo serves; a larger `n_years` reads them, one per slot."""
    wide = replace(cfg, n_years=8)
    served = yahoo(["2030-12-31", "2029-12-31", "2028-12-31", "2027-12-31"], [14.0, 13.0, 12.0, 11.0])
    kept = [f"{year}-12-31" for year in range(2026, 2021, -1)]  # five years Yahoo no longer serves
    archived = statements.to_long("A", "income", yahoo(kept, [10.0, 9.0, 8.0, 7.0, 6.0]), "EUR", DAY1)
    out, touched = statements.extend(served, archived)
    anchor = fetch._annual_anchor(out)
    slots = fetch.annual_slots(fetch._by_date(out), wide.n_years, anchor)
    assert anchor == pd.Timestamp("2030-12-31")  # the archive never makes a newer Y0
    assert list(slots) == [f"Y{k}" for k in range(8)]
    assert len(touched) == 5  # all five put back
    assert slots["Y7"] == pd.Timestamp("2023-12-31")  # 2022, the ninth report, is kept but not yet read
    assert len(fetch.annual_slots(fetch._by_date(out), cfg.n_years, anchor)) == 5  # the scores still read five


def test_save_and_load_round_trip(tmp_path):
    rows = statements.to_long("BRK-B", "income", yahoo(["2025-12-31"], [10.0]), "USD", DAY1)
    statements.save(tmp_path, "BRK-B", rows)
    assert statements.load(tmp_path, "BRK-B")["Value"].tolist() == [10.0]
    assert statements.load(tmp_path, "OTHER").empty


def test_seed_undoes_the_cache_conversions(cfg):
    raw = make_raw(cfg, n=1)
    raw["financialCurrency"], raw["Fin_Rate"] = "EUR", 1.25
    raw["Share_Basis_Ratio"], raw["CapEx_Estimated"] = 4.0, "Y1"
    raw["Ordinary Shares Number_Y0"] = 1e8  # cache: Yahoo's 4e8 ordinary shares / 4 (ADR basis)
    raw["Capital Expenditure_Y1"] = -5.0
    seed = statements.seed_from_rows(raw, {"income": S.CONCEPTS_INCOME, "balance": S.CONCEPTS_BALANCE,
                                           "cashflow": S.CONCEPTS_CASHFLOW}, cfg.annual_years,
                                     S.SHARE_COUNT_CONCEPTS, DAY1, "seed")  # fmt: skip
    y0 = pd.Timestamp(raw.loc[0, "PeriodEnd_Y0"])
    y1 = pd.Timestamp(raw.loc[0, "PeriodEnd_Y1"])
    rev = seed[(seed["Item"] == "Total Revenue") & (seed["PeriodEnd"] == y0)]
    assert np.isclose(rev["Value"].iloc[0], raw.loc[0, "Total Revenue_Y0"] / 1.25)  # back in euros
    assert rev["Statement"].iloc[0] == "income" and rev["Currency"].iloc[0] == "EUR"
    shares = seed[(seed["Item"] == "Ordinary Shares Number") & (seed["PeriodEnd"] == y0)]
    assert shares["Value"].iloc[0] == 4e8  # Yahoo's count again; no rate on a count
    assert seed[(seed["Item"] == "Capital Expenditure") & (seed["PeriodEnd"] == y1)].empty  # a proxy, left out


def test_a_seeded_split_adjusted_count_is_not_split_again():
    row = {"sharesOutstanding": 2e9, "Ordinary Shares Number_Y4": 1.98e9}  # already on today's basis
    fetch._apply_splits(row, {"Y4": 2.0}, "A")
    assert row["Ordinary Shares Number_Y4"] == 1.98e9


def test_seed_archive_from_the_cache_and_its_copies(cfg):
    old = make_raw(cfg, n=2, latest_end="2024-12-31")
    new = make_raw(cfg, n=2, latest_end="2025-12-31")
    for frame in (old, new):
        frame["financialCurrency"], frame["Fin_Rate"] = "USD", 1.0
    (cfg.data_dir / "snapshots" / "raw").mkdir(parents=True)
    old.to_parquet(cfg.data_dir / "snapshots" / "raw" / "2026-10-20.parquet")
    new.to_parquet(cfg.raw_path)
    written, added = pipeline.seed_archive(cfg)
    assert written == 2 and added > 0
    rows = statements.load(cfg.data_dir, new.loc[0, "Ticker"])
    ends = sorted(rows.loc[rows["Item"] == "Total Revenue", "PeriodEnd"].unique())
    assert len(ends) == cfg.n_years + 1  # the copy's oldest year, which the newer cache no longer holds
    assert pipeline.seed_archive(cfg) == (0, 0)  # a second seed adds nothing
