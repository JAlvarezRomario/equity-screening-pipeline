# Method: what outperform-15y takes from the framework, and how to read the pipeline

## The return identity (the framework's, kept)
15-year USD total return ≈ (1 + per-share owner-earnings growth) × (exit multiple / entry multiple)^(1/15)
× (1 + dividend yield × (1 − withholding)) × (1 + FX drift) − 1.

Over 15 years the change in multiple is damped: going from 8x to 16x adds 4.7 points a year, and going from 28x to
15x takes off 4.1. So **multiple expansion rarely rescues a shrinking business, and quality cannot rescue an excessive
entry multiple.** Two kinds of business win: compounders (high ROIC with a long runway for reinvestment) and
cannibals (modest growth plus heavy buybacks at low multiples). `returns.py` computes this as an IRR of per-share cash
flows, which is the same identity without the approximation.

## The S&P 500 side
The index's 15-year return is computed from today's starting point (`sp500.json`), not from its past record. At the
Nov 25, 2026 inputs (P/E 24.5, yield 1.4%) the bear, base and bull cases give 4.3%, 7.2% and 9.1% before
withholding, and about 4.1%, 7.0% and 8.9% after the 15% a foreign holder bears in a UCITS fund. The bar is
**S&P base + 4 points**, with the bear case at most 1 point below the S&P base. This replaces the framework's fixed
13–15%: it moves with the index and still asks for a wide edge (+4 points a year is about 1.75x the wealth after 15
years).

## Kept from the framework
- Owner earnings per share are the unit, not EPS or EBITDA. The pipeline's `Owner_Earnings` already reflects the
  framework's adjustments: free cash flow after all capex, stock pay, lease payments and interest, with only the capex
  and working capital that bought growth added back.
- The Year-10 gate: base case ≥ about 1.5x today's owner earnings per share in real USD, and bear ≥ about 0.85x. A
  business that shrinks rarely beats the index over 15 years, even when bought at 5–6x.
- Forensic kill switches before any story is told.
- Growth has to be funded: growth = reinvestment rate × ROIIC. Growth only creates value when ROIIC is above the cost
  of capital.
- Capital allocation per share (Thorndike): share count, buybacks against dilution, M&A discipline (compare ROIC with
  `ROIC_Ex_Goodwill`: a wide gap means acquisitions were paid for richly).
- Blind to the price until the appraisal is written, and all the arithmetic in code.
- Cross-border frictions: statutory withholding (one yardstick for every reader, as the site uses) and FX drift by
  relative PPP.

## Dropped or simplified, and why
- Filing APIs, scrubbers, entity anonymisation: the pipeline already holds about 10 years of checked statements, and
  its grade and check reports were written blind to the price.
- PreToolUse hooks and the SHA-256 lock: two scripts (dossier, then reveal), with the reveal storing the appraisal's
  hash, are enough for one analyst.
- Recomputing Beneish and Altman: the pipeline has `Beneish_M`, `Altman_Z`, `Accruals` and the `Distress` flag.
- The fixed-point dilution solver: the pipeline's share count is the statement count, and SBC is already charged in
  owner earnings. Name large option or convertible overhangs in the risks if the reports mention them.
- Tiered margins of safety (30, 40 or 50%): replaced by the bear case having to roughly match the index, plus the
  probability of beating it by 4 points.

## Reading the pipeline's columns (all price-free in the dossier)
| Dossier line | Column | How to use it |
|---|---|---|
| Normal owner earnings | `intrinsic.facts()["cap"]` | Starting point: the lower of the record's normal level (median for a spike or a cyclical) and the earnings check's normal year. |
| OE per share record | `Owner_Earnings_<P>` / `Ordinary Shares Number_<P>` | A TTM far above the years before it is often working capital or a one-off; do not start from it. |
| ROIC normal / ex-goodwill | `ROIC_Norm`, `ROIC_Ex_Goodwill` | Over about 15% sustained suggests a moat; a gap between them points to acquisitions. |
| ROIIC | `Incremental_ROIC` | Return on new capital; it caps the growth that is worth paying for. |
| Per-share growth | `Per_Share_Compounding`, `Revenue_Per_Share_CAGR` | The record, not the forecast; check how steady it is (`Owner_Smoothness` in the facts). |
| Share count | `Share_Reduction_Rate`, `Shares_Change_10Y` | Cannibal (shrinking) or diluter. |
| Beneish | `Beneish_M` | Above −1.78 needs a look at receivables and gross margin in the statements. |
| Altman Z | `Altman_Z` | Book-equity form; read it with net debt / EBIT and coverage. |
| Accruals, FCF conversion | `Accruals`, `FCF_Conversion` | Profits that do not turn into cash. |
| Leverage | `NetDebt_to_EBIT`, `Interest_Coverage` | Quality cuts the rank above 4x (moderate) and 6x (severe). |
| Peak margin | `Peak_Margin_Ratio` (facts), `Peak_Margin` flag | A margin above its normal level: start from the normal level. |
| Cyclical | flag in the facts | Use mid-cycle earnings, and a lower exit multiple. |
| Grades | moat and management /5, both reports, synthesis | Qualitative evidence, written blind to the price: read them, but form your own view. |
| Earnings check | topics: Cycle, One-offs and accounting, AI and robotics, cash | A "fail" on AI or one-offs weighs heavily on the business gate. |

## Probabilities: what they mean
`simulate` draws each side's assumptions together (one draw for the stock, an independent one for the index) from a
two-piece normal through bear (P10), base (median) and bull (P90). The probability is only as good as the three cases:
it turns their spread into a single number. It is not a frequency measured from history. The stock and the index are
drawn independently, which overstates how widely the gap between them spreads when the stock moves with the market.

## The NAV lens (added Dec 10, 2026, after Brookfield)
The first Brookfield appraisal valued BN only on owner earnings. The consolidated figures carried 100% of
subsidiaries' non-recourse debt, capex and depreciation while BN owns about 40% of them, giving $0.19 a share and
a 2.8% ROE. The parent's distributable earnings existed only as the earnings check's estimate, which it drew from
memory. The appraisal discounted that estimate, failed the circle-of-competence test, and used NAV only as a
cross-check. For a holding that was the wrong instrument: what such a company compounds is net asset value per share.

- **Engine:** the same IRR engine. The start is NAV per share; growth is NAV per share growth; `payout` is
  dividends / NAV; the exit is price / NAV in year 15. 15-year return ≈ NAV growth + dividend yield on price +
  (exit P/NAV / today's P/NAV)^(1/15) − 1.
- **Anchors:** the bear case starts at reported common book per share (preferred out), or at the book check's
  "if closed" figure when that is lower. The base case starts at the book check's going-concern NAV. Each step from
  book to that NAV is a named bridge item (for example, an asset manager stake carried near zero, haircuts on
  real-estate marks, tax on gains). The memo names each one and whether it comes from the statements or from the
  model's estimate.
- **Growth:** anchor on "book value per share plus dividends, yearly growth" in the record, and on ROE × retention.
  A higher base needs a named reason, not management's target.
- **Exit P/NAV:** 1.0 by default. Opaque, levered or related-party-heavy holdings have long traded below NAV, so use
  about 0.8–0.9 for them. Above 1.2 only for a NAV compounding above 12% with clean governance.
- **Which lens governs** is chosen blind (`primary_lens`). With `both`, the lower result decides. Choose `nav` when
  the earnings lens rests on figures that cannot be verified.
- **Brookfield, worked after its reveal (not blind):** at $43.18, with NAV at $27.3, growth of 9% and an exit at
  1.2x, the return was 7.7% a year. With 12% and 1.2x it was 10.7%. The bar was 10.96%. On distributable earnings
  of $2.02 at management's pace and a 20x exit, it was 12.1%. So the conclusion held, but the gap was much smaller
  than the earnings lens alone showed.

## The exit sensitivity (added the same day, after Microsoft)
The reveal prints the base IRR with the exit multiple scaled by 0.75, 1.5 and 2. Microsoft's verdict stood even if
its multiple doubled. When a verdict flips within that range, it rests on the exit assumption, and the memo must say
so.

## Cycles and growth capex (added Dec 10, 2026, after Warrior Met Coal)
The first HCC appraisal started from $3.00 a share. That was the lower of the record's $2.11 and the earnings
check's $3.79, both taken near a trough. Its growth path then declined from that low base, so the case was valued
at −3.8%. Two things were wrong:
- **The pipeline's owner earnings had not added back Blue Creek's growth capex.** It reads `Depreciation And
  Amortization`, and a miner reports only `Depreciation Amortization Depletion`, so `Growth_Capex` came out NaN and
  owner earnings equalled raw FCF while about $1bn was spent on a new mine. The pipeline stays as it is (the user's
  decision). The dossier adds back capex above D&A wherever the pipeline added none, except for holdings, whose
  group capex is not the parent's.
- **A cyclical was started at its trough.** For a cyclical the reasoning is the method (SKILL.md step 2b): where the
  cycle stands today, the capacity step, the cost-curve position at the trough, and what 15 years of the cycle and
  of demand may bring. From that, the start is the through-cycle level at today's capacity. Booms count through that
  average and through variable payouts (specials), not through a guessed timing.

**After the reveal (not blind):** with a through-cycle start of $6.50 and the decline kept, HCC's base was 1.4%; on
the user's case of $9.00 (Blue Creek at full run-rate, demand holding) it was 6.3%, against a bar of 10.96%. The
conclusion held, but the gap was far smaller than the blind run showed.

## Using more of the benchmark (Dec 10, 2026, user's choices)
The dossier read the same price-free package as the pipeline's value passes, but left three sources unused before the
reveal, and the reveal showed little price-aware context. The skill stays in two phases, blind until the appraisal is
written: the live price at the reveal already gives an up-to-date price, and seeing it earlier is how growth and exit
assumptions drift toward justifying it.
- **The pipeline's AI value passes** (`data/intrinsic.parquet`, appraiser and sceptic; written blind, already paid
  for): their words go in the dossier (case, what breaks it, risk marks with reasons, trap marks); their figures
  (cases, values, rates) only at the reveal, beside this appraisal's, so they inform without anchoring the numbers.
- **The outside view** (price-free columns of `ranked_benchmark.parquet`, an allowlist; the yield percentiles stay
  out): Quality score, rank and percentiles within the scoring group, and P10 / P50 / P90 of per-share growth, ROIC
  and margins for the industry peers (sector below 15) and for companies within ±5 points of ROIC. It is a check on
  optimism: a base growth above the peers' P90 needs a stated runway. The records span about 5 years (the statement
  archive began Dec 4, 2026), so they bound the first five years, not fifteen.
- **Data freshness** (same day, after a false alarm on KLAC: its price looked out of line with the AI values; Yahoo
  showed a 10-for-1 split on Jun 12, 2026 that the pipeline had already applied). The dossier asks Yahoo for
  price-free facts (splits, the share count, the newest report dates) and flags what changed since the pipeline's
  fetch. The few searches go to those flags first. The reveal warns when the live price is more than 25% from the
  stored one, the sign of a split the pipeline has not yet seen. Missing or stale pipeline output never blocks a
  verdict; it is named as pending in the memo.
- **After the reveal**: each AI pass by case against the price, peers' price / owner earnings and price / NAV today
  (a check on the exit chosen blind, never a reason to change it), the Value score and ranks, and the site lists.

## Skill refinements from pipeline audit (Dec 10, 2026)
- **NAV-lens simulation floor:** `returns.simulate` previously clamped every stock exit multiple to `>= 1.0`, truncating the left tail of NAV-lens appraisals (where bear P/NAV exits sit at `0.8x` or lower). `reveal.py` now passes `min_exit=0.2` for the `nav` lens and `1.0` for `earnings`.
- **Excess cash terminal cushion (`surplus_cash_ps_usd`):** net-cash companies (frequent on the `fq` lists, e.g., `CFX.L` and `6086.T`) were previously penalized on the earnings lens because `returns.py` ignored `Excess_Cash`. An optional `surplus_cash_ps_usd` field (earnings lens only, ignored on `nav`; dossier suggests 50% of `Excess_Cash / share` when management ≥ 3.5, 0% below, 0 for lenders/holdings, matching `intrinsic.py`) is added to Year-15 terminal value as a conservative, non-compounding cushion.
- **Dossier accuracy and signal:** fixed missing `%` / `pp` unit labels on `Accruals`, `SBC_to_Revenue`, `Equity_to_Assets`, `Gross_Profitability_Avg`, and `Gross_Margin_StdDev` and removed metrics duplicated by `grading.value_input`; `cycle_block` now uses `metrics.common._row_years` so overlapping `Y0` and `TTM` are not double-counted in averages; `outside_view_block` explicitly labels `Per_Share_Compounding` as real (US terms, R²-shrunk) for apples-to-apples comparison against nominal `g1_5`; added a price-free `dividend_record` summary (unbroken regular years, 2009/2020/2015 recession falls, recent cuts); stdout defaults to compact mode (omitting `Report_1`/`Report_2` when `Synthesis` exists and passes agreed within <0.5; full dossier always saved to `.work/<T>_dossier.md`, or pass `--full`).
- **Reveal reconciliation:** `reveal.py` now prints `EPV_Per_Share_Yield` (after financing) and `Excess_Cash / share` alongside `Owner_Yield` (EV-based) so differences from the pipeline's rank are transparent.
