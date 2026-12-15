# Method: what outperform-15y takes from the framework, and how to read the pipeline

Contents: the return identity · the bar · kept from the framework · the Year-10 gate: durability, not growth ·
dropped or simplified · reading the pipeline's columns · probabilities · the NAV lens · the exit sensitivity · cycles
and growth capex · the benchmark's other sources · surplus cash · buybacks · ruin · blindness and accountability. What changed when, and the cases behind it: `history-of-changes.md` (background only).

## The return identity (the framework's, kept)
15-year USD total return ≈ (1 + per-share owner-earnings growth) × (exit multiple / entry multiple)^(1/15)
× (1 + dividend yield × (1 − withholding)) × (1 + FX drift) − 1.

Over 15 years the change in multiple is damped: going from 8x to 16x adds 4.7 points a year, and going from 28x to
15x takes off 4.1. So **multiple expansion rarely rescues a shrinking business, and quality cannot rescue an excessive
entry multiple.** Two kinds of business win: compounders (high ROIC with a long runway for reinvestment) and
cannibals (modest growth plus heavy buybacks at low multiples). `returns.py` computes this as an IRR of per-share cash
flows, which is the same identity without the approximation.

## The bar
The index's 15-year return is computed from today's starting point (`sp500.json`), not from its past record. At the
Nov 25, 2026 inputs (P/E 24.5, yield 1.4%), with the Dec 14 scenarios (per-share earnings growth fading from
4–8.5% to 3–6%; the year-15 P/E from `implied_exit`, the stocks' rule, on a faded ROE: 12.5x, 17.5x and 24.2x),
the bear, base and bull cases give 1.0%, 5.3% and 8.8% before withholding, and 0.7%, 5.0% and 8.6% after the
15% a foreign holder bears in a UCITS fund.
- **Base ≥ max(S&P base + 4, 10%) + country spread; bear ≥ max(S&P bear, 4%) + country spread** (`reveal.bar`).
  It moves with the index and still asks for a wide edge (+4 points a year is about 1.75x the wealth after 15
  years). The absolute minimums bind when the index is priced for a low return, and at the Dec 14 inputs both do:
  base ≥ 10% + spread (about 5 points over the index's base) and bear ≥ 4% + spread. The reveal prints which
  term binds.
- **The bear case against the index's bear case** (user, Dec 11, 2026). The bear case is the stock's P10, so it is
  held to the index's P10 (0.7% at the Dec 14 inputs, so the 4% minimum binds), not to its median less a point, which asked the
  stock's bad decade to match the index's ordinary one. The edge is still demanded where it belongs, in the base
  case, and P(beat) shows how much of the spread clears it. Under the old floor it fixed the maximum buy price in
  110 of 113 reveals, and 13 businesses that cleared the base bar failed only there.
- The country spread (Dec 14, 2026) is an equity spread: the sovereign's default spread over the US
  (`fq.universe.sovereign_spread`) x 1.5 (`reveal.EQUITY_TO_DEBT_VOL`, Damodaran's ratio of equity to government-bond
  volatility: a holder of the shares bears more than a holder of the bonds), for the riskier of the headquarters and
  the economy the accounts are kept in (`reveal.country_spread`, from `financialCurrency`: a Hong Kong-headquartered
  company reporting in RMB earns its money in China). Withholding and FX drift are already in the cash flows; the
  spread prices the remaining risk of owning a company under a weaker state (expropriation, capital controls, a lost
  decade). The site's yield hurdle keeps the plain default spread of the headquarters.
- P(beat) is the chance of clearing that bar, not a fixed 4 points.
- **Like for like** (checked Dec 14, 2026). The stock and the index run through one engine (`returns.flows`, `irr`)
  over the same 15 years, both in nominal USD (the stock's FX drift is inside its cash flows), and both exits come
  from one formula. The Year-10 gate is in real USD, but it is a gate on the business, never compared with an IRR.
  Two differences remain, and both lean against the stock: the index's exit is `implied_exit` itself (1.0x), while
  the 293 earnings-lens appraisals stored then chose a median 0.72x of it (under 2% of base exits above 1.0x); and a
  US stock is charged its statutory 30% withholding, the index the 15% a UCITS fund bears (about 0.2 points a year
  at a 1.4% yield; at 30% the index's base would be 4.7%). Neither moves a verdict while the 10% minimum binds.

## Kept from the framework
- Owner earnings per share are the unit, not EPS or EBITDA. The pipeline's `Owner_Earnings` already reflects the
  framework's adjustments: free cash flow after all capex, stock pay, lease payments and interest, with only the capex
  and working capital that bought growth added back.
- The Year-10 gate, changed from a growth gate to a **durability** gate (below): base case ≥ about 1.0x today's
  owner earnings per share in real USD, bear ≥ about 0.7x. A business that shrinks rarely beats the index over 15
  years, even when bought cheaply. Computed in code (`returns.year10_gate`); within 5% of the bar it is the
  analyst's judgement.
- Forensic kill switches before any story is told.
- Growth has to be funded: growth = reinvestment rate × ROIIC. Growth only creates value when ROIIC is above the cost
  of capital.
- Capital allocation per share (Thorndike): share count, buybacks against dilution, M&A discipline (compare ROIC with
  `ROIC_Ex_Goodwill`: a wide gap means acquisitions were paid for richly).
- Blind to the price until the appraisal is written, and all the arithmetic in code.
- Cross-border frictions: statutory withholding (one yardstick for every reader, as the site uses) and FX drift by
  relative PPP.

## The Year-10 gate: durability, not growth (user, Dec 11, 2026)
The framework asked for 1.5x real owner earnings per share by year 10. Blind to the price, that is a growth
requirement, and growth is only needed when the price is high. A cheap business that merely holds its earnings power
returns its yield plus inflation. Bought at 100, earning 12 a year, paying out 90%, sold at the same 8.3x
(`returns.py`):

| Earnings per share over 15 years | No withholding | 25% withholding |
|---|---|---|
| Flat after inflation (+3.6% a year nominal) | 14.8% | 12.0% |
| Flat in dollars (0%) | 10.8% | 8.1% |
| Slowly shrinking (−2% a year) | 8.6% | 5.9% |

Against a bar near 11%, "as much as today, after inflation" wins; "slightly less" mostly does not, the more so once
withholding takes its share of the dividends. The 1.5x gate also judged identical economics differently: the same
cash paid as dividends left per-share earnings flat (fail), while spent on buybacks at 8x it grew them about 10% a
year (pass), though buybacks escape withholding and dividends do not.

So the gate now asks only that the business keep its earnings power (base ≥ 1.0x real) and not decay in the bear
case (≥ 0.7x); the reveal's bar decides whether the price pays for the growth there is or is not. Two guards stay:
the business gate's test that cash reaches the holder (a flat business is worth only what it pays out), and the exit
multiple, which for a business that does not grow is 10–12 at most and often lower. The screen-outperform
calibration (73 analyses) was made under the old gate, so its finding that high-payout cash cows fail reflects the
gate, not their returns.

## Dropped or simplified, and why
- Filing APIs and scrubbers: the pipeline already holds about 10 years of checked statements, and its grade and
  check reports were written blind to the price. Entity anonymisation was dropped at first and came back for the
  numbers step on Dec 12, 2026 (below: blindness), once the stored appraisals showed the price reaching them.
- PreToolUse hooks: two scripts (dossier, then reveal) are enough for one analyst. The reveal stores the
  appraisal's hash and refuses a changed appraisal unless `--reappraise`, which is recorded.
- Recomputing Beneish and Altman: the pipeline has `Beneish_M`, `Altman_Z`, `Accruals` and the `Distress` flag.
- The fixed-point dilution solver: the pipeline's share count is the statement count, and SBC is already charged in
  owner earnings. Name large option or convertible overhangs in the risks if the reports mention them.
- Tiered margins of safety (30, 40 or 50%): replaced by the bear case having to roughly match the index, plus the
  probability of clearing the bar.

## Since the record (Dec 14, 2026)
The statements behind an appraisal end at a date; the business does not. Owner earnings, the payout and the balance
sheet are read as of the newest period the pipeline holds, and anything reported or done since (a half-year, a
dividend cut, an acquisition paid from the net cash) changes the start before any growth is applied. Yahoo is no
proof of "nothing new": it lags half-year reporters by months, so the report clock (`clock.py`) assumes a period's
report is out 45 days after it ends and asks for it. A material change (earnings more than 20% below the same period
a year before, a dividend cut or skipped, a capital action above 10% of equity or net cash) moves the start, the
payout or the cases, or is argued. The thresholds are where a normal-year start stops being a fair reading of a
temporary dip without saying why. The same reading, between annual reports, is how an active candidate's watch
signals are tested (`history.py due`: `interim`).

## Reading the pipeline's columns (all price-free in the dossier)
| Dossier line | Column | How to use it |
|---|---|---|
| Normal owner earnings | `intrinsic.facts()["cap"]` | The pipeline's default: the lower of the record's normal level (median for a spike or a cyclical) and the earnings check's normal year. Not a cyclical's start here: that is the `cycle` mix (below). |
| OE per share record | `Owner_Earnings_<P>` / `Ordinary Shares Number_<P>` | A TTM far above the years before it is often working capital or a one-off; do not start from it. |
| ROIC normal / ex-goodwill | `ROIC_Norm`, `ROIC_Ex_Goodwill` | Over about 15% sustained suggests a moat; a gap between them points to acquisitions. |
| ROIIC | `Incremental_ROIC` | Return on new capital; it caps the growth that is worth paying for. |
| Per-share growth | `Per_Share_Compounding`, `Revenue_Per_Share_CAGR` | The record, not the forecast; check how steady it is (`Owner_Smoothness` in the facts). |
| Book per share growth | `Book_Per_Share_Compounding` (ex-dividend); `NAV_Compounding` (plus dividends) | The NAV lens's `g*` anchors on the ex-dividend figure; the other is a total return. |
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
it turns their spread into a single number. It is not a frequency measured from history.
- **Exits share the market** (Dec 12, 2026): in 15 years the stock and the index sell in the same market, so the
  stock's exit is drawn on `0.5 x z_index + 0.87 x z_stock` (`returns.EXIT_RHO`). The rest of the two sides stays
  independent. Before, fully independent draws widened the spread of the difference and pulled every P toward 50%.
- **Ruin** is a jump the two-piece normal cannot draw: with `p_ruin_15y`, that share of the draws ends at a uniform
  year with `ruin_recovery` x the price paid (below).
- FX drift is fixed unless the appraisal gives `fx_drift_sd_pct`, the uncertainty of the 15-year average drift; it is
  then drawn with its own independent draw (the cases and the maximum buy price keep the central drift).
- **The winner's curse.** A P(beat) is the analyst's own number. Ranked across many appraisals, the top ones are
  those whose errors ran most in their favour. `ledger.measured_noise` measured the error from the reveals stored: the
  skill's value at the bar against the pipeline's two AI passes, its spread about the median (the rates differ),
  split equally between the two methods. It was frozen on Dec 13, 2026, when the pipeline's passes were removed:
  0.156 in log value (16%), about 1–2 points of IRR, over 86 skill-against-pass pairs from 43 reveals
  (`ledger.NOISE`). `ledger.shrink` pulls the base IRR's excess over the bar toward the cohort's median by noise² / the cohort's
  spread², and the shrunk P(beat) is simulated at the price that gives that base. **The verdict stands on the shrunk
  P(beat the bar) ≥ 50%** (user's choice, Dec 15, 2026; on the shrunk base the day before). The skill's question is
  how likely the stock is to beat the index by the margin, and a candidate is the answer "more likely than not". The
  base case is one scenario: with lopsided cases (bears further below the base than bulls above), ruin and an
  uncertain index, a base exactly at the bar gives only about 43–48% odds, so a label on the base let a name with 44%
  odds be called a candidate. The odds use everything the appraisal wrote; the cost is that a wider honest range pulls
  them toward 50%, which is acceptable because the range is written blind and `calibrate` checks it. The cohort
  (median and spread of base − bar over the non-REJECT reveals) is frozen (`ledger.COHORT`: median −2.70, spread 3.54
  points, 238 reveals, Dec 14), so a verdict moves only with the company's figures or its price. The maximum buy price
  is the highest at which the shrunk P is still 50% (`ledger.odds_max_price`, solved by simulation to about 0.2%) and
  the bear clears its floor; the unshrunk one is kept in the reveal for reference.

## The NAV lens
For holdings, asset managers, insurers and banks, what compounds is net asset value per share; consolidated earnings,
debt and capex may not be the parent's.
- **Engine:** the same IRR engine. The start is NAV per share; growth is NAV per share growth **ex-dividend**;
  `payout` is dividends / NAV; the exit is price / NAV in year 15. 15-year return ≈ NAV growth + dividend yield on
  price + (exit P/NAV / today's P/NAV)^(1/15) − 1. A total-return growth figure here counts the dividend twice.
- **Anchors:** the base case starts at the book check's going-concern NAV. The bear case starts at going-concern
  NAV less the check's haircuts once more (going concern − (book − going concern)), never below the check's
  "if closed" figure and never above reported common book (preferred out); without a check, at reported book or
  lower. "If closed" is a liquidation, for a bank the run: that is the ruin case, so it is the ruin's recovery, not
  the bear start (Dec 14, 2026; the reasons are in `history-of-changes.md`). Each step from
  book to that NAV is a named bridge item (for example, an asset manager stake carried near zero, haircuts on
  real-estate marks, tax on gains). The memo names each one and whether it comes from the statements or from the
  model's estimate.
- **Growth:** anchor on the ex-dividend book growth record (`Book_Per_Share_Compounding`) and on ROE × retention.
  A higher base needs a named reason, not management's target.
- **Exit P/NAV:** 1.0 by default. Opaque, levered or related-party-heavy holdings have long traded below NAV, so use
  about 0.8–0.9 for them. Above 1.2 only for a NAV compounding above 12% with clean governance.
- **Which lens governs** is chosen blind (`primary_lens`). With `both`, the lower result decides. Choose `nav` when
  the earnings lens rests on figures that cannot be verified.
- The simulation floors NAV exits at 0.2x (earnings at 1.0x), so bear exits below 1x keep their left tail.

## The exit sensitivity
The reveal prints the base IRR with the exit multiple scaled by 0.75, 1.5 and 2. When a verdict flips within that
range, it rests on the exit assumption, and the memo must say so.

## Cycles and growth capex
- **Growth capex.** The pipeline splits growth capex only for non-cyclical companies of `organic_capex_models` with
  a reported D&A; its `Growth_Capex_Owner` is 0 both when it found no growth and when it could not judge. The dossier
  adds capex above D&A only where the pipeline could not judge (cyclicals, other models, periods without D&A), never
  for holdings, whose group capex is not the parent's. Where the pipeline judged, its 0 stands: replacing plant at
  today's prices is upkeep.
- **A cyclical is not started at its trough or its peak.** The reasoning is the method (SKILL.md step 2b): where the
  cycle stands today, the capacity step, the cost-curve position at the trough, and what 15 years of the cycle and
  of demand may bring. From that, the start is the through-cycle level at today's capacity. Booms count through that
  average and through variable payouts (specials), not through a guessed timing.
- **The cycle mix** (Dec 15, 2026). The appraisal writes it as numbers (`cycle`: trough, normal and boom owner
  earnings per share at the record's capacity, their years in 15 for the base and the bear, and today's capacity over
  the record's), and `returns.py check` warns when a start sits more than 15% from its mix. Why a mix and not the
  median: a cyclical's value sits in its average year, and the booms, which the median ignores, carry much of it.
  Why not the record's mean: five years may hold one boom or three, so the frequency is judged over 15 years (the
  dossier caps its suggestion at 4 boom years). The bear is the P10 of 15-year averages: a bad 15 years still holds a
  boom or two; the trough year held for 15 years is a ruin case, priced through `p_ruin_15y`. The simulation does not
  draw the timing of booms (the user's decision): with the mean start their cash is counted, and random timing would
  only widen the spread.

## The benchmark's other sources
The skill stays in two phases, blind until the appraisal is written: seeing the price earlier is how growth and exit
assumptions drift toward justifying it.
- **The pipeline's AI value passes** (appraiser and sceptic, Nov 29 to Dec 13, 2026) were removed from the pipeline
  on Dec 13, 2026: valuing is this skill's work. Reveals before then keep their figures under
  `pipeline_cross_check.ai_passes`.
- **The outside view** (price-free columns of `ranked_benchmark.parquet`, an allowlist; the yield percentiles stay
  out): Quality score, rank and percentiles within the scoring group, and P10 / P50 / P90 of per-share growth, ROIC
  and margins for the industry peers (sector below 15) and for companies within ±5 points of ROIC. A base growth
  above the peers' P90 needs a stated runway. The records span about 5 years, so they bound the first five years.
- **Data freshness:** the dossier asks Yahoo for price-free facts (splits, the share count, the newest report dates)
  and flags what changed since the pipeline's fetch; the searches go to those flags first. The reveal flags a live
  price more than 25% from the stored one as `split_suspected`. Missing or stale pipeline output never blocks a
  verdict; it is named as pending in the memo.
- **Quarterly trajectory (`Q4`–`Q0`), diagnostics and structured check summaries:** `dossier.py` surfaces the pipeline's
  five-quarter revenue, pretax, net income, unusual items and interest (to spot intra-year inflections hidden inside
  TTM), its accounting/inflation basis (`Accounting_Standard`, `Inflation_Basis`, `Lease_Adjusted`, `CapEx_Estimated`,
  `TTM_Check_Gap`, `Shock_Gross_Margin`, price-stripped `Anomaly_Notes`), and the full structured topics, `Tag`,
  `Headline` and `Why` of both `earnings` and `book` checks. Use these as the baseline and spend the 2–3 allowed web
  searches on what the pipeline structurally cannot see (newer filings, segment/customer disaggregation, governance and
  15-year structural runways).
- **After the reveal:** peers' price / owner earnings and price / NAV today (a check
  on the exit chosen blind, never a reason to change it); Value score, ranks, site lists, and thematic flags
  (`Compounder`, `Asset_Play`, `Cannibal`, `Dislocation`) plus `BV/Price` and `NAV/Price`.

## Buybacks (Dec 12, 2026)
A buyback is a dividend reinvested in the stock at the market's price. Without taxes the two give nearly the same
IRR (Miller and Modigliani); with withholding, the buyback keeps what the dividend loses. What differs is the
per-share growth: the same cash retires more shares when the stock is cheap. Folded into a blind `g`, that accretion
had to be guessed without the price, and an expensive cannibal's growth was overstated. With `buyback` in a case,
`g*` is the business's growth per share before buybacks, and `returns.flows` retires `buyback / multiple_t` of the
shares each year, the multiple drifting geometrically from today's (known at the reveal) to the exit. The Year-10
durability gate leaves buybacks out (it is blind); the reveal's IRRs include them.

## Funding
Growth paid for by retained cash needs a return on that cash: g = reinvestment rate x ROIIC, so ROIIC needed =
g / (1 − payout − buyback). `returns.py check` prints it against the record's `Incremental_ROIC` and
`ROIC_Ex_Goodwill` and warns above 1.25x the better of the two. It is a warning, not a gate: pricing power,
asset-light growth and negative working capital grow without retained cash, and the memo must say which applies.

## The exit multiple from the year-15 economics (Dec 13, 2026)
The exit was free judgement inside bands (10–12 for slow growers, 14–15 at most for compounders), and it was the blind
number that tracked the hidden price most (partial correlation 0.51). A year-15 buyer pays for the cash a holder can
take out, growing at g, at a normal required return (Williams's present worth; Graham's 8.5 + 2g is the rough form):
P/OE = (1 − g/ROIC)(1 + g) / (r − g). Owner earnings here are before growth reinvestment, so 1 − g/ROIC is the share
that can be paid out. `returns.implied_exit` uses r = 9% (a long-run nominal equity return, not today's index
multiple), g = `g11_15` plus the FX drift, and the record's `ROIC_Ex_Goodwill` keeping half its spread over a 10%
median (base-rates.md: ROIC fades slowly). At those inputs the bands come back: flat earnings 11x, 2% on 10% ROIC
11.7x, 3% on a 20% record 13.7x, 4% on a 30% record 16.6x. `check` warns above 1.25x the implied multiple, and when
`g11_15` reaches r (Malone's infinite value, which Marks ties to the Nifty Fifty). It is a warning, like the funding
check: a ROIC that will not fade or a runway past year 15 is a named reason. On Dec 13, 2026 it warned on 7 of 295
stored appraisals, all but one in the bull case (AER's base: 10x against 3.1x on a 7% faded ROIC; AMZN, CSU.TO and
MEDP bull cases growing 9–10% in years 11–15). The written bands mostly agree with the economics. The NAV lens has no such
check yet (its exit is P/NAV, justified by ROE − g over r − g; the record holds no ROE series in the check's inputs).

## Asset backing and earnings quality (Dec 13, 2026)
- **Ruin recovery per share.** `ruin_recovery` was a share of the price, written blind; but what a holder recovers
  is set by the assets, so that fraction hid a price assumption. `ruin_recovery_ps_usd` is a liquidation value per
  share; `returns.ruin_cash` caps it at the price paid. The dossier suggests the book check's "if closed" NAV when
  there is one (Dec 14, 2026); else 0.67x net current asset value (Graham's NCAV: current assets less all
  liabilities and preferred stock, plant at nothing), else 0.33x tangible book (NAV models: tangible book only). The reveal shows price / NCAV and price / tangible book beside the other signals.
- **Earnings quality.** The dossier's block reads the annual record: charges booked as unusual in at least 3 years,
  each at least 0.5% of that year's revenue, are operating costs (the Tyco pattern; their average comes off the
  start); gross buybacks of 15% or more of owner earnings with a share count that did not fall by 1% only offset
  dilution; balance-sheet pension obligations count as debt.

## Ruin (Dec 12, 2026)
The bear case is a P10 of a business that survives. Over 15 years some do not: a default, an expropriation, capital
controls, a contract structure (VIE) that fails, a fraud, a take-private far below value. `p_ruin_15y` is that
chance, `ruin_recovery` the share of the price then recovered. The dossier suggests a start
(`dossier.ruin_prior`): the 15-year cumulative default rate of the credit grade the balance sheet resembles, plus a
state risk by sovereign spread (`references/base-rates.md`). The sovereign spread in the bar prices the country's
average risk to returns; ruin is the company's own tail. Both are kept, and the memo names what each covers.

## Implied expectations
The reveal solves for the constant growth that today's price needs for the base case (its payout, buyback and exit
kept) to clear the bar, and to match the S&P 500. Set beside the appraisal's own growth, it shows where the edge
comes from: if the price already asks for the growth the appraisal expects, the verdict rests on the exit multiple
and the yield, and the exit sensitivity says how much.

## Blindness and accountability (Dec 12, 2026)
- **The leak.** Over 176 stored appraisals, the base exit multiple chosen blind correlated 0.62 with the hidden entry
  price / owner earnings. Holding moat, Quality, ROIC, recorded growth and the chosen growth constant, it was still
  0.51, and 0.34 for the base growth. Fame and the model's memory of valuations reach the numbers even when the
  price is never read. `history.py leak` recomputes it. Hence the anonymous numbers step (SKILL.md 1b): an agent that
  does not know the company writes the start, growth, payout, buyback and exit from indices and ratios. The named
  step moves them only for named evidence, and `returns.py check` prints each move.
  Dec 14, 2026: the four controls left out most of what the anonymous sheet shows (country, sector, margins, leverage,
  insiders), which a market prices too, so the figure overstated the leak. `history.py leak` now also prints the
  correlation with everything the sheet shows held constant (332 appraisals: exit +0.38, growth +0.26; the 156
  anonymous ones +0.33 / +0.17) and, the leak proper, the named appraisal's moves from its anonymous numbers (+0.11 /
  +0.17). The name moves the numbers toward the price a little; the anonymous numbers themselves still track it beyond
  the linear controls, from patterns the sheet carries or from recognition (agents name a guess in about one sheet in
  ten).
- **The ledger.** `output/analyses/ledger.jsonl` gets one line per reveal and is never rewritten. Each line holds the
  price, the IRRs, P, the verdict, the appraisal's hash, whether it was edited after a reveal or re-gated, the
  predicted per-share path for five years, and the method version (`ledger.method_version`: a hash of the engine, the
  bar, the index's scenarios, SKILL.md and this file). The reveal JSON keeps `first_reveal`, so a refresh no longer
  overwrites the first claim.
- **Clean verdicts.** On Dec 12, 2026 all four OUTPERFORM CANDIDATEs had been re-appraised after a reveal, and the
  bar and the gates had changed three times in three days after verdicts were seen. A verdict reached after the
  price was seen is not a blind result. The candidates file marks each one ("Blind record"), and `history.py ledger`
  counts the candidates on their first blind appraisal under the current method.
- **Calibration without prices.** The user judges the method by logic, not by price returns. What can be checked
  without prices is the forecast of the business: `history.py calibrate` sets the owner earnings (or NAV) per share
  reported a year or more after a reveal against the bear–bull band predicted for that year. About 80% should fall
  inside, about half above the base path. Single years are noisier than the normal level the cases start from, so
  read the misses by kind (cyclicals miss more).

## Surplus cash
`surplus_cash_ps_usd` (earnings lens only) is excess cash per share beyond operating needs, haircut as `intrinsic.py`
does (50% when management ≥ 3.5, none below, none for lenders and holdings). It is deducted from the price paid, an
equity bridge: buying at $20 with $5 of surplus cash is buying the operations for $15. The maximum buy price adds it
back. Owner earnings should then exclude the interest that cash earns.

## Retained cash (Dec 14, 2026)
Owner earnings go four ways: dividends, buybacks, the reinvestment growth needs, and cash kept. The engine counted the
first three; what was kept vanished, so a hoarder looked worse than a payer with the same economics. Now the reveal
sets `retained` (never written by the appraiser): the share of each year's owner earnings beyond payout, buyback and
g / ROIC (the record's ROIC faded halfway to 10%, as for the exit) piles up at 3% less 25% tax, and the surplus-cash
share of it (50% with management ≥ 3.5, none below, none for NAV models and lenders) is added at the exit. A case
without `buyback` folded its buybacks into g, so the record's gross buyback share counts as spent, not kept. Without a
ROIC on record, or with management below 3.5 or ungraded, nothing changes. The NAV lens never carries it: retained
earnings are inside NAV already.
