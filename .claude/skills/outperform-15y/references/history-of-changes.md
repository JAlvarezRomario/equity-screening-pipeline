# outperform-15y: history of changes

What changed, when, and the case that prompted it. The rules in force are in `SKILL.md` and `method.md`; this file
is background, not instructions.

## Dec 15, 2026 (latest): the cycle mix, after Warrior Met Coal (HCC)
The user asked whether HCC's appraisal counts a couple of good years in 15 and Blue Creek's volume. It did not,
although step 2b said it should: the re-appraisal started at $4.50, below the dossier's own record mean of $6.02, and
that mean was taken before Blue Creek roughly doubled volume. The start leaned on the earnings check's 16% "normal"
margin, which is a median, so the 48% and 33% boom years weighed nothing. The bear started at the TTM $2.11 (a year
near the trough) and declined for 15 years: 0.23x at year 10, the Year-10 fail. The rule was in prose only. Across
the stored appraisals, about 30 cyclicals started more than 15% below their through-cycle mean.
The fix, argued from what a cyclical is worth and not from how many names pass: a required `cycle` block (states,
years in 15 for base and bear, a capacity factor with its source). The dossier suggests it (`cycle_suggested`, also
on the anonymous sheet), and `returns.py check` warns when a start sits more than 15% from the mix. The engine and
the bar are unchanged. Cyclicals that started more than 15% below their mean are re-appraised (`--reason method`).

## Dec 15, 2026 (later still): the screen → appraise firewall in code (bookkeeping, not a method change)
A review against `REFERENCES/Best Practices for Building Agent Skills...md` found one blindness rule still in prose
only: screen-outperform's "never run `--explain` and then appraise the same tickers". `screen.py --explain` now
records the tickers it showed (`output/analyses/.work/explained.json`, `scripts/firewall.py`), and `dossier.py`
refuses them for 24 h unless `--force` (only on the user's explicit word). No verdict, gate or engine moves.

## Dec 15, 2026 (later): surplus cash compounds at the cash yield; dossier real growth and equity spread aligned
A cross-skill and pipeline audit found three first-principles misalignments:
- **Surplus cash in `returns.py`.** Since Dec 14, `returns.py` compounded newly retained cash at the after-tax corporate
  cash yield (`CASH_YIELD_PCT` × (1 − `CASH_TAX`), 2.25%/yr) into the year-15 exit, while `portfolio-6y/scripts/horizon.py`
  did the same for existing `surplus_cash_ps_usd` (Dec 15). `returns.py` still deducted `surplus_cash_ps_usd` from `price`,
  implicitly compounding idle cash at the stock's operating IRR (12–15%+). `returns.flows`, `case_irr`, `simulate`, and
  `max_price` now carry `surplus_cash_ps_usd` explicitly at the corporate cash yield into the year-15 exit on full `price`,
  with the operating entry multiple net of surplus, matching `horizon.py` and the retained-cash rule. Locked appraisals
  keep their figures and re-reveal under the new `method_version` at the next `history.py refresh`.
- **Real vs. nominal growth base rates in `dossier.py`.** `fq.metrics.common.us_terms` deflates only by excess inflation
  over the US, so `Per_Share_Compounding`, `Owner_Earnings_Compounding`, and `Revenue_Per_Share_CAGR` are nominal in
  US-inflation terms. `dossier.py` now subtracts `Inflation_US_Mean * 100` in `outside_view_block` so `peer_growth_p90_pct_real`
  and the outside-view table are genuinely real and no longer double-count US inflation (~3.6–4.3 pp/yr).
- **Country equity spread and pipeline coverage in `dossier.py` / `reveal.py`.** `dossier.py` now uses
  `reveal.country_spread(row)` (1.5× the riskier of HQ and reporting economy) instead of raw HQ-only default spread,
  surfaces `Owner_Trend` (and `Owner_Smoothness` on the anonymous sheet to match `ledger.SHEET_NUMBERS`), reads periods
  from `Settings().chronological`, and `reveal.py` stores `financial_currency` and prints `Traded_Value_USD`.

## Dec 15, 2026: the verdict on the shrunk odds
The day before, the verdict moved onto the shrunk base IRR. That left four candidates (2869.HK, 6061.T, 2020.HK,
MAB1.L) with shrunk P(beat the bar) of 43–48%: a base exactly at the bar gives only about 43–48% odds (measured on six
candidates at the price where their base equals the bar; ruin explains up to 2 points, the rest is lopsided cases and
the index's own uncertainty). The user chose, from the skill's question (how likely is it to beat the index by the
margin): an OUTPERFORM CANDIDATE needs the shrunk P ≥ 50% (`ledger.ODDS_MIN`) and the bear over its floor, and the
maximum buy price is the most at which the shrunk P is still 50% (`ledger.odds_max_price`, by simulation). Accepted
cost: a wider honest range pulls the odds toward 50%, so the label now depends on the range as well as the base;
the range is written blind and `calibrate` checks it. To afford the search, the IRR solver takes Newton steps inside
its bisection bracket for non-negative cash (one root; the same figures to 1e-11 points) and keeps plain bisection
otherwise; a reveal fell from about 15 s to 4 s before the search, about 25 s with it.

## Dec 14, 2026 (later): the verdict on the shrunk base; checks that cannot clear on absence
A second outside critique of the candidates list, judged claim by claim against the code, the stored checks and two
web searches. It was right on four counts, each a cause in the method, not in a name:
- **The label came before the winner's-curse correction.** 16 of 25 candidates had a shrunk P(beat the bar) of
  42–48%: by the skill's own best estimate, less likely than not to clear it, yet labelled candidates. The morning's
  objection (the shrink is relative to the cohort, so a verdict would move with each batch) is met by freezing the
  cohort, as the noise was on Dec 13: `ledger.COHORT` (median of base − bar −2.70 points, spread 3.54, 238 non-REJECT
  reveals). The user chose: an OUTPERFORM CANDIDATE needs the *shrunk* base ≥ the bar, and the maximum buy price is the
  most at which the shrunk base still clears it (`ledger.shrunk_max_price`) and the bear its floor. The margin this asks
  over the bar is about k / (1 − k) × 2.7 points, some 0.2–1.2. Locked appraisals are re-revealed, not rewritten.
- **A check could clear on what it did not find.** `history.py checked` took one period and a free note, so "the
  search found nothing" and "read, nothing breaks" were stored alike. Its misses were not of results (the critique's
  claims on 4345.T's and 6061.T's quarters were wrong: both appraisals had read the quarter to Sep 30, 2026) but of
  the rest: it took an H2 2025 dividend as the latest when SAR 1.00 for H1 2026 had been declared on Jun 14, 2026
  (3030.SR, confirmed on the Saudi Exchange); it missed a subsidiary listing in progress (2161.HK: JPJ's entitlement
  of 1 per 113 shares, hearing passed Dec 7); and it let an unconfirmed buyback stand (8066.T; since confirmed).
  Now a check names the period actually read (`--read`) and its source; a search that did not find the results due
  is recorded `--not-found`, keeps the name due and shows "unverified" on its card. A dividend older than the results
  read is refused unless a search confirms none was declared since. Step 1c and the checks search the exchange's
  filing feed first, may search once more before saying "not found", and add a change of management or control and a
  subsidiary's listing at any stage. A fact from memory that moves a gate is confirmed or written as unconfirmed.
- **Research never reached older candidates.** `research.py` took only names first revealed within 7 days, so 3030.SR
  (no grade, no earnings check) and TECOM.AE (book check pending) could never be filled. Any current OUTPERFORM
  CANDIDATE now qualifies, within the same budget (user's choice); a WATCH still only when new.
- **Withholding keyed on Yahoo's headquarters.** Cayman issuers run from the mainland showed 10% or 0% depending on
  whether Yahoo placed them in China or Hong Kong. `incorporation.txt` now takes `; tax: <residence>` once a dividend
  announcement confirms it, and the candidates file keys on it ("WHT (payer)", HQ marked where unconfirmed).
Not adopted, and why:
- The exit × 0.75 line as a gate: the simulation already draws the exit and the bear case has its own; the shrunk
  verdict now carries the margin.
- A minimum headroom: the same margin, which the shrunk verdict sets from the measured noise rather than by a chosen
  number.
- Ungraded names may still pass (user, Dec 10): research now reaches them instead.
- A Year-10 "near" (Pico's bear at 0.68x against 0.70x) is the designed judgement.
- Country concentration is a portfolio question (portfolio-6y); the file already flags it.
- Operational incidents (customer data breaches) are not triggers unless they break a watch signal.
None of this was argued from how many names pass.
Done on Dec 15: one `refresh` pass (the frozen cohort makes the second unnecessary) put all 238 OUTPERFORM CANDIDATEs
and WATCHes on the rule: 15 candidates remain. The IRR solver's discount sum now uses Horner's rule (the same figures
to 1e-13 IRR points; a reveal fell from about 65 s to 15 s), so `returns.py` and the method version moved with it. A
first run of the shrunk maximum buy price ignored surplus cash (1882.HK showed price / max buy 2.49 as a candidate);
it now solves on the price net of surplus, as `returns.max_price` does. The ledger keeps those wrong lines, followed by
the corrected ones.

## Dec 14, 2026: since the record, the report clock and checks between reports
An outside critique of the candidates list, judged claim by claim. Two of its facts were verified on the web and were
public before the appraisals: Want Want's half-year to Sep 30, 2026 (net profit -40%, no interim dividend), which its
Dec 13 appraisal never read, and ANTA's EUR 1.5bn purchase of 29% of PUMA, announced in January and closed on Oct 7,
2026, which its Dec 10 memo never mentions while counting $1.88bn of net cash. The causes were in the method, not in
those names: the dossier said "Consistent: nothing found that changed" because it trusted Yahoo, which lags
half-year reporters by months (Want Want, 2161.HK and 3030.SR all printed it with a newer period out); no step asked
what the company had done with its capital since its last statements; and watch signals were "checked by hand", which
never happened, some without a threshold. Changed:
- `clock.py`, the report clock: a period whose end plus 45 days has passed is taken as probably published, from the
  pipeline's dates and the cadence (quarterly when the pipeline holds quarters, else by halves), whatever Yahoo holds.
  The dossier flags it and never prints "Consistent" while it is open.
- Step 1c and the required `since_record` (latest period read, source, results, dividend declared, capital actions,
  effect), with a materiality rule: earnings down more than 20% on the same period, a dividend cut or skipped, or a
  capital action above 10% of equity or net cash must move the start, the payout or the cases, or be argued. The
  first of the 2–3 searches is reserved for it. `returns.validate_new` enforces it, and testable watch signals, for
  new appraisals only; locked ones re-reveal under the rules they were written under.
- `history.py due`: `interim` (a period probably out since the appraisal's newest read) and `since-record` (once,
  for OUTPERFORM CANDIDATEs written before step 1c); a check that finds nothing breaking is recorded with `history.py
  checked`, a break is a re-appraisal (`--reason signal`, or the new `missed-filing`).
- The dossier flags withholding when the country of incorporation (`incorporation.txt`) and the headquarters give
  different statutory rates: the payer's tax residence decides, confirmed from the dividend announcement.
- The candidates file says the yield is trailing 12 months (it carries specials and old rates) and shows the dividend
  last declared.
Not changed, and why: verdicts after a re-appraisal are already labelled everywhere (blindness is disclosed, not a
gate); the exit x 0.75 line is a sensitivity, and the simulation already draws the exit; the verdict stays on the
unshrunk figures, since the shrink is relative to the cohort and would make a verdict move with each batch; missing
pipeline output never blocks a verdict (user, Dec 10, 2026); a Year-10 "near" is the designed judgement. None of
this was argued from how many names pass.

## Dec 14, 2026: the index on the stocks' exit rule, and one yardstick in the ledger
The user's choice: the S&P 500's scenarios give per-share earnings growth by period (4 / 3.5 / 3% bear, 6.5 / 6 / 5%
base, 8.5 / 7.5 / 6% bull) and a faded ROE (11 / 15 / 19%), and its year-15 P/E comes from `implied_exit`, the rule
the stocks' exits are checked against (12.5x / 17.5x / 24.2x), instead of the framework document's 5.5–8% for all
15 years and exits of 16x / 20x / 23x. The index's 15-year IRR after 15% withholding moved from 4.1 / 7.0 / 8.9% to
0.7 / 5.0 / 8.6%. The bar moved from 10.96% + spread to 10% + spread (the minimum now binds) and the bear floor from
4.08% to 4% + spread (the minimum binds there too). The reveal now prints which term binds.
Checked the same day, at the user's request, that stock and index are compared like for like: one engine, 15 years,
nominal USD, one exit formula. Two differences lean against the stock and stay: the index's exit is `implied_exit`
itself, while 293 stored earnings-lens appraisals chose a median 0.72x of it; and a US stock bears its statutory 30%
withholding against the fund's 15% (about 0.2 points a year). `method.md` records both.
The change left the ledger on two yardsticks: 298 reveals priced against the old index, 40 against the new. That
also moved the winner's-curse correction during the day for names whose price had not moved (0151.HK, EXO.AS,
3306.HK, 3983.T): `ledger.cohort_excess` is the median and spread of (base IRR − bar) over the stored non-REJECT
reveals, and each new reveal entered it with a bar about a point lower (and with retained cash in its IRR, the same
day's engine change). Not a bug, but a mixed cohort, and one that made a refresh's results depend on its order. The
OUTPERFORM CANDIDATEs and WATCHes were re-revealed twice with `history.py refresh`: the first pass puts the cohort on
one yardstick, the second reads it whole. REJECTs keep their old S&P figures; their verdicts rest on the gates and
they are outside the cohort.

## Dec 14, 2026: the NAV lens's bear start, after Chongqing Rural Commercial Bank (601077.SS)
The rule started the bear case at reported book, or at the book check's "if closed" NAV when lower. For a bank at
12x leverage "if closed" is the run: $0.48 a share against $1.93 of book and $1.56 as a going concern. Two
appraisals of that bank (3618.HK, 601077.SS) departed from it by judgement ($1.30 both) and FFH.TO followed it, so
three NAV appraisals had answered the same question three ways. The user chose, from first principles:
- **The bear start is fixed**: going-concern NAV less the check's haircuts once more (going concern − (book − going
  concern)), floored at "if closed", at most book (`dossier.book_check_anchors`; the dossier prints it as
  `nav_bear_ps0_usd_suggested`).
- **"If closed" is the ruin recovery** wherever there is a book check (`ruin_recovery_ps_usd_suggested`).
Why: the engine keeps two tails apart, the bear case (P10 of a survivor) and ruin (a jump with a recovery from the
assets). A liquidation value as the bear start puts the ruin inside the survivors and then draws ruin again, so it
is counted twice. It also judged leverage rather than the book: almost any bank's fire-sale value is a small share of
book, and an earnings-lens bear never starts at liquidation, so the yardstick was not one. And it handed the verdict
to the check's least reliable figure (low confidence, a rare scenario), while the doubled haircut moves with the
check's own named bridge items. A fixed rule rather than judgement keeps the bear start comparable across names and
blind (a free choice is where the price leaks in). "If closed" still serves holdings as a floor, and the site's
"Below fire-sale value" list uses it as a buying floor, not as a forecast.
Locked appraisals keep their figures; names follow the rule at their next re-appraisal. Under it 601077.SS would
start its bear at $1.19 (not $1.30), 3618.HK at about $1.13 and FFH.TO at about $839 (not $756).

## Dec 13, 2026: the pipeline's AI value passes removed; the noise frozen
The user removed `fq value` from the pipeline: it serves facts, grades and checks, and estimating a fair price is this
skill's work. Here that meant:
- the dossier no longer shows the passes' words (case, breaks, risk and trap marks), nor lists them as pending; its
  statements section moved from `grading.value_input` to `dossier.statements_block`, unchanged and still tested
  price-free;
- the reveal no longer prints the passes' values beside the appraisal (reveals before today keep them);
- `research.py` asks for the grade and checks only;
- the winner's-curse noise (`ledger.noise`), measured as the skill's value against the passes', can no longer grow,
  so it is frozen at its value on the day: 0.156 in log value over 86 pairs from 43 reveals (`ledger.NOISE`;
  `ledger.measured_noise` keeps the measure). The shrinkage, the engine, the bar and the gates are unchanged.
The method version moves because SKILL.md and method.md changed, not because a number did.

## Dec 13, 2026: when to re-price and when to re-appraise
The user asked for a policy. The appraisal forecasts the business and the price enters only at the reveal, so a price
move never reopens one: `history.py refresh` re-prices before each deploy. The user chose these triggers for a re-appraisal:
- a new annual report, for every OUTPERFORM CANDIDATE and every WATCH at price / max buy ≤ 1.5 (farther names cannot
  plausibly cross the line on one report);
- between reports, a breached watch signal;
- a method change, met by re-revealing the locked figures.
Quarterly results in line with the thesis are not a trigger, because each redo costs the blind record and trades on
noise. A re-appraisal may promote, marked "re-appraised on new report"; `calibrate` runs first, so the old forecast is
scored before it is replaced. Bookkeeping added:
- `appraised_anchor_end` in each reveal, kept through refreshes;
- `history.py due`;
- `--reason signal`.
The engine, bar and gates are unchanged.

## Dec 13, 2026: checked against the IRR framework and the risk synthesis
The user asked whether the skill follows `REFERENCES/THE 15-YEAR INTERNAL RATE OF RETURN (IRR) OUTPERFORMANCE
FRAMEWORK...pdf` and `REFERENCES/Defining and Pricing Risk in Value Investing...pdf`. Mostly it does. Risk is
permanent loss, never beta or volatility (Fama-French found beta explains nothing once size and book-to-market are
held; Graham, Buffett, Klarman and Marks define risk as loss). The unit is owner earnings, a + b − c, never EBITDA.
No forward consensus is read. The margin of safety is the bar, the bear floor and the shrunk P. Marks's valuation
risk and the Nifty Fifty are covered by the exit sensitivity and the growth the price asks for. "Time, not timing"
is the untouched hold against a bar that moves with the index. Added:
- the exit multiple argued from the case's years 11–15 (`returns.implied_exit`, a warning in `check`; Williams,
  Graham's 8.5 + 2g, Malone's g ≥ r);
- ruin recovery in USD per share from the assets (`ruin_recovery_ps_usd`; Graham's NCAV, tangible book), no longer
  a blind share of the price; the reveal shows price / NCAV and price / tangible book;
- the dossier's "Earnings quality" block: recurring material charges (Tyco), buybacks that only offset dilution,
  pension obligations; the forensic gate's line on them and on depreciation or inventory policy changes (Trane);
- no searches for consensus forecasts (Dreman: 59% miss by 15% or more);
- watch signals with a threshold and the Fisher reason to sell they would mean.
Not adopted: Graham's hard caps (P/E ≤ 15 on three years, P/B ≤ 1.33, P/E × P/B ≤ 22.5), which would shut out the
compounders the bar already prices; current ratio ≥ 2 and debt < 50% of capital as gates, which misjudge negative
working capital and financials (Altman, net debt / EBIT and the ruin prior cover solvency); holding cash and reading
the market's stage (portfolio timing; the hold is untouched); Munger's 10–20 positions and a basket P (still parked);
Williams's leverage-payout algebra (the IRR engine is already a discounted-cash model); a memo line on why the price
may be wrong (it would invite rationalising after the reveal). Locked appraisals reveal unchanged: the new key is
optional and the exit check only prints. The method version moves because SKILL.md, method.md and the engine are
hashed.

## Dec 12, 2026: owner alignment, after "Screening Long-Term Market Outperformers"
The user asked whether both skills follow `REFERENCES/Screening Long-Term Market Outperformers.pdf`. Mostly they do:
they cut the left tail first, the hold is the paper's untouched "Coffee Can" engine, they pair value with quality, and
the moat is checked by hand. The clearest gap was its Pillar 6, owner-operator alignment (Fahlenbrach; Credit Suisse
Family 1000). Added, as a soft signal only (the user's choice):
- the business gate's owner-alignment line and the memo's line;
- the anonymous sheet's insider stake;
- base-rates.md's section on it;
- the screen's bonus of up to 5 points for insiders at 10–60%, for operating firms only (in banks the block was the state or a parent: China Construction Bank's 58% is Central Huijin).
It is never a gate. Considered and left out for now: less weight on trailing growth in the screen, asset growth
against EBITDA growth, interest coverage and liquidity floors, gross profitability, and a basket view of the
candidates. Rejected on principle: a momentum floor (the price path never enters), annual banding (the hold is
untouched), and EV/EBIT in place of the equity owner yield. The engine and the bar are unchanged. The method version
moves because SKILL.md is hashed; the change is argued from the literature, not from the pass count.

## Dec 12, 2026: a refresh keeps re-gated names re-gated (bookkeeping, not a method change)
`history.py refresh` re-priced WATCH names without `--regate`, so 21 names re-gated on Dec 11 fell back to the
Year-10 fail written in their locked appraisals under the old rule and flipped to REJECT with no change in price or
figures. A refresh now passes `--regate` for any name whose last reveal was re-gated; the 21 were re-revealed with
`--regate` and are WATCH again. Engine, bar and gates are unchanged.

## Dec 12, 2026: checked against the literature on 15-year winners (documentation only)
The user asked whether the skill and the screen agree with a summary of what beating the S&P 500 by 4 points over 15
years takes (rarity, Bessembinder's skew; traits: durable high returns, a moat, several growth engines, a sane price,
steady fundamentals). Mostly in line. Added: base-rates.md "Beating the S&P 500 by 4 points" (the small prior; why
the bar is forward-looking, about 11%, and not 14–16% from the index's past; past winners are not a reference class);
a "growth engines" line in the business gate; the screen's known blind spot (full-multiple compounders). Kept, on
purpose: the forward bar, the screen's cheapness gate, and no use of price volatility. The engine and the bar are
unchanged; the method version moves because SKILL.md (the growth-engines line) is part of its hash.

## Dec 12, 2026: the skill may ask the pipeline for missing research (budget EUR 3)
The user allowed it: when a new WATCH or OUTPERFORM CANDIDATE lacks the pipeline's grade, checks or AI value passes,
`research.py` runs `fq research` (new: grade, earnings check, book check where the NAV lens is asked for, values;
for named companies, on a list or not, under one hard cap, no site rebuild). The user's budget is EUR 3 in all,
tracked in `.work/llm_budget.json` from the pipeline's own `Cost_USD`, at most $1.25 a company. The company is then
appraised again (fresh anonymous numbers, `--reappraise --reason research`), and the first verdict stays on record.

## Dec 12, 2026: blindness, accountability and the engine, after a review of the 181 reveals
The user asked how sound the skill is: first principles, statistics, probability, accountability. Measured on the
stored appraisals and reveals:
- **The price leaked into the blind numbers.** The partial correlation of the blind base exit with the hidden entry
  price / owner earnings was 0.51 (n 176; 0.34 for the base growth), after holding constant what the dossier shows.
  Added: the anonymous numbers step (`dossier.py --anonymous`, SKILL.md 1b) and `history.py leak`.
- **Accountability.** All four candidates had been re-appraised after a reveal (three began as WATCH or REJECT); 27
  of 181 appraisals were edited after a reveal and 34 were re-gated; `refresh` overwrote each reveal's first price.
  Added: the append-only `ledger.jsonl`, the method version, `first_reveal`, the "Blind record" column, and the rule
  that the method is not changed because of how many names pass it.
- **Winner's curse.** The candidates sat at price / max buy of 0.87–1.00, the margin where noise decides. Added: the
  noise measured from the reveals (about 15% of value, split between the skill and the AI passes) and the shrunk
  P(beat), shown beside the verdict's.
- **Engine.** Buybacks are retired at the revealed price (`buyback`), not folded into a blind growth. There is now a
  funding check (ROIIC needed against the record), a ruin tail (`p_ruin_15y`, `ruin_recovery`, a suggested prior),
  correlated exits (ρ 0.5), and the growth the price asks for. Locked appraisals reveal with unchanged case IRRs: 675
  of 675 reproduced at their stored prices. P(beat) moves through the correlated exits.
- **Outside view beyond 5 years**: `references/base-rates.md` and step 3b. `history.py calibrate` checks the
  forecasts of the business, never the price.

## Dec 12, 2026: demand in 15 years and the currency check, after 4imprint (FOUR.L)
The user asked how 4imprint fares as marketing goes digital. Its appraisal had weighed rivals for its customers
(Amazon Business, direct-from-China sellers) and AI as a tool, but never whether firms keep buying branded physical
goods at all; the bear case (2-2.5% nominal) only allowed slow erosion. The business gate now asks for demand in 15
years by rule, and a plausible substitute must be in the bear case's numbers.

The same appraisal found, by hand, that Yahoo tags 4imprint's US-dollar statements as pounds, so the pipeline read
every figure about 1.3x too high. Across the benchmark 41 companies showed the same signal (earnings that read as
dollars under another tag; many Hong Kong groups that report in USD), but Weston, Wetherspoon and Petrobras showed it
too through a wrong Yahoo P/E, so it is a check, not a correction: `fx.statement_currency_suspect`, listed by
`fq health` and flagged in the dossier, confirmed from the annual report into `lists/financial_currency.txt`.

The user also asked whether HCC's boom years were counted. They are, by the Dec 10 rule below (through-cycle start,
booms through the average and the payout); HCC's own appraisal predated it and was redone.

## Dec 10, 2026: the NAV lens, after Brookfield
The first Brookfield appraisal valued BN only on owner earnings. The consolidated figures carried 100% of
subsidiaries' non-recourse debt, capex and depreciation while BN owns about 40% of them, giving $0.19 a share and
a 2.8% ROE. The parent's distributable earnings existed only as the earnings check's estimate, which it drew from
memory. The appraisal discounted that estimate, failed the circle-of-competence test, and used NAV only as a
cross-check. For a holding that was the wrong instrument: what such a company compounds is net asset value per share.

Worked after its reveal (not blind): at $43.18, with NAV at $27.3, growth of 9% and an exit at 1.2x, the return was
7.7% a year. With 12% and 1.2x it was 10.7%. The bar was 10.96%. On distributable earnings of $2.02 at management's
pace and a 20x exit, it was 12.1%. So the conclusion held, but the gap was much smaller than the earnings lens
alone showed.

## Dec 10, 2026: the exit sensitivity, after Microsoft
The reveal prints the base IRR with the exit multiple scaled by 0.75, 1.5 and 2. Microsoft's verdict stood even if
its multiple doubled.

## Dec 10, 2026: cycles and growth capex, after Warrior Met Coal (HCC)
The first HCC appraisal started from $3.00 a share: the lower of the record's $2.11 and the earnings check's $3.79,
both taken near a trough. Its growth path then declined from that low base, so the case was valued at −3.8%. Two
things were wrong:
- The pipeline's owner earnings had not added back Blue Creek's growth capex. It read `Depreciation And
  Amortization`, and a miner reports only `Depreciation Amortization Depletion`, so no growth capex was split out and
  owner earnings equalled raw FCF while about $1bn was spent on a new mine. The pipeline stays as it is (the user's
  decision); the dossier adds capex above D&A where the pipeline could not judge.
- A cyclical was started at its trough. Step 2b of SKILL.md now asks for the through-cycle level at today's capacity.

After the reveal (not blind): with a through-cycle start of $6.50 and the decline kept, HCC's base was 1.4%; on the
user's case of $9.00 (Blue Creek at full run-rate, demand holding) it was 6.3%, against a bar of 10.96%.

## Dec 10, 2026: more of the benchmark, and data freshness after KLAC
- The pipeline's AI value passes: their words go in the dossier, their figures only at the reveal.
- The outside view: price-free columns of `ranked_benchmark.parquet` (an allowlist; the yield percentiles stay out).
- Data freshness, after a false alarm on KLAC: its price looked out of line with the AI values; Yahoo showed a
  10-for-1 split on Jun 12, 2026 that the pipeline had already applied. The dossier now asks Yahoo for price-free
  facts and flags what changed; the reveal warns when the live price is more than 25% from the stored one.

## Dec 10, 2026: audit refinements
- NAV-lens simulation floor: `simulate` clamped every exit multiple to at least 1.0, truncating the NAV left tail.
  The reveal passes `min_exit=0.2` for the NAV lens.
- Surplus cash (`surplus_cash_ps_usd`) added for net-cash companies (CFX.L, 6086.T), first as a year-15 cushion.
- Dossier units, `_row_years` for overlapping Y0 and TTM, the dividend record, compact stdout.
- The reveal prints `EPV_Per_Share_Yield` and excess cash per share beside `Owner_Yield`.

## Dec 11, 2026: review against Anthropic's skill guidance and a second consultant's audit
- **Surplus cash** is deducted from the price paid (an equity bridge) instead of added undiscounted to year 15,
  which had credited about a fifth of it.
- **NAV growth** `g*` is ex-dividend (`Book_Per_Share_Compounding`); the "plus dividends" record is a total return
  and, with `payout` paid on top, counted the dividend twice.
- **The appraisal lock** is enforced: a changed appraisal after a reveal is refused unless `--reappraise`, which is
  recorded. `history.py refresh` can no longer accept an edited appraisal silently.
- **The Year-10 gate** is computed at the reveal; a written pass on a computed fail (more than 5% short) is overridden.
  The 5% tolerance keeps the "about" of the rule: ten existing appraisals sat between 0.82x and 0.85x bear or 1.48x
  and 1.5x base and were judged passes.
- **The Year-10 gate became a durability gate** (user's choice, same day): 1.0x base and 0.7x bear in real USD,
  from 1.5x and 0.85x. At a 12% owner yield, earnings flat in real terms return about 15% a year, and the old gate
  rejected such a business when it paid dividends but passed it when the same cash bought back shares. The business
  gate gained a test that cash reaches the holder. Appraisals revealed before keep their written gates and verdicts;
  any that failed only on growth can be re-examined with `--reappraise`, the user's call.
- **screen-outperform gained a cash-cow route**: owner yield ≥ 12%, per-share earnings not falling, revenue per share
  flat or better in real terms, scored more on cheapness and steadiness than on growth.
- **The bar** gained an absolute floor (base ≥ 10%, bear ≥ 6%) and the country's sovereign spread over the US
  (user's choices). P(beat) is measured against that bar.
- **FX uncertainty**: optional `fx_drift_sd_pct`, drawn in the simulation.
- **Validation** of ranges (payout as a fraction, positive exits, withholding 0–60%).
- **Split guard** in `refresh`: a flip on a suspected split is flagged, not taken as a promotion; each ticker is
  refreshed on its own set.
- **The bear floor** (user's choice, same day): bear ≥ max(S&P bear, 4%) + spread, from max(S&P base − 1, 6%) +
  spread. Of 174 reveals, 13 cleared the base bar and failed only the bear floor (HUMAN.BK by 0.07 points, 2161.HK by
  0.18); the floor bound the maximum buy price in 110 of 113 non-rejects. P10 is now compared with P10.
- **Re-gate** (user's choice, same day): `reveal.py --regate` and `history.py refresh --regate` recompute the
  Year-10 gate of appraisals written before the durability gate (written fail under 1.5x / 0.85x) from the same
  locked figures; no appraisal is edited. Simulated on the stored reveals: 25 of 40 such REJECTs leave REJECT
  (0837.HK to OUTPERFORM CANDIDATE, the rest to WATCH under the old floor). 1830.HK, BBWI and YB stay rejected on the
  bear's 0.7x, which the user kept even where the bear IRR clears the floor: the IRR rests on the exit multiple, the
  gate does not. With both changes, 13 OUTPERFORM CANDIDATEs instead of 1 and 36 REJECTs instead of 61.
- **Growth capex**: the pipeline's `Growth_Capex_Owner` is 0 (not NaN) both when it found no growth and when it could
  not judge; the dossier now adds capex above D&A only where it could not judge (cyclicals, other models, no D&A).
- **screen-outperform**: `NAV_to_Price` is stored in percent and was read as a ratio, which shut the NAV arm;
  `asset_heavy` moved to the operating gates; the NAV arm gained a runway gate (ex-dividend book growth ≥ 7%) and a
  30% cap on the picks until NAV-lens appraisals exist to calibrate it.
