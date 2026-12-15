---
name: portfolio-6y
description: Analyse the user's own portfolio (company, ticker, weight %, unrealised gain %) and give actionable trades (hold, trim, sell, switch, top up, buy) that raise the 6-year total return after the user's own tax on dividends and realised gains (rates in the skill's private settings.local.json), always fully invested. Reads the locked outperform-15y appraisals of each holding and of the buyable names (OUTPERFORM CANDIDATE and WATCH), cuts their engine at 6 years, and applies the exit and rebalancing rules of Graham, Fisher, Marks and Klarman. Use when the user pastes their holdings, or asks what to sell, buy or rebalance. Not for appraising a single company (that is outperform-15y).
---

# portfolio-6y

Question: **which trades, made today, most raise the portfolio's total return over the next 6 years, after the tax
those trades cost?** The answer is a short list of orders, each tied to one rule from
`references/playbook.md` (the distilled `REFERENCES/Disciplined Portfolio Exit and Rebalancing Playbook_ ... .pdf`).
Read it before the first run of a session.

## Settings (user, Dec 13, 2026)
- **Tax: the user's own rates, in `settings.local.json`** in this folder (gitignored, never committed):
  `{"tax_pct": <on dividends and realised gains>, "wht_credit_max": <foreign withholding credited>,
  "fund_tax_pct": <on an index fund's distributions and gains>, "fund_ter_pct": <its yearly cost>}` (the last two
  optional). Foreign
  withholding is statutory, with no reclaim; the part above the credit is lost. Realised losses offset other stock
  gains. Any yearly allowance is ignored. `advise.py` refuses to run without the file; never write the rates into
  this skill's tracked files, the memo excepted (it is gitignored).
- **Always fully invested**: no cash reserve. This overrides the playbook's cash buffer and Graham's stock/bond bands.
- A switch must add **at least 3 points a year** of after-tax 6-year P50, after the tax and trading cost paid today,
  and its P10 must be no worse. With no multiple moving in 6 years it must still add **1.5 points** (the timing of a
  rerating cannot be predicted; Dec 13, 2026, after the first live run). And the **portfolio's own simulated P10**
  must be no worse after it, within **0.25 points** (the simulation's own noise; Dec 13, 2026): a switch that piles
  money into names that fall together is refused.
- **Broker fee 1% to buy and 1% to sell** (Dec 13, 2026): a switch pays both, cash put to work pays one. No net buy
  below 0.5%.
- **Exactly 2 sales and at most 2 buys per review** (Dec 13, 2026; 2 sales always, Dec 15, 2026). Trims count as
  sales. Sales go in this order: impaired (the worst hold P50 first; any beyond the limit shows as "SELL next
  review"), trims, the switches worth most (edge x weight moved), then **rule 7, forced sales**, until there are 2.
  Buys: at most 2 names bought or added to, top-ups included.
- **Forced sales (rule 7; user, Dec 15, 2026)**: when rules 1–6 leave a sale slot free, the holding with the best net
  edge is sold whole even below the bar. The net edge counts everything: the after-tax 6-year P50 of where its money
  goes less its hold P50, the tax on its old gain and the 1% fee on each side (`horizon.switch_irr`, as rule 6); in
  option C, the change in the portfolio's simulated P10. Stale holdings, the index fund and `--fixed` rows are never
  forced. The edge is printed with the order (negative: what the sale is expected to cost). The robustness check runs
  without rule 7 (`FORCE_SALES`).
- **Three options every run**: **A** buys from the full universe (holdings and buyable names); **B** only adds to
  existing positions; **C, derisk** (user, Dec 14–15, 2026) buys from `OUTPERFORM CANDIDATE`s plus close, justified
  `WATCH` names (`price_to_max <= 1.15` and spread-adjusted new-money P50 beating `INDEX` by `INDEX_MARGIN_PTS`,
  never the index fund) the names that lower the risk of the **portfolio as a whole**. All are printed, saved and
  logged; the user chooses.
- **Option C, derisk** (Dec 14, 2026): the measure is the portfolio's own simulated 6-year after-tax **P10** (names
  drawn together on the shared factors below), and the portfolio's P50 is never lower. Rules 1–4 are as in A. Rule 5
  places the money in rounds of **1%** (`DERISK_STEP`; a new name's first round 2%), each to the name that raises the
  portfolio's P10 most per point placed, as long as the P50 stays at or above keep as is. The limits are A's (20% a
  name, 2 buys, the sector and country caps). Rule 6 sells a whole holding only when moving its money that way
  raises the portfolio's P10 by **0.5 points** (`DERISK_BAR_PTS`) after tax and fees, with its P50 no lower. Nothing
  waits for the next review, and there is no appraisal-noise check: the choice rests on the simulation, not on the
  names' P50s. Without draws it falls back to A's rules and prints a note. A name on the same factors as the rest
  with a far higher return can still raise the P10, because the measure is the bad case, not the spread.
- **Derisk table** (every run): for every buyable name, the index fund (a reference only) and every holding that is
  neither impaired nor stale, the change in the portfolio's P10 and P50 if 2% of the portfolio went into it as new
  money (a change of mix only: no tax or fees). The largest rise of P10 comes first.
- Buyable names within **1 point** of the best new-money P50 cannot be told apart by the appraisals: among them the
  better P10 (bear case) is chosen first.
- Position limits **20% max** (Dec 15, 2026; was 12%), **2% min**. A buy never takes a sector above 25% or a country above 35% (China and Hong
  Kong count as one); holdings already above these are reported, not sold.
- Buy universe: **only names already revealed by outperform-15y** (OUTPERFORM CANDIDATE, WATCH), with a moat grade,
  not split-suspected, appraised within 12 months, not `unverified` (`not-found`) or due a new annual report in
  `outperform-15y`, **plus the index fund** (`INDEX`). All `OUTPERFORM CANDIDATE`s are always priced and included (so
  Option C and the derisk table see every diversifying candidate), plus the best `WATCH` names up to `--live-top`,
  pre-ranked by shrunk, spread-adjusted 6-year base IRR. No new appraisal is paid for by this skill.
- **Country risk spread** (Dec 15, 2026): displayed P10/P50/P90 figures stay pure expected after-tax USD returns, while
  `outperform-15y`'s `sovereign_spread_pct` raises the `INDEX` hurdle (`INDEX_MARGIN_PTS + spread`), orders buys by
  spread-adjusted P50 (`new_p50 - spread`, ties within 1 point broken by P10), and adds the spread step when switching
  into a riskier country (switching *out* of a riskier country still requires the full 3-point raw bar). `spread_country`
  (the riskier of HQ and reporting economy) is preferred over Yahoo HQ for the 35% country cap and country factor.
- **The index fund is the default** (Dec 14, 2026, from a review of the four parts: a WATCH name is one the 15-year
  skill says does not beat the index by its bar at today's price, yet new money could go to it, and the plainest
  alternative was never weighed). `INDEX` is the 15-year skill's own index model (`sp500.json`, its exits on the same
  rule as the stocks'), held through a fund: the US withholding inside the fund is lost, its distributions and gain are
  taxed at the private `fund_tax_pct` (the rate after any partial exemption funds get; the share rate when not given)
  and its yearly cost `fund_ter_pct` (0.2 when not given) comes off the growth. In option A a single name, held or
  new, takes new money only when its new-money P50 beats the fund's by **1.5 points** (`INDEX_MARGIN_PTS`) plus its
  country spread; otherwise the money goes to the fund, and a holding may be switched into it under rule 6. The fund has
  no size, sector or country limit and no appraisal noise. A holding of an index fund is mapped to `INDEX` in
  `tickers.json` and uses `fund_tax_pct` when sold. Option B (only add to holdings) does not get it unless it is held.
- **Retained cash & surplus cash** (Dec 14–15, 2026): the engine keeps owner earnings that are neither paid, nor bought
  back, nor needed for growth, credited at the surplus-cash share (`retained_terms` in each reveal), and carries
  `surplus_cash_ps_usd` explicitly at the corporate cash yield into the year-6 sale (with `paid = price` and the
  operating entry multiple net of surplus), so cash-heavy companies do not compound surplus cash at their operating IRR.

The constants live at the top of `scripts/advise.py` and `scripts/horizon.py`; change them only on the user's word
and update this section.

## Rules
- **Never run the pipeline** (`fq ...`, `run.bat`, `deploy.bat`, `python main.py`) and never run `reveal.py`,
  `research.py` or `history.py refresh`: the 15-year ledger is not this skill's to write. Never edit an appraisal.
- **All arithmetic goes through the scripts.** Do not compute a return, a tax or a weight in prose.
- **Holdings are private.** Input, ticker map, advice and memo live in `output/analyses/portfolio/` (gitignored).
  Never write a holding, a weight or a gain into a tracked file (README, docs, this skill, tests, commits).
- **No action on price alone** (Graham's Mr. Market, Marks's *Selling Out*): a gain, a fall or a weight that grew is
  never by itself a reason to sell. Only the rules below are.
- Claude's own judgement enters in two places only: the impairment diagnostic (step 3) and the memo's words. It may
  overrule the script in one direction only: holding back a trade the script proposes, with the reason written.
  It never adds a trade the rules did not produce.
- Every run is appended to `output/analyses/portfolio/ledger.jsonl` (never edited), so decisions can later be judged
  on their process, not their outcome (Marks, *You Bet!*).

## The rules the script applies, in order (`scripts/advise.py`)
1. **Thesis impaired -> sell all, whatever the tax** (Fisher's reasons 1 and 2): the appraisal's forensic or business
   gate failed. A REJECT on valuation or the Year-10 gate alone is not impairment.
2. **Stale -> no trade; re-appraise first**: the appraisal is over 12 months old, or step 3 finds a newer annual
   report that moves the thesis (pass `--stale T`).
3. **Size limit -> trim** to 20% (Marks: trim on a risk limit, not because the price rose).
4. **Below 2% -> flagged** "HOLD (small)". It is added to only when it is one of the best places for new money
   (rules 5 and 6), since a top-up would use one of the 2 buys.
5. **Fully invested**: cash and proceeds go to the best after-tax 6-year P50 (new money; option A: a single name
   only when it beats the index fund by 1.5 points, else the fund), at most 2 names, each up to
   20%, a new name at least 2%, within the sector and country caps. If the 2 names cannot take it all within the
   limits, the better one takes the rest above them (the memo says so).
6. **Superior opportunity -> switch** (Fisher's reason 3): sold only when the bar above is cleared on P50, P10, the
   no-rerating test and the portfolio P10, against where its money would actually go (the 2 buys), while the sale
   limit allows.
7. **Forced sale -> sell all** (user, Dec 15, 2026): while fewer than 2 sales, the holding with the best net edge
   (after tax and fees; option C: the portfolio's P10) is sold, even below the bar, and its money placed as in rule 6.

Then a **robustness check** (report only): the rules rerun 200 times with every name's figures moved by noise of sd
1.5 points, and at bars of 4 and 5 points. A proposed sale that fires in under 70% of draws is **fragile**. Names
"not proposed" but sold in many draws sit near the bar; the noisy draws favour selling (the best of many noisy buys
looks better than it is), so read that list as "close", not as advice.

How the figures are made (`scripts/horizon.py`): each locked bear/base/bull case is run for 6 years, the sale priced
on the 15-year engine's own path (today's multiple drifting to the appraiser's exit multiple, read at year 6), with
the dividends and the gain taxed as above. P10/P50/P90 come from the same simulation as the 15-year skill, ruin
scaled to 6 years and its recovery the engine's (`returns.ruin_cash`: the liquidation value per share when the
appraisal gives one). Every name's figures are moved by the reveal's winner's-curse correction (the shrunk 15-year base
IRR less the unshrunk), so names picked as the best of many appraisals do not win on their noise. Figures are in USD;
the path of the investor's own currency moves every name alike.

The portfolio is simulated as a whole (Monte Carlo, Dec 13, 2026): every name is drawn on factors shared within the
run (`horizon.Shocks`), and in each draw the wealth of every position is summed, so the P10/P50/P90 before and after
are the portfolio's own and give credit for spreading the money only as far as the names are not alike (constants in
`horizon.py`; judgements, one yardstick, never fitted to returns; reviewed for soundness Dec 13, 2026):
- **Business**: 0.4 x the world + 0.4 x its sector + 0.4 x its country (China and Hong Kong one) + its own rest. The
  draws of two names correlate 0.16 sharing nothing, 0.32 sharing a sector or a country, 0.48 both; their 6-year
  IRRs about 0.18, 0.30, 0.33 and 0.49.
- **Exit multiples** share the 15-year engine's market factor.
- **FX** is drawn per reporting currency (`financialCurrency`, normalized for minor units like `GBp` -> `GBP`, with
  pegs on their anchor: DKK as EUR, HKD as USD), half the dollar's own cycle.
- **Ruin** keeps each appraisal's odds but bunches in bad worlds (a copula at 0.5).
- Each name's own distribution is unchanged. The weighted P10 (no credit) is printed beside the portfolio's.
- Two approximations: wealth is (1 + IRR)^6, as if dividends were reinvested at the name's own return; a loss is
  credited at the tax rate even where the whole portfolio loses (rare: old gains cushion it).
- Names within the 1-point tie band are ordered by their own P10, whose simulation noise is about 0.2 points: two
  runs on new draws may pick a different one of near-equal names. They cannot be told apart.

## Steps
1. **Input.** Write the pasted table to `output/analyses/portfolio/<YYYY-MM-DD>_input.csv` with the columns
   `name,ticker,weight_pct,gain_pct` (percent numbers without the sign; one row `CASH,CASH,<w>,0`). Weights that do
   not sum to 100 are rescaled; say so. **The pasted table is the whole portfolio** (user, Dec 14, 2026): every
   weight, size limit and sector or country cap is a share of all of it. When the names and the symbols disagree,
   the company name decides. A position that cannot be traded or appraised (a coin the owner keeps) stays in the
   table and is named with `--fixed SYM`: it is never traded and the return figures leave it out. For another
   person's portfolio pass `--tag NAME`: its own input, advice, ledger and ticker map (`<date>_NAME_...`,
   `ledger_NAME.jsonl`, `tickers_NAME.json`), so it never overwrites the user's own.
2. **Run** `uv run python .claude/skills/portfolio-6y/scripts/advise.py output/analyses/portfolio/<date>_input.csv`
   (live prices; `--offline` uses the reveals' stored prices; `--live-top N` how many buyable names are priced live).
   - It resolves the user's symbols to pipeline tickers (`tickers.json` beside the input; the name decides between
     exchanges). If it stops on an UNRESOLVED symbol, ask the user which listing it is, add it to `tickers.json` and
     rerun. Print the resolution in the memo.
   - A holding without an outperform-15y appraisal stops the run: tell the user to appraise it with
     `outperform-15y` first (that skill's own rules and budget apply).
3. **Diagnose** (playbook §3.3), anew in every review (never carried over from an earlier one; see "Every review
   starts fresh"), for every holding that rule 1 sells, every holding with a loss, and every holding flagged under
   `Due` by `outperform-15y`'s report clock (`interim`, `new-report`, `overdue`, or `unverified`, even on a gain):
   read its memo (`output/analyses/<memo>`) and the gate notes in the advice JSON; check the moat and pricing power,
   accounting against cash flow and capex, debt against 50% of capital, and the current ratio; make **at most 2 web
   searches per name** for results or events newer than the appraisal (company releases, not prices or analyst
   views). Classify each: *temporary price drop* (thesis intact) or *permanent impairment*. If a newer report moves
   the thesis of a held name, rerun with `--stale T` and advise re-appraising it. If the diagnostic finds the
   failed gate was a mistake the newer facts undo, hold the sale back and say why (re-appraisal advised).
   List every **fragile** sale under "Held back — optional" with what keeping it costs (its edge); the user decides.
4. **Like for like** (user, Dec 14, 2026): run
   `uv run python .claude/skills/portfolio-6y/scripts/compare.py output/analyses/portfolio/<date>_advice.json`. It
   prints keep / A / B / C / sell all into the index fund / the index fund with fresh money on one basis, nominal and real,
   per year and as a 6-year total. Copy its table into the memo and the chat; never compute these figures in prose.
5. **Memo**: write `output/analyses/portfolio/<date>_advice.md` from the template below, then in the chat give the
   basis line, the "At a glance" table, the "Which one" bullets and the like-for-like table, in that order.

### Explaining the figures (user, Dec 14, 2026: "compare always apples with apples")
- Every return figure is the **yearly** return over **6 years**, **nominal USD**, **after the user's tax** (dividends
  each year, gains as if sold in year 6) and the trades' tax and fees paid today; P10 / P50 / P90 are 1 in 10 worse,
  the middle, 1 in 10 better. Say this once, at the top of every memo and every chat answer that shows figures, and
  give the real figure (`compare.py`) beside the nominal one whenever a figure is quoted.
- Put side by side only figures on the same basis:
  - the portfolio's rows (keep, A, B, C) against **"sell all, buy the index fund"**: both carry today's old gains;
  - a single name's **new-money** figure against the **index fund, fresh money**: both are new money;
  - a holding's **hold** figure (old gain taxed in year 6) against its **switch** figure (old gain taxed today), as
    rule 6 does; never a hold figure against a new-money figure.
- Never set a portfolio figure (simulated, names correlated) against a single name's or the index's figure, and
  never a 15-year figure against a 6-year one, or a before-tax one against an after-tax one.
- Each weight is a **share of the whole portfolio's value today**; say "to X%" when a buy tops up a holding.

### Every review starts fresh (user, Dec 14, 2026: new analyses never anchor on old ones)
- Before the memo is written, do not read earlier advice memos or advice JSON (`output/analyses/portfolio/*_advice.*`)
  or their ledger entries, nor quote an earlier review's diagnostic, verdict or picks. They are not evidence.
- The step-3 diagnostic is done anew in every review, from the appraisal memo, the advice JSON of this run and this
  review's own searches. "Carried over" is not a diagnostic.
- The memo does not explain itself against earlier reviews and does not say what changed since them. The ledger keeps
  the runs so the process can be judged later (Marks, *You Bet!*); that judging is a separate task, done only when
  the user asks for it.
- The same holds for the inputs this skill reads: an appraisal is used as the 15-year skill locked it, not as an
  earlier run of this skill described it.

## Memo template
```
# Portfolio review, <date>: 6-year after-tax plan
*Yearly return over 6 years, nominal USD, after your tax and the trades' fees; P50 the middle case, P10 the bad case (1 in 10). Prices live, <dates>.*

## At a glance (advise.py's "At a glance" table, copied as printed: one column per option)

**Which one:** at most three short bullets, one per option, each starting with its letter: what it buys you and what it costs (bad case, concentration, new names to research). No figures that are not in the table.

## How to read the figures (the basis, in two lines: yearly, 6 years, nominal USD, after tax and fees; P10/P50/P90)
## Like for like (compare.py's table: keep / A / B / C / sell all into the index / index fresh money; nominal, real, 6-year total; one line on what it shows)

## Orders and the rule behind each, per option (one line each: the rule, the figures that fired it; a forced sale (rule 7) marked as such with its net edge; what waits for the next review)
## Holdings (the script's table: weight, gain, 15y verdict, hold P10/P50/P90, rerating bounds, action)
## Impairment and drawdown diagnostic (step 3: per name, temporary drop or impairment, the evidence, the searches)
## Held back (any proposed trade not advised, and why)
## What the switches rest on (where the edge comes from: growth, payout or rerating; the no-rerating figure; the winner's-curse correction)
## Robustness (how often each sale fires under noise; the plan at bars of 4 and 5 points; options A and B)
## Derisk table (the script's table: the names that most raise the portfolio's P10, and what each costs in P50)
## Diversification (sector and country before and after; caps hit)
## Tax (per sale; losses realised and where they offset)
## Re-check (holdings to re-appraise; the watch signals of the largest positions; next review date)
## Sources (prices: live / stored, dates; tickers: a two-column table, symbol | pipeline ticker, only the ones that differ)
```
Readable at a glance (user, Dec 14, 2026): the top of the memo and the chat answer is a table and short bullets,
never a paragraph of figures; the ticker resolution goes at the end, never in the summary.
Partial sales (trims) may realise the oldest lots first (FIFO, where the tax law says so): the average gain used is
an approximation.
State plainly that the figures come from appraisals, not forecasts of prices, and that a sound decision can still
have a bad outcome.
