# The playbook, as this skill uses it

Source: `REFERENCES/Disciplined Portfolio Exit and Rebalancing Playbook_ Master Frameworks from Marks, Fisher,
Graham, and Klarman.pdf` (section numbers below are the PDF's). This page says what was kept, how it is made
operational, and where the skill departs from it.

## Kept

| Playbook | Rule in the skill |
|---|---|
| §1.2 Risk is permanent loss, not volatility (Klarman, Marks) | Decisions use the appraisal's P10 (bear) and ruin, never beta or past price moves. A switch must not worsen P10. |
| §1.2 Fundamental risk vs valuation risk; the Nifty Fifty | Valuation risk is in the figures: an expensive holding's multiple drifts toward the appraiser's exit, which lowers its 6-year return. Shown as the rerating bounds (drift / none / full). |
| §1.2 Countermeasures: diversification, margin of safety | Caps on buys: 20% a name, 25% a sector, 35% a country (China and Hong Kong as one). Buys only from names that passed the 15-year gates. |
| §1.2 Decision quality vs outcome (Marks, *You Bet!*) | Every run appended to `ledger.jsonl` with its inputs and expected figures; judged later on process. |
| §2.1 Mr. Market, emotional detachment | No action on price alone. Prices enter only through the appraisals' arithmetic. |
| §3.1–3.3 Temporary drop vs thesis impairment; the diagnostic workflow | Rule 1 (failed forensic or business gate -> exit) and step 3's diagnostic: moat and pricing power, accounting vs cash flow and capex, debt < 50% of capital, current ratio; at most 2 searches for newer reports (the stand-in for scuttlebutt). |
| §3.2 Dimson: more than one thing can happen | Bear/base/bull cases and the simulation, not a point forecast. |
| §1.2 Klarman: diversify across risks you cannot tell apart | Among buys within 1 point of the best, the better bear case (P10) goes first; caps by sector (25%) and country (35%) on buys. |
| §1.2 Risk is permanent loss; diversify across unrelated risks (Klarman, Marks) | Option C, derisk: the same outperform candidates, the money put where it raises the whole portfolio's simulated bad case (P10) most, its P50 never lower; a derisk switch must add 0.5 points of portfolio P10 after tax and fees. The derisk table shows each name's effect on the portfolio. |
| §1.2 Decision quality (Marks) | The robustness check reruns the rules on noisy figures; a sale that fires in under 70% of draws is shown as fragile and left to the user. |
| §4.1 Marks, *Selling Out*: selling is a comparison with the alternatives | Rule 6 compares holding with where the money would actually go, after the tax the sale costs. |
| §4.2 Fisher's three reasons to sell | Reasons 1–2 (analytical error, quality change) = rule 1, tax ignored. Reason 3 (a demonstrably superior opportunity) = rule 6, with a bar of 3 points a year after tax, a P10 no worse, and at least 1.5 points even if no multiple moves; the 1% fee on each side included. |
| §4.3 Trim only on a risk limit or a better alternative | Rule 3: trim above 20%. Never trim because the price rose. |
| §4.3 Super-growers; Durand's Petersburg paradox | The 15-year appraisals already cap growth and exit multiples; the skill adds the winner's-curse correction so the best-looking appraisal does not win on its noise. |
| §5.1 The investor's contract; Marks's market stages | The default is to hold. The skill proposes trades only when a rule fires. |
| §5.2 Time, not timing (Miller) | The no-rerating test: a switch must not depend on when the market rerates. |

## Departures (user, Dec 13, 2026)
- **Always fully invested.** The playbook's cash reserve (§1.1, Klarman's four functions of cash) and Graham's
  50/50 bands with a 25% minimum in bonds (§2.2) are not used. Cash is deployed at once into the best names
  available. The cost: no dry powder for a crash; the protection rests on diversification and the bear cases.
- **Tax-aware.** The playbook is written for tax-free institutions. Here every sale pays the investor's tax on the gain today, so
  a holding with a large gain needs a larger edge to be worth switching (rule 6 measures it after the tax).
- **Low turnover by rule.** At most 2 sales and 2 buys per review, and a 1% fee on each side. The playbook's
  "inactivity is a virtue" (Buffett via Marks), made a hard limit: the best two moves, not every move that clears
  the bar.
- **Always 2 sales** (user, Dec 15, 2026). Departs from §4.2 and §5.1 (hold unless a rule fires): rule 7 sells the
  holdings with the best net edge until there are 2 sales, even when no switch clears the bar, so tax and fees are
  paid for an edge that may be negative. The order prints that edge, so the cost is seen.
- **Size limit 20%** (user, Dec 15, 2026; was 12%).
- **Three options.** A (full universe), B (only add to existing positions, no new names to research), and C (derisk,
  raising the portfolio's simulated bad case P10 most with P50 never lower) are all shown; the user picks.
- **Horizon 6 years**, not "almost never" (Fisher): the figures run to year 6 and assume a sale then. The 15-year
  appraisal is the business view; the 6-year cut only changes what the price path contributes.
- **Scuttlebutt** (§3.1) is replaced by the pipeline's checks, the appraisal memo and at most 2 searches per name.
