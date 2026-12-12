# Base rates for a 15-year hold (the outside view beyond the pipeline's 5 years)

The pipeline's records span about 5 years, so its base rates bound years 1–5 only. These published findings bound
the rest. Use them in step 3b: name the reference class, state what it says, and say why this company should depart
from it. Figures marked "about" are rounded from the sources; check the latest edition before quoting a decimal.

## Single stocks against the index
- **Most single stocks trail the market over long holds.** Bessembinder (2018, *Journal of Financial Economics*, "Do
  stocks outperform Treasury bills?"): about four in seven US common stocks returned less than one-month Treasury
  bills over their listed lives, and about 4% of companies account for all of the market's net wealth creation. The
  distribution is skewed: the median stock does worse than the mean.
- So a P(beat by 4 points a year) above about 50% is a strong claim. It needs a cheap price *and* durable economics,
  and the memo should say which of the two carries it (the reveal's implied growth line shows it).

## Beating the S&P 500 by 4 points a year
- **The unconditional prior is small.** Bessembinder's global study (64,000-odd stocks, 1990–2020) finds about 2.4%
  of firms account for all net wealth creation and only about a third beat the global market over 10 years. Taken
  together with the S&P 500 sitting above the world average, an estimate (not a published figure) is that about
  5–10% of listed stocks beat the S&P 500 by 4 points a year over 15 years. A screened, high-quality, cheap set should
  do better than that, but not by an order of magnitude.
- **The bar is forward-looking, not historical.** The S&P 500's past 20 years (about 11–12% a year) include a
  re-rating that today's valuation leaves no room for (`sp500.json`: trailing P/E and CAPE). The reveal compares the
  stock with the index's expected return from today's price (its bear, base and bull scenarios), so "S&P + 4" here
  is about 11%, not the 14–16% a backward-looking reading gives. If the index repeats its history, a name that just
  clears the bar will not have beaten it by 4 points; the memo should not claim more than the bar measures.
- **Lists of past winners are not a reference class.** Nvidia, Netflix or Monster were picked after the fact; many
  more companies in the same sectors with the same story failed (Bessembinder). Their traits (durable high returns,
  reinvestment runway, a moat, a sane starting price, steady fundamentals) are what the gates test; the names are
  not evidence.

## Growth does not persist
- **Growth persistence is close to chance.** Chan, Karceski & Lakonishok (2003, *Journal of Finance*, "The Level and
  Persistence of Growth Rates"): beyond what chance predicts, few firms sustain above-median growth of operating
  income for many consecutive years, and analysts' long-term growth forecasts are too optimistic and do not predict
  the growth that follows. A base case that carries a high past growth rate through 15 years goes against this.
- **Size caps growth.** Mauboussin & Callahan (2016, *The Base Rate Book*, Credit Suisse): the distribution of sales
  growth over 1, 3, 5 and 10 years narrows and falls as starting sales grow, and decade-long double-digit growth is
  rare for large companies. Use its table for the company's size band when the base case's sales growth runs above
  high single digits for a decade.
- **Practice here:** fade growth toward the economy's nominal rate (about 4–5% a year in US dollars) by the last five
  years unless a named runway (a share still to win, a market still forming, a reinvestment rate at a proven ROIIC)
  says otherwise.

## Returns on capital persist more than growth
- **High ROIC fades slowly.** Koller, Goedhart & Wessels (*Valuation*, McKinsey, several editions): ROIC is far more
  persistent than growth. Companies with high returns tend to keep above-median returns for a decade, while the
  spread over the median narrows. A moat shows up as a slow fade, not as no fade.
- **Practice here:** the exit multiple of a high-ROIC business may stay above a slow grower's (14–15 at most), but
  the growth that the ROIC can fund still fades (above).

## Owner-operators and family control (for the business gate's owner alignment)
- **Founders.** Fahlenbrach (2009, *Journal of Financial and Quantitative Analysis*): US founder-CEO firms earned
  about 4.4% a year above a four-factor benchmark after firm, age, tenure and industry controls (1993–2002), and still
  beat outside technology. Founders invested more in R&D and capex and made more focused acquisitions.
- **Families.** Credit Suisse Research Institute, *Family 1000* (2006–2022): listed firms with at least 20% family or
  founder ownership or votes beat their sectors by about 3% a year, in every region, and by about 5.4% among small
  caps. First- and second-generation firms beat third-generation-and-later ones by about 3.5% a year.
- **The caveat.** Concentrated control with votes above the cash-flow stake (dual class, pyramids), above all where
  minority law is weak, brings tunnelling, related-party leakage and VIE risk. Alignment means a stake that rises and
  falls with the minority's; control alone is not alignment.
- **Practice here:** these are averages over many firms, not a reason to raise one company's growth. Weigh alignment
  in capital allocation (payout, buybacks, acquisitions) and in `p_ruin_15y` / `ruin_recovery`. Source: the summary in
  `REFERENCES/Screening Long-Term Market Outperformers.pdf` (Pillar 6); check the originals before quoting a decimal.

## Survival over 15 years (for `p_ruin_15y`)
- **Default rates by credit grade.** S&P Global Ratings' annual global corporate default studies (1981 onward) give
  15-year cumulative default rates of about 1% for AAA–AA, about 2% for A, about 5% for BBB, about 13% for BB and about
  23% for B. `dossier.ruin_prior` maps net debt / EBIT, the Altman Z and the distress flag to a grade that resembles
  the balance sheet. It is a starting point, not a rating.
- **Equity ruin is more than default.** For a holder, ruin also covers expropriation, capital controls that trap the
  value, a contract-based structure (VIE) that fails, a take-private far below value, fraud, and delisting. The prior
  adds a state risk by sovereign spread (and for China and Hong Kong), and the analyst adds what the reports show
  (related-party dealings, a controlling holder, a regulator's reach).
- `ruin_recovery`: 0 for a VIE, fraud or expropriation; up to about 0.3–0.5 for a net-cash company that is delisted
  or taken private.
