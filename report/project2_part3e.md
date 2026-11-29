# Project Part 2 - Question 3(e)

Our development-data inference is affected by post-selection: Part 1 exploration
examined charge-off relationships before we chose the inference predictors and
highlighted associations, including loan amount, lender location, and guarantee
bands. We then reused those development outcomes to estimate and test the
coefficients. Standard p-values and confidence intervals treat the selected
specification as fixed in advance, omitting uncertainty from these earlier
choices and potentially overstating the evidence.

The bootstrap in 3(c) refits the chosen formula rather than repeating the
selection process; the corrections in 3(d) address only the 34 reported tests,
not all earlier exploratory comparisons. Neither removes post-selection bias.
Fixing the specification before examining the holdout makes 3(b) a more
independent check of the selected associations, provided it is not revised
after seeing those results. We therefore treat development findings as
exploratory and avoid choosing new hypotheses from the holdout results.
