# Project Part 2 - Section 4

## 4. Stakeholder guidance

### 4(a). What the results mean for the Director of Credit Risk

**Use the model to prioritize closer review.** About one in four loans in our data (25.5%) was charged off, meaning the lender recorded it as a loss. The model distinguished higher-risk from lower-risk loans about as well on the holdout as during development (Section 2). This supports using its scores to help organize a review queue, but does not establish how many loans to review or justify automatic approval or denial. The data cover only historically approved loans, so performance on new applications would need separate validation.

**Use loan characteristics to guide investigation, rather than set rejection rules.** Loans from banks in the same state as the business had roughly half the charge-off odds of loans from out-of-state banks, after accounting for the other recorded characteristics. SBA coverage also showed large differences: compared with 75% coverage, 85% coverage was associated with higher odds and 100% coverage with lower odds. Loans with revolving credit, which allows repeated borrowing and repayment, and loans using LowDoc, an application process requiring less paperwork, had lower odds than their comparison groups. Doubling the loan amount had a smaller association: about 10% lower odds. These are changes in odds, not percentage-point changes in risk.

These main relationships reappeared in the holdout and remained significant after the Bonferroni correction (Section 3). However, with about 400,000 development loans, even small differences can be statistically significant. The director should consider the size of a relationship and the cost of further review, rather than significance alone. The findings identify questions to investigate; they do not show that changing a loan's terms would improve repayment.

### 4(b). Why causality matters for SBA coverage

The SBA is a U.S. government agency that covers part of the bank's loss if a borrower cannot repay. A 75% guarantee on a $100,000 loan covers $75,000 of the loan, subject to program rules; the borrower still owes the full amount. Coverage depends on the program and loan size, so it is not simply a percentage the bank can freely choose.

The director needs to know whether coverage itself affects repayment or merely identifies different kinds of loans. If greater coverage causes banks to monitor borrowers less closely because they bear less of the loss, stronger monitoring could help. If coverage only reflects differences in borrowers and programs, changing the percentage would not address those underlying risks. Our results do not establish which explanation is correct.

### 4(c). Why the evidence does not establish causality

**The coverage groups contain different loans.** In our development data, 99.9% of loans with 85% coverage are $150,000 or smaller, while 94% of loans with 75% coverage are larger. The overall charge-off rates are 31% and 18%, respectively, but among loans of $50,000–$150,000 they are closer: 19% and 14%. Loan size therefore explains part of the raw difference. Loans with 90% coverage appear almost only in FY 2009–2010, making coverage difficult to separate from economic conditions. Missing credit scores, collateral values, and business finances leave further differences unaccounted for.

**We observe only loans that banks approved.** Banks may require stronger borrowers when less of the loan is covered. The 75% group could therefore look safer because of who was approved, even if coverage itself had no effect.

**Recorded coverage may not describe the original lending decision.** We calculate coverage from recorded guaranteed and approved amounts, which may have been updated after approval. The 100% group has only 3% charged off, but the data do not establish whether this reflects a particular program or recording practice. Its low loss rate is not evidence that full coverage would make other loans safer.

Together, these limitations make coverage useful as a review clue, but do not support changing coverage to reduce risk.

### 4(d). What additional evidence would help

A stronger study would compare otherwise similar loans receiving different coverage because of SBA rules. One possibility is to examine loans just below and above the $150,000 boundary; another is to study the 2009 coverage change. Neither comparison automatically isolates coverage: researchers would need to check whether lenders adjusted loan sizes around the boundary, whether other rules changed, and whether economic conditions explain differences over time.

These studies would require exact loan amounts, approval dates, and program codes, and their conclusions would apply mainly near the boundary or policy change. Random assignment would provide clearer evidence, but a single bank cannot freely assign coverage under SBA rules. Adding credit scores and collateral values from bank records is more practical and would improve comparisons, while still leaving possible unmeasured differences.
