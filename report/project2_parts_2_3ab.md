# Project Part 2 - Sections 2 and 3(a)-(b)

## 2. Prediction on the holdout set

We applied the final Part 1 specification - histogram gradient boosting with feature set B - to the 101,701 holdout loans approved in FY 2001-2010. The holdout was not used for model or feature selection. The fitted binary was intentionally excluded from Git, so our reproducible code first reconstructed and cached the deterministic Part 1 pipeline from its frozen selected-model file, using the same preprocessing, hyperparameters, seed, and all 405,870 development observations. If the original local `final_pipeline.joblib` is present, the code uses that file instead.

| Metric | Part 1 validation, mean (fold SD) | Holdout | Holdout - validation |
|---|---:|---:|---:|
| Average precision | 0.5549 (0.0054) | 0.5584 | +0.0035 |
| ROC-AUC | 0.7699 (0.0035) | 0.7710 | +0.0011 |
| Log loss | 0.47055 (0.00242) | 0.47043 | -0.00012 |

Higher average precision and ROC-AUC are better; lower log loss is better. Holdout prevalence was 25.58%, nearly the development prevalence of 25.51%. Holdout performance is slightly better on all three metrics, but every difference is smaller than one validation-fold standard deviation. We therefore see no meaningful evidence of validation-to-test deterioration. The close agreement supports the pipeline's ability to generalize to an independent random sample from the same eligible SBA-loan population. It does not establish performance for later years, denied applications, or other populations.

## 3. Inference

Before reading the holdout, we fixed an unpenalized logistic-regression specification using Part 1 development-only findings. The outcome is charge-off. Predictors are the base-2 log of gross approved amount, base-2 log of employees plus one, lender-in-borrower-state and franchise indicators, and categorical indicators for new/existing business, urban/rural status, guarantee band, revolving-credit status, LowDoc status, and two-digit industry sector. Retail trade is the industry reference; existing, urban, 75% guarantee, no revolving credit, and no LowDoc are the other references. Sectors with fewer than 500 development observations were pooled before holdout access. We fit this identical specification separately to development and holdout data.

### 3(a). Development-data model

We use two-sided tests at a 5% significance threshold and corresponding 95% confidence intervals. Excluding the intercept, 30 of 34 coefficients are statistically significant. The four that are not significant are franchise status and the wholesale-trade, finance/insurance, and accommodation/food industry indicators. Because the sample is large, we focus on estimates that are both precise and practically meaningful.

| Adjusted relationship | Development odds ratio (95% CI) | p-value |
|---|---:|---:|
| Loan amount doubles | 0.902 (0.897, 0.908) | <0.001 |
| Lender is in borrower's state | 0.496 (0.488, 0.505) | <0.001 |
| 85% vs 75% guarantee | 1.768 (1.710, 1.829) | <0.001 |
| 100% vs 75% guarantee | 0.168 (0.155, 0.182) | <0.001 |
| Revolving credit = Y vs N | 0.632 (0.619, 0.645) | <0.001 |
| LowDoc = Y vs N | 0.582 (0.558, 0.607) | <0.001 |

Conditional on the other included predictors, a doubling of approved amount is associated with about 9.8% lower odds of charge-off. Same-state lending is associated with about 50.4% lower odds. Guarantee bands have a large, non-monotone association: relative to a 75% guarantee, the odds are about 76.8% higher at 85% but 83.2% lower at 100%. Revolving-credit and LowDoc loans have about 36.8% and 41.8% lower adjusted odds than their respective reference groups.

Here, statistical significance means that, if the logistic specification and its standard-error assumptions were appropriate and the true conditional coefficient were zero, an estimate at least this incompatible with zero would occur less than 5% of the time. Equivalently, the 95% interval excludes zero on the log-odds scale, or one on the odds-ratio scale. It does not mean that an effect is large, important, or causal. These are adjusted associations among historically approved loans, and unmeasured credit quality, underwriting rules, selection into approval, and shared lender or economic conditions remain important limitations.

### 3(b). Holdout-data model and comparison

| Adjusted relationship | Development OR (95% CI) | Holdout OR (95% CI) |
|---|---:|---:|
| Loan amount doubles | 0.902 (0.897, 0.908) | 0.897 (0.887, 0.908) |
| Lender is in borrower's state | 0.496 (0.488, 0.505) | 0.511 (0.494, 0.529) |
| 85% vs 75% guarantee | 1.768 (1.710, 1.829) | 1.649 (1.541, 1.764) |
| 100% vs 75% guarantee | 0.168 (0.155, 0.182) | 0.168 (0.143, 0.197) |
| Revolving credit = Y vs N | 0.632 (0.619, 0.645) | 0.616 (0.591, 0.642) |
| LowDoc = Y vs N | 0.582 (0.558, 0.607) | 0.618 (0.568, 0.672) |

The practically important estimates retain their direction, magnitude, and statistical significance. All 35 development and holdout coefficient intervals, including the intercept, overlap. The holdout intervals are wider because it contains about one quarter as many observations.

Five smaller indicators that were significant in development are not significant in holdout: unknown urban/rural status and the construction, information, arts/entertainment, and pooled rare-industry indicators. Their point estimates generally retain the same direction, but their holdout intervals include zero. For example, the adjusted construction coefficient changes only from 0.056 to 0.049 on the log-odds scale, while its p-value changes from <0.001 to 0.090. This is consistent with lower holdout precision and the fact that a thresholded significance label can change even when the estimated association barely changes. No coefficient becomes newly significant, and none of the coefficient differences is large enough to produce non-overlapping development and holdout intervals. Overall, the holdout reproduces the substantive development findings; the few significance changes concern small or sparse categories rather than the relationships most relevant to the stakeholder.

These comparisons are descriptive rather than evidence that the samples represent different populations. Development and holdout were random subsets of the same FY 2001-2010 eligible population, so moderate sampling variation is expected. We also have not corrected for multiple testing in these sections; that issue belongs in Part 3(d).
