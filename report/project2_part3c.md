# Project Part 2 - Question 3(c)

We drew 1,000 development samples of 405,870 loans with replacement (seed 226 for reproducibility) and refitted the fixed logistic specification, retaining its transformations and reference categories. All fits converged. The 2.5th and 97.5th percentiles give pointwise 95% intervals for all 35 coefficients, including the intercept; full results are saved in `results/project2_bootstrap/coefficient_intervals.csv`.

| Adjusted relationship | Standard 95% OR interval | Bootstrap 95% OR interval |
|---|---:|---:|
| Loan amount doubles | (0.897, 0.908) | (0.898, 0.908) |
| Lender in borrower's state | (0.488, 0.505) | (0.487, 0.505) |
| 85% vs. 75% guarantee | (1.710, 1.829) | (1.709, 1.826) |
| 100% vs. 75% guarantee | (0.155, 0.182) | (0.155, 0.182) |
| Revolving credit: Y vs. N | (0.619, 0.645) | (0.619, 0.644) |
| LowDoc: Y vs. N | (0.558, 0.607) | (0.558, 0.607) |

Interval widths are similar (bootstrap/standard ratios 0.93–1.05), and the key findings in 3(a) are unchanged. Excluding the intercept, 30 standard and 31 bootstrap intervals exclude zero. Accommodation/food services is the only change: its log-odds interval shifts from (-0.05739, 0.00016) to (-0.05838, -0.00091). This borderline difference is not substantively persuasive and is sensitive to finite bootstrap resampling.

For the stakeholder, we would report bootstrap intervals, with standard intervals as a cross-check: they measure variation under resampling observed loans without relying on the model-based variance formula. Both assume independent loans; neither accounts for shared-lender dependence or the earlier model-selection process.
