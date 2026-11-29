# Question 3(d): multiple testing

Run from the repository root:

```bash
uv run python -m src.multiple_testing
```

Input: saved development regression p-values from 3(a). This command does not
load loan records or refit either model. The family contains the 34 predictor
coefficients, excluding the intercept, and uses alpha = 0.05.

- `adjusted_coefficients.csv`: all 34 raw and adjusted p-values, decisions,
  original coefficient estimates, and standard intervals.
- `changed_coefficients.csv`: coefficients whose significance changes under
  either adjustment.
- `summary.json`: thresholds, counts, and changed terms.
- `run_metadata.json`: original results/source fingerprints and versions.

Bonferroni adjusts p-values as min(34*p, 1). Benjamini–Hochberg uses SciPy's
step-up adjustment, preserving coefficient order. Decisions use adjusted
p-value < 0.05, matching 3(a)'s convention.

There are 30 unadjusted rejections, 27 Bonferroni rejections, and 30 BH rejections.
Bonferroni removes unknown urban/rural status, arts/entertainment, and the
pooled rare-industry category. All practically emphasized loan/lender/program
terms remain significant. The report recommends Bonferroni for protecting
against any false positive across the family, conditional on valid individual
p-values. BH is shown as a less conservative comparison; its FDR guarantee
requires appropriate assumptions about the individual tests and dependence.
Neither method corrects model selection, confounding, or invalid standard errors.

The report is in `report/project2_part3c.tex`, which now contains 3(c)-(e),
and the standalone Markdown section is `report/project2_part3d.md`.
