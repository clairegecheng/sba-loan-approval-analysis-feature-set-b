# Project Part 2 - Question 3(d)

We treated the 34 development predictor coefficients in 3(a), excluding the
intercept, as one testing family. At the 5% level, 30 are significant without
adjustment. Bonferroni uses a raw p-value threshold of 0.05/34 = 0.00147 and
retains 27; unknown urban/rural status, arts/entertainment, and the pooled
rare-industry category lose significance. Benjamini–Hochberg at a 5% false
discovery rate retains all 30. The key loan, lender, and program findings
remain significant under both.

For the stakeholder, we would report Bonferroni-adjusted results to reduce the
risk of presenting any false positive among the 34 tested associations. With
valid individual p-values, it limits the probability of at least one false
rejection to 5%, regardless of dependence between tests. Benjamini–Hochberg is
less conservative: under its assumptions, it controls the expected fraction
of false rejections among rejected hypotheses. Neither correction establishes
practical importance or causality, nor does it account for earlier model
selection, discussed in 3(e).
