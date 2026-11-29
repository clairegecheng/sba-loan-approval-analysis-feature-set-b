# Project 1 - Questions 1-5

## 1. Stakeholder and decision

Our stakeholder is the Director of Credit Risk at a commercial bank participating in SBA loan-guarantee programs. The bank retains exposure despite the partial guarantee, so the director wants to identify loans requiring closer underwriting review [1].

We predict **whether an SBA-backed loan will be charged off**, using information available after the bank proposes loan terms but before its credit decision and SBA commitment. Predictions could guide manual review, documentation requests, or reconsideration of loan structure. Because the dataset contains only approved loans and omits important underwriting information, the model supports judgment rather than automatic approval or denial.

## 2. Outcome

The binary outcome is `MIS_Status`: charged off (`CHGOFF` = 1) or paid in full (`P I F` = 0). Charge-off directly reflects the stakeholder’s concern about credit losses and requires no constructed threshold. Of 899,164 records, 897,167 have a known outcome, including 17.6% charged off; we exclude the 1,997 unlabeled records.

## 3. Dataset

### (a) Source and technical criteria

We use `SBAnational.csv` from Kaggle [2], curated by Li, Mickel, and Taylor from SBA administrative records [3]. Each row represents a distinct SBA-guaranteed loan. These are real observations, and the dataset meets the course’s size and predictor requirements.

Our 14 predictors combine numeric business and loan measures—employees, jobs expected to be created and retained, and approved amount—with categorical business characteristics, industry, borrower and lender location, program flags, and guarantee level. Identifiers, names, time variables, and post-decision information are excluded; Section 5 explains additional exclusions and encoding choices.

We treat separate loan contracts as approximately independent, although shared borrowers, lenders, and economic conditions may induce dependence. Explicit blanks affect at most 0.5% of records per predictor; coded missingness and its treatment are discussed in Section 5.

SBA permits reproduction with acknowledgment [4], and the curators’ article is published under CC BY 4.0 [3]. We acknowledge SBA, the curators, and the Kaggle mirror.

### (b) Sample suitability

The data combine underwriting characteristics with realized repayment outcomes. Before splitting, we restricted eligibility to FY 1989–2010, leaving 861,225 labeled loans. Earlier records are sparse and have unusually high charge-off rates, raising concerns about selective survival. Later cohorts over-represent early defaults because the curators excluded loans still open in 2014 [3].

Development-set exploration subsequently motivated restricting the analysis to FY 2001–2010, when key fields were consistently recorded (Section 5(a)).

### (c) Duplicates

The eligible sample contains no exact duplicate rows or repeated loan numbers. We retained 148 records identical except for loan number because each represents a separately identified loan.

## 4. Holdout set

After eligibility and duplicate checks, we saved a random 80/20 split of the eligible sample using seed **226**: **688,980 development loans** and **172,245 holdout loans**. Saved loan IDs and a manifest containing file hashes make the split reproducible.

The subsequent FY 2001–2010 restriction was chosen using development data only. It leaves **405,870 development loans**, with a 25.5% charge-off rate; the same restriction will be applied to the holdout in Part 2.

Part 1 exploration and modeling use a development-only loader. Source-dataset descriptions for Section 3 and eligibility/duplicate checks did not determine the random split assignments. The preparation notebook now limits pre-split displays to schema and eligibility/duplicate counts, with row previews and missingness summaries after the split. An optional raw-date term diagnostic previously filtered to development IDs before calculating statistics; it has been removed to keep EDA from reloading the raw file. The saved split and modeling inputs are unchanged.

## 5. Data description and exploration

Unless stated otherwise, results use the **405,870 development loans approved in FY 2001–2010**.

### (a) Data collection and limitations

The SBA records loans at commitment and records their repayment outcomes later. The curators retained only approved loans with known outcomes by 2014 [3]. Consequently, the data exclude denied applications and over-represent early defaults among recent approvals, motivating the FY 2010 cutoff.

Recording practices also changed over time. In the full development sample, urban/rural status is almost universally undefined before FY 2000, industry is missing for about 55% of loans before FY 2001, and job counts are usually zero before FY 1999 (Fig. 1b). These patterns allow a logistic model using feature set B to distinguish pre-2001 loans with AUC 0.99. We therefore begin the analysis in FY 2001, when urban/rural and industry fields become consistently recorded; this cutoff follows completeness rather than outcomes.

The restriction reduces, but does not eliminate, differences across eras. Within the analysis window, charge-off rates range from 11.7% in FY 2001 to 42.7% in FY 2007 (Fig. 1a), and features still partly identify approval era. A model without time predictors cannot directly account for these economic conditions. The records also omit credit scores and collateral values, and some fields may have been updated after approval.

### (b) Associations with charge-off

We rank predictors by single-feature, five-fold cross-validated ROC AUC, encoding each feature using training-fold charge-off rates; 0.5 indicates no predictive information (Fig. 1c). Excluding recorded term, the strongest predictors are lender state (0.63), approved amount (0.62), lender location relative to the borrower (0.61), and guaranteed-share band (0.59). Charged-off loans are smaller, with a median approved amount of $40,000 versus $70,000 for paid-in-full loans.

The weakest predictors are new versus existing business status (0.503), franchise status (0.51), `LowDoc` (0.52), and urban/rural status (0.53). Charge-off rates nevertheless vary substantially across industry and geography: 12–15% in mining, health care, and agriculture versus 31–33% in real estate and finance; state rates range from 9% in North Dakota to 36–37% in Florida and Georgia.

Two results are surprising. Revolving credit lines appear riskier across the full development sample (26% versus 14%), but the difference reverses slightly within FY 2001–2010 (28% versus 30%), revealing an era-dependent association. Recorded loan term is exceptionally predictive (AUC 0.91): standard terms of 5, 7, 10, 15, 20, or 25 years appear in 75% of paid-in-full loans but only 2.3% of charged-off loans. This sharp difference suggests that recorded terms may reflect later servicing changes rather than the terms originally proposed at approval. Using them could therefore leak information about subsequent repayment problems into an approval-time prediction. Because we cannot verify that the recorded values were available at approval, we exclude `Term` and the real-estate indicator derived from it.

### (c) Relationships among predictors

Gross and SBA-guaranteed amounts are nearly identical in rank (Spearman ρ = 0.99). We retain gross amount and guaranteed share and drop the redundant guaranteed amount, reducing numeric variance inflation factors from above 190 to below 1.8. Guaranteed share is categorical because its relationship with charge-off is non-monotonic (Fig. 1d).

Employees correlate with retained jobs (ρ = 0.47) and loan amount (0.41). Surprisingly, retained jobs barely correlate with loan amount (0.02) and correlate negatively with guaranteed share (−0.27). The strongest categorical associations are borrower with lender state (Cramér’s V = 0.57), and guarantee band with revolving-credit and `LowDoc` status (0.46 and 0.40).

### (d) Natural subgroups

Out-of-state lenders account for 58% of loans and have approximately twice the charge-off rate of in-state lenders (33% versus 16%). `LowDoc` loans (6%) are larger (median $84,800 versus $50,000), have higher guarantees, and charge off less (15% versus 26%). New businesses (28%) use `LowDoc` and franchising more frequently but have similar charge-off rates to existing businesses. Credit lines (35%) are smaller than other loans ($30,000 versus $80,000) and have lower guaranteed shares.

### (e) Missing values

Within the analysis window, explicit missing values are rare. The main exception is coded missingness in revolving-credit status: 36% of records fall outside Y/N, with a 20% charge-off rate versus 29% for documented values. Undefined urban/rural, `LowDoc`, and industry values affect 1.3%, 0.7%, and less than 0.1%, respectively.

We retain these observations, assigning missing or undocumented categorical values an `unknown` level and median-imputing numeric values. This preserves information in missingness while avoiding unnecessary exclusions. All learned preprocessing is fitted within each cross-validation training fold.

## 6. Prediction

*(Draft of the feature-set part of 6(d) for the modeling owner; algorithm choices, tuning, and results to be added.)*

### (d) Feature sets

Both feature sets contain only information the bank has before its credit decision, and both exclude identifiers, dates, fiscal year, and post-decision fields (Section 1). They differ by *when* in underwriting the prediction could be made:

- **Set A — business profile (8 covariates).** Employees, jobs to be created and retained, new vs. existing business, franchise status, industry sector, urban/rural location, and borrower state. These are known when an application arrives, so a Set A model could screen applications at intake, before the loan is structured.
- **Set B — business, proposed loan, and lender (14 covariates).** Set A plus gross approved amount, SBA-guaranteed share (as program bands), revolving-credit and `LowDoc` flags, lender state, and whether the lender is in the borrower's state. These are fixed once the bank proposes the loan, matching the decision point in Section 1.

**Why the difference might matter.** In the exploratory analysis the loan and lender covariates are among the strongest single predictors (lender state AUC 0.63, loan amount 0.62, in-state lender 0.61, guarantee band 0.59), while several business covariates carry little signal (business age 0.50, franchise 0.51) (5(b), Fig. 1c). We therefore expect Set B to predict better, and the size of the gap tells the director how much the proposed loan structure and lender relationship add beyond the borrower's profile. The B covariates are also levers the bank controls or can investigate, such as loan size and guarantee level.

**Encoding choices from Section 5.** Counts and amounts are log-transformed for linear models because they are heavy-tailed; the guaranteed share is categorical because charge-off is not monotone in it (5(c)); missing and undocumented codes form an explicit `unknown` level (5(e)).

**Considered and excluded.** `Term` and the real-estate flag derived from it, whose recorded values for charged-off loans do not reflect the approval-time term (5(b)); `SBA_Appv`, which equals the amount times the share (5(c)); the first three ZIP digits, which mostly refine `State` while adding hundreds of sparse levels; lender name, which adds over a hundred sparse levels while Set B already carries lender location; and a legal-form category parsed from business names, whose prevalence tracks the approval year and would act as a time proxy.

**Figure 1 (figure page; `report/figures/figure_page.png`).** Exploratory analysis of the development set. (a) Charge-off rate by approval year; shading marks the FY 2001–2010 analysis window. (b) Share of loans with uncoded fields by approval year. (c) Single-covariate cross-validated AUC; light bars are covariates excluded from the feature sets. (d) Charge-off rates by lender location, `LowDoc`, revolving credit line, and SBA-guaranteed share; dashed line is the overall rate. (e) Charge-off rate by recorded loan term; dark bars are standard whole-year terms. Panels (a)–(b) use all 688,980 development loans (FY 1989–2010); (c)–(e) use the 405,870 FY 2001–2010 development loans.

## References

[1] U.S. Small Business Administration. “SBA lender resources: Partnering with SBA loan programs.” https://www.sba.gov/sba-lenders/

[2] Mirbek Toktogaraev. “Should This Loan be Approved or Denied?” Kaggle. https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied

[3] Min Li, Amy Mickel, and Stanley Taylor (2018). “Should This Loan be Approved or Denied?: A Large Dataset with Class Assignment Guidelines.” *Journal of Statistics Education*, 26(1), 55-66. https://doi.org/10.1080/10691898.2018.1434342

[4] U.S. Small Business Administration. “About the SBA.gov website,” section “Reproduction of SBA content.” https://www.sba.gov/about-sba/open-government/about-the-sba-gov-website/
