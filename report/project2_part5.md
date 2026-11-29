# Project Part 2 - Section 5

## 5. AI use

**(a) AI tools used.** We used Claude Code for assistance with data preparation, preprocessing, exploratory analysis, and code implementation, and OpenAI Codex for report editing and checking methodological explanations against the code. We checked notebook inputs against the development-only loader, compared reported statistics with saved analysis outputs, and reviewed features for potential leakage.

**(b) Where AI helped and where it did not.** AI was most helpful in implementing code and suggesting questions to investigate. It helped implement data preparation and automated checks, including checks designed to detect unintended use of the holdout data. It also suggested investigating whether recorded loan terms contained information that became available only after approval. Our checks raised enough concern to exclude this feature.

AI was less helpful in producing concise writing for readers without our project background: its first drafts were often too long and too technical, so we cut and rewrote them. It also presented some claims and interpretations with more confidence than the evidence supported. Factual claims and statistical interpretations therefore needed checking.

*Example of a verified contribution.* AI-assisted review identified a misleading interpretation in our stakeholder guidance: we had described the model's average precision of 0.5584 as meaning that about 56% of reviewed loans would be charged off. Checking the saved evaluation output confirmed that this figure was average precision, not the share of charged-off loans in a specified review queue. That share depends on how many loans are selected for review. We removed the unsupported claim and revised the recommendation to focus on risk ranking, with review capacity and decision costs still to be determined.
