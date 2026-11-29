"""Shared constants: paths, seed, sample window, and column roles."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_CSV = RAW_DIR / "SBAnational.csv"
DEV_PATH = PROCESSED_DIR / "dev.parquet"
HOLDOUT_PATH = PROCESSED_DIR / "holdout.parquet"
SPLIT_IDS_PATH = PROCESSED_DIR / "split_ids.csv"
MANIFEST_PATH = PROCESSED_DIR / "split_manifest.json"

SEED = 226
HOLDOUT_FRACTION = 0.20

# Approval fiscal years whose recorded outcomes are a representative sample of
# loans approved that year. Earlier years retain almost only charged-off loans;
# later years are censored by the 2014 data snapshot.
APPROVAL_FY_MIN = 1989
APPROVAL_FY_MAX = 2010

# First approval year of the analysis population. From FY 2001 onward, UrbanRural,
# NAICS and job counts are consistently recorded; before it their uncoded values
# identify the approval era. Applied identically to development and holdout rows
# after the split, so the split itself and its manifest are unchanged.
ANALYSIS_FY_MIN = 2001

ID_COLUMN = "LoanNr_ChkDgt"
RAW_TARGET = "MIS_Status"
TARGET = "default"
TARGET_MAP = {"CHGOFF": 1, "PIF": 0}

CURRENCY_COLUMNS = ["DisbursementGross", "BalanceGross", "ChgOffPrinGr", "GrAppv", "SBA_Appv"]

# Observed after the approval decision; removed from the processed files so they
# cannot enter any model.
LEAKAGE_COLUMNS = [
    "ChgOffDate",
    "ChgOffPrinGr",
    "BalanceGross",
    "DisbursementDate",
    "DisbursementGross",
]

# Known at approval but prohibited as predictors because the assignment bans
# time features. ApprovalDate is removed; ApprovalFY stays for sample
# definition and descriptive EDA only.
TIME_COLUMNS = ["ApprovalDate"]

# Kept in the processed files for sample definition and descriptive EDA only.
# Never a model feature.
DESCRIPTIVE_ONLY_COLUMNS = [ID_COLUMN, "Name", "ApprovalFY"]

EXPECTED_RAW_COLUMNS = [
    "LoanNr_ChkDgt", "Name", "City", "State", "Zip", "Bank", "BankState", "NAICS",
    "ApprovalDate", "ApprovalFY", "Term", "NoEmp", "NewExist", "CreateJob",
    "RetainedJob", "FranchiseCode", "UrbanRural", "RevLineCr", "LowDoc",
    "ChgOffDate", "DisbursementDate", "DisbursementGross", "BalanceGross",
    "MIS_Status", "ChgOffPrinGr", "GrAppv", "SBA_Appv",
]
