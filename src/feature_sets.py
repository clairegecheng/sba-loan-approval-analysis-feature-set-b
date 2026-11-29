"""Feature-set definitions shared by every model. Column names refer to the output of
`preprocessing.clean`, which adds the derived columns listed here."""
from __future__ import annotations

from dataclasses import dataclass, field

from src import config


@dataclass(frozen=True)
class FeatureSet:
    name: str
    description: str
    numeric: list[str] = field(default_factory=list)       # imputed, optionally log1p-scaled
    log_numeric: list[str] = field(default_factory=list)   # heavy-tailed counts/amounts: log1p before scaling
    binary: list[str] = field(default_factory=list)        # 0/1 flags, imputed with 0, passed through
    categorical: list[str] = field(default_factory=list)   # imputed with "unknown", one-hot encoded

    @property
    def columns(self) -> list[str]:
        return self.numeric + self.log_numeric + self.binary + self.categorical


# Business characteristics known at approval: who is borrowing, where, in what industry.
SET_A = FeatureSet(
    name="A",
    description="Business characteristics only: industry, geography, size, age, franchise status.",
    log_numeric=["NoEmp", "CreateJob", "RetainedJob"],
    binary=["is_franchise"],
    categorical=["State", "naics_sector", "NewExist", "UrbanRural"],
)

# Set A plus the structure of the proposed loan and the lender relationship.
# Term is excluded because its recorded values for charged-off loans do not reflect the
# approval-time term; SBA_Appv is excluded because it equals GrAppv times the guaranteed share.
# The guaranteed share is categorical because charge-off rates are not monotone across its levels.
SET_B = FeatureSet(
    name="B",
    description="Business characteristics plus approval-time loan amount, guarantee, program flags and lender information.",
    log_numeric=SET_A.log_numeric + ["GrAppv"],
    binary=SET_A.binary + ["lender_in_state"],
    categorical=SET_A.categorical + ["guarantee_band", "RevLineCr", "LowDoc", "BankState"],
)

FEATURE_SETS: dict[str, FeatureSet] = {fs.name: fs for fs in (SET_A, SET_B)}

FORBIDDEN_AS_FEATURES = set(config.LEAKAGE_COLUMNS) | set(config.TIME_COLUMNS) | set(config.DESCRIPTIVE_ONLY_COLUMNS) | {config.TARGET}


def get(name: str) -> FeatureSet:
    try:
        return FEATURE_SETS[name]
    except KeyError:
        raise KeyError(f"Unknown feature set {name!r}; choose from {sorted(FEATURE_SETS)}") from None


for _fs in FEATURE_SETS.values():
    _bad = FORBIDDEN_AS_FEATURES & set(_fs.columns)
    if _bad:
        raise ValueError(f"Feature set {_fs.name} contains forbidden columns {sorted(_bad)}")
