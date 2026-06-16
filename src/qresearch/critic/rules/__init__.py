"""Critic rule implementations."""
from qresearch.critic.rules.base import BaseRule
from qresearch.critic.rules.data_quality import (
    DataBlockingIssuesZeroRule,
    DataContentHashVerifiedRule,
    DataDateCoverageSufficientRule,
    DatasetReadyRule,
)
from qresearch.critic.rules.execution import (
    CostBurdenAcceptableRule,
    EntryFillRatioAcceptableRule,
    TurnoverAcceptableRule,
)
from qresearch.critic.rules.factor_behavior import (
    TestDirectionSupportedRule,
    ValidationDirectionSupportedRule,
)
from qresearch.critic.rules.leakage import (
    FactorLeakageScanCleanRule,
    TestAccessAfterFreezeRule,
    TrainValidationTestNonOverlapRule,
)
from qresearch.critic.rules.overfitting import (
    SelectionUsedValidationOnlyRule,
    TestNotUsedForDedupRule,
    TrialBudgetRespectedRule,
)
from qresearch.critic.rules.reproducibility import (
    ArtifactHashesMatchRule,
    GitCommitRecordedRule,
)
from qresearch.critic.rules.stability import (
    FoldCompletionRatioRule,
    NoTestSignFlipRule,
    TrainToValidationStabilityRule,
    ValidationToTestStabilityRule,
)
from qresearch.critic.rules.statistics import (
    ICRankICDefinedRule,
    PairCoverageSufficientRule,
    ValidDateCountSufficientRule,
)

__all__ = [
    "BaseRule",
    "DatasetReadyRule", "DataBlockingIssuesZeroRule", "DataContentHashVerifiedRule",
    "DataDateCoverageSufficientRule",
    "FactorLeakageScanCleanRule", "TrainValidationTestNonOverlapRule", "TestAccessAfterFreezeRule",
    "ValidDateCountSufficientRule", "PairCoverageSufficientRule", "ICRankICDefinedRule",
    "ValidationDirectionSupportedRule", "TestDirectionSupportedRule",
    "TrainToValidationStabilityRule", "ValidationToTestStabilityRule",
    "NoTestSignFlipRule", "FoldCompletionRatioRule",
    "CostBurdenAcceptableRule", "TurnoverAcceptableRule", "EntryFillRatioAcceptableRule",
    "TrialBudgetRespectedRule", "SelectionUsedValidationOnlyRule", "TestNotUsedForDedupRule",
    "ArtifactHashesMatchRule", "GitCommitRecordedRule",
]
