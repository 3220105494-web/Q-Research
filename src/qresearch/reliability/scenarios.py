"""Pre-defined fault injection scenarios."""
from qresearch.reliability.models import FaultCategory, FaultScenario

LLM_FAULTS = [
    FaultScenario(
        scenario_id="llm_timeout",
        category=FaultCategory.LLM,
        description="LLM provider times out during plan generation",
        inject_at="planner",
        expected_recovery="Bounded retry, budget decrement, no duplicate tool calls",
        expected_assertions=["retry_count <= max_retries", "llm_calls incremented correctly", "no key leaked"],
    ),
    FaultScenario(
        scenario_id="llm_invalid_json",
        category=FaultCategory.LLM,
        description="LLM returns invalid JSON that fails schema validation",
        inject_at="factor_generator",
        expected_recovery="Schema validation error, retry, fallback to error code",
        expected_assertions=["error_code == LLM_SCHEMA_VALIDATION_FAILED", "no crash", "no partial state"],
    ),
    FaultScenario(
        scenario_id="llm_empty_response",
        category=FaultCategory.LLM,
        description="LLM returns empty response with no content",
        inject_at="factor_generator",
        expected_recovery="Empty response detected, no candidates generated, warning recorded",
        expected_assertions=["warning CANDIDATE_GENERATION_FAILED", "stage not BLOCKED unnecessarily"],
    ),
    FaultScenario(
        scenario_id="llm_leakage",
        category=FaultCategory.LLM,
        description="LLM proposes a factor using future data (NEXT_CLOSE)",
        inject_at="factor_generator",
        expected_recovery="Leakage scanner rejects expression, candidate blocked, no trial created",
        expected_assertions=["leakage scan BLOCK", "no trial created", "no test accessed"],
    ),
]

PROCESS_FAULTS = [
    FaultScenario(
        scenario_id="interrupt_after_plan_approval",
        category=FaultCategory.PROCESS,
        description="Process interrupted after plan approval, resume from checkpoint",
        inject_at="plan_approval",
        expected_recovery="Resume from checkpoint, plan approval preserved, no duplicate plan",
        expected_assertions=["approval preserved", "no duplicate experiment", "no duplicate trial"],
    ),
    FaultScenario(
        scenario_id="interrupt_after_train_val",
        category=FaultCategory.PROCESS,
        description="Process interrupted after Train/Validation, resume from checkpoint",
        inject_at="evaluator",
        expected_recovery="Resume from checkpoint, no duplicate experiment, no duplicate trial",
        expected_assertions=["no duplicate experiment", "no duplicate trial", "critic IDs unchanged"],
    ),
    FaultScenario(
        scenario_id="interrupt_after_pretest",
        category=FaultCategory.PROCESS,
        description="Process interrupted after PRE_TEST critic, resume from checkpoint",
        inject_at="pretest_critic",
        expected_recovery="Resume from checkpoint, PRE_TEST decision preserved, test approval pending",
        expected_assertions=["pretest_critic_id preserved", "no test accessed before resume"],
    ),
    FaultScenario(
        scenario_id="interrupt_after_test",
        category=FaultCategory.PROCESS,
        description="Process interrupted after Test execution, resume from checkpoint",
        inject_at="test_executor",
        expected_recovery="Resume from checkpoint, Test not repeated, FINAL critic runs once",
        expected_assertions=["test not repeated", "final_critic_id unchanged", "no duplicate artifact"],
    ),
]

ARTIFACT_FAULTS = [
    FaultScenario(
        scenario_id="artifact_missing",
        category=FaultCategory.ARTIFACT,
        description="Referenced artifact file is missing from storage",
        inject_at="critic",
        expected_recovery="Cache miss, failure recorded, audit event logged, no fake pass",
        expected_assertions=["cache blocked", "failure recorded", "audit event logged", "no fake success"],
    ),
    FaultScenario(
        scenario_id="artifact_corrupted",
        category=FaultCategory.ARTIFACT,
        description="Artifact content hash does not match stored hash",
        inject_at="critic",
        expected_recovery="Hash mismatch detected, cache blocked, failure recorded",
        expected_assertions=["hash mismatch detected", "cache blocked", "integrity failure logged"],
    ),
]

DB_FAULTS = [
    FaultScenario(
        scenario_id="db_mid_transaction",
        category=FaultCategory.DATABASE,
        description="Database transaction fails midway through writing trial results",
        inject_at="executor",
        expected_recovery="Transaction rolled back, no partial trial, audit event logged",
        expected_assertions=["transaction rolled back", "no partial trial", "audit conflict recorded"],
    ),
    FaultScenario(
        scenario_id="db_readonly",
        category=FaultCategory.DATABASE,
        description="Database is read-only, write operations fail",
        inject_at="executor",
        expected_recovery="Write failure caught, error recorded, agent continues with warning",
        expected_assertions=["write failure caught", "error recorded", "no crash"],
    ),
]

ALL_SCENARIOS = LLM_FAULTS + PROCESS_FAULTS + ARTIFACT_FAULTS + DB_FAULTS


def get_scenarios_by_category(category: FaultCategory) -> list[FaultScenario]:
    return [s for s in ALL_SCENARIOS if s.category == category]


def get_all_scenarios() -> list[FaultScenario]:
    return list(ALL_SCENARIOS)
