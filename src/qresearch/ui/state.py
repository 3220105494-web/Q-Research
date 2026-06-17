"""UI session state and permission management."""
from __future__ import annotations

from enum import Enum


class UIState(str, Enum):
    """UI states matching agent stages."""
    WAITING_PLAN_APPROVAL = "WAITING_PLAN_APPROVAL"
    WAITING_TEST_APPROVAL = "WAITING_TEST_APPROVAL"
    FINAL_REVIEW = "FINAL_REVIEW"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


# Permissions: what actions are allowed in each state
STATE_PERMISSIONS: dict[str, list[str]] = {
    UIState.WAITING_PLAN_APPROVAL: ["approve_plan", "reject_plan", "request_revision"],
    UIState.WAITING_TEST_APPROVAL: ["approve_test", "reject_test"],
    UIState.RUNNING: ["view_status", "cancel_agent"],
    UIState.FINAL_REVIEW: ["view_report", "download_report"],
    UIState.COMPLETED: ["view_report", "download_report", "reproduce"],
    UIState.CANCELLED: ["view_status"],
}


def is_test_visible(state: str) -> bool:
    """Test metrics are only visible after formal test access."""
    return state in (
        UIState.FINAL_REVIEW,
        UIState.COMPLETED,
    )


def can_modify(state: str) -> bool:
    """After FINAL_REVIEW, no modifications allowed."""
    return state not in (
        UIState.FINAL_REVIEW,
        UIState.COMPLETED,
    )
