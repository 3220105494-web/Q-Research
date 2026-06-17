"""Audit & Memory page — audit timeline, failure memory, lineage."""
import streamlit as st

st.title("Audit & Memory")
st.caption("Complete audit trail and structured failure memory.")

# Audit timeline
st.subheader("Audit Timeline")
audit_events = [
    "12:00:00 — Agent created (run_id: agent_abc123)",
    "12:00:01 — Stage: INTAKE",
    "12:00:02 — Stage: MEMORY_REVIEW",
    "12:00:05 — Stage: PLAN_PROPOSED",
    "12:00:05 — Stage: WAITING_PLAN_APPROVAL",
]
for event in audit_events:
    st.text(f"  {event}")

# Failure memory
st.markdown("---")
st.subheader("Failure Memory")

failure_categories = ["data_quality", "lookahead", "overfit", "high_turnover", "cost_sensitive", "unstable", "duplicate", "insufficient_coverage"]
selected_category = st.selectbox("Filter by failure category", ["All"] + failure_categories)

st.info("No failures recorded yet. Complete a research run to populate failure memory.")

# Factor lineage
st.markdown("---")
st.subheader("Factor Lineage")
st.info("Factor lineage tracks the evolution of factors across experiments. Run multiple experiments to see the lineage graph.")

# Filter controls
col1, col2 = st.columns(2)
with col1:
    st.selectbox("Scope", ["All", "Project", "Experiment"], disabled=True)
with col2:
    st.selectbox("Visibility", ["All", "Blocking only", "Warnings only"], disabled=True)

st.caption("Run the agent to populate audit events, failure memory, and factor lineage.")
