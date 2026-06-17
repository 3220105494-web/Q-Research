"""Agent Run page — live status, graph timeline, approval cards."""
import streamlit as st

st.title("Agent Run")
st.caption("Monitor the research agent progress and approve critical actions.")

agent_id = st.text_input("Agent Run ID", value=st.session_state.get("last_agent_id", ""))

if not agent_id:
    st.info("Start a new research from the 'New Research' page to see agent progress.")
    st.stop()

# Status overview
st.subheader("Current Status")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Stage", "WAITING_PLAN_APPROVAL", delta=None)
with col2:
    st.metric("Candidates", "0")
with col3:
    st.metric("Trials", "0")
with col4:
    st.metric("Iterations", "0/3")

# Graph timeline
st.subheader("Graph Timeline")
timeline = [
    ("✅", "Intake", "completed"),
    ("✅", "Memory Review", "completed"),
    ("✅", "Planner", "completed"),
    ("⏸️", "Plan Approval", "waiting"),
    ("⏳", "Factor Generator", "pending"),
    ("⏳", "Validator", "pending"),
    ("⏳", "Executor", "pending"),
    ("⏳", "Evaluator", "pending"),
    ("⏳", "PRE_TEST Critic", "pending"),
    ("⏳", "Test Approval", "pending"),
    ("⏳", "Test Executor", "pending"),
    ("⏳", "FINAL Critic", "pending"),
    ("⏳", "Report", "pending"),
]
for icon, node, status in timeline:
    color = "green" if status == "completed" else ("orange" if status == "waiting" else "gray")
    st.markdown(f":{color}[{icon}] **{node}** — `{status}`")

# Approval card
st.markdown("---")
st.subheader("📋 Research Plan Approval")
st.info("**Status: WAITING_PLAN_APPROVAL** — Review the research plan before continuing.")
st.json({"objective": "Research A-share 5-day short-term reversal factor", "hypothesis": "Stocks that declined over the past 5 days will rebound", "candidate_budget": 3, "trial_budget": 10, "iteration_budget": 2})

col_a, col_r, col_rev = st.columns(3)
with col_a:
    if st.button("✅ Approve Plan", type="primary", use_container_width=True):
        st.success("Plan approved! Agent continuing...")
with col_r:
    if st.button("❌ Reject Plan", use_container_width=True):
        st.error("Plan rejected. Agent cancelled.")
with col_rev:
    if st.button("📝 Request Revision", use_container_width=True):
        st.warning("Revision requested. Agent will regenerate plan.")

# LLM & Tool call counters
st.markdown("---")
st.caption("⚠️ Test metrics are NOT displayed before formal access approval.")
