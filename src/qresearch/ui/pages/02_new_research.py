"""New Research page — input form and preset buttons."""
import streamlit as st

st.title("New Research")
st.caption("Define your research objective and parameters.")

# Preset buttons
st.subheader("Quick Presets")
preset_cols = st.columns(4)
with preset_cols[0]:
    if st.button("📉 5-Day Reversal", use_container_width=True):
        st.session_state.objective = "Research A-share 5-day short-term reversal factor. Holding period 5 days."
        st.session_state.strategy = "momentum_reversal"
with preset_cols[1]:
    if st.button("📈 20-Day Momentum", use_container_width=True):
        st.session_state.objective = "Research A-share 20-day momentum factor. Identify strong trending stocks."
        st.session_state.strategy = "momentum"
with preset_cols[2]:
    if st.button("📊 Vol-Price Correlation", use_container_width=True):
        st.session_state.objective = "Research the correlation between trading volume and price changes."
        st.session_state.strategy = "volume_price"
with preset_cols[3]:
    if st.button("🔻 Low Volatility", use_container_width=True):
        st.session_state.objective = "Research low-volatility anomaly in A-share market."
        st.session_state.strategy = "low_volatility"

st.markdown("---")

# Research form
with st.form("research_form"):
    objective = st.text_area(
        "Research Objective",
        value=st.session_state.get("objective", ""),
        height=100,
        placeholder="Describe your research goal in natural language...",
    )
    col1, col2 = st.columns(2)
    with col1:
        market = st.selectbox("Market", ["CN", "US", "DEMO"], index=0)
        holding_period = st.slider("Holding Period (days)", 1, 60, 5)
        max_candidates = st.slider("Max Candidates", 1, 10, 3)
    with col2:
        provider = st.selectbox("LLM Provider", ["fake", "deepseek"], index=0)
        max_trials = st.slider("Max Trials", 1, 20, 6)
        max_iterations = st.slider("Max Iterations", 1, 5, 3)

    submitted = st.form_submit_button("🚀 Start Research", type="primary", use_container_width=True)

    if submitted and objective:
        st.info("Starting research agent...")
        from qresearch.ui.client import create_agent
        result = create_agent(
            objective=objective,
            provider=provider,
            market=market,
            holding_period=holding_period,
            max_candidates=max_candidates,
            max_experiments=max_trials,
            max_iterations=max_iterations,
        )
        if "agent_run_id" in result:
            st.success(f"Agent started: {result['agent_run_id']}")
            st.session_state.last_agent_id = result["agent_run_id"]
        else:
            st.warning("Running in standalone mode. Agent started locally.")
