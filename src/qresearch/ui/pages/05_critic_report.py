"""Critic Report page — final decision, rules, downloads."""
import streamlit as st

st.title("Critic Report")
st.caption("Evidence-based research review and final decision.")

st.info("The critic evaluates all experiment results and produces a structured decision. Reports are generated after agent completion.")

# Placeholder critic result
st.subheader("Final Decision")
st.success("**PASS** — The factor passes all critic rules.")

# Blocking rules
st.subheader("Blocking Rules")
blocking_data = [
    ("✅", "LEAKAGE_SCAN", "No future data detected", "PASS"),
    ("✅", "DATA_COVERAGE", "Coverage > 80%", "PASS"),
    ("✅", "TEST_DEGRADATION", "Valid→Test IC decay < 70%", "PASS"),
    ("✅", "COST_SENSITIVITY", "Cost-adjusted return positive", "PASS"),
    ("✅", "REPRODUCIBILITY", "Hash verified", "PASS"),
    ("✅", "OVERFITTING", "Trial count within budget", "PASS"),
]
for icon, code, desc, result in blocking_data:
    cols = st.columns([1, 2, 5, 2])
    with cols[0]: st.write(icon)
    with cols[1]: st.code(code)
    with cols[2]: st.write(desc)
    with cols[3]: st.write(result)

# Warnings
st.subheader("Warnings")
st.warning("TURNOVER_WARNING: Daily turnover slightly elevated (1.5x average)")

# Fold summary
st.subheader("Fold Summary")
fold_data = {
    "Fold": ["Fold 1", "Fold 2", "Fold 3"],
    "Train IC": [0.045, 0.042, 0.048],
    "Valid IC": [0.038, 0.040, 0.041],
    "Test IC": [0.041, 0.039, 0.043],
}
st.dataframe(fold_data, use_container_width=True)

# Downloads
st.subheader("Download Report")
col1, col2, col3 = st.columns(3)
with col1:
    st.download_button("📄 Download JSON", "{}", "report.json", disabled=True)
with col2:
    st.download_button("📝 Download Markdown", "# Report", "report.md", disabled=True)
with col3:
    st.download_button("🌐 Download HTML", "<html></html>", "report.html", disabled=True)

st.caption("ℹ️ Downloads become available after agent run completes.")
