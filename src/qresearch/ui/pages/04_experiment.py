"""Experiment page — candidate list, DSL, metrics, lineage."""
import streamlit as st

st.title("Experiments")
st.caption("View candidate factors and their evaluation results.")

st.info("Run an agent from the 'New Research' page to see experiment results here.")

# Candidate list (placeholder)
st.subheader("Candidate Factors")
candidates = st.tabs(["Candidate 1", "Candidate 2", "Candidate 3"])

with candidates[0]:
    st.code("NEG(CS_RANK(RETURN(CLOSE_ADJ,5)))", language="text")
    st.caption("Canonical DSL | Factor Hash: a1b2c3d4")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Train RankIC", "—", help="Not yet computed")
    with col2:
        st.metric("Valid RankIC", "—", help="Not yet computed")
    with col3:
        st.metric("Test RankIC", "🔒", help="Hidden before test approval")

with candidates[1]:
    st.code("CS_RANK(RETURN(CLOSE_ADJ,5))", language="text")
    st.caption("Canonical DSL | Factor Hash: e5f6g7h8")

with candidates[2]:
    st.code("MA(CLOSE_ADJ,10)", language="text")
    st.caption("Canonical DSL | Factor Hash: i9j0k1l2")

st.markdown("---")
st.caption("⚠️ Test metrics are locked until human approval and PRE_TEST critic pass.")
