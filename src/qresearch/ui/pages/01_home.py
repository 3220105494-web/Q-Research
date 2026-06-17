"""Home page — project overview and system status."""
import streamlit as st

st.title("Q-Research")
st.caption("Auditable Agentic Quantitative Research Platform")

# Four Core Principles
cols = st.columns(4)
with cols[0]:
    st.metric("Deterministic Metrics", "✓", "Tool-computed only")
with cols[1]:
    st.metric("Human-gated Test", "✓", "Approval required")
with cols[2]:
    st.metric("Failure Memory", "✓", "Structured lessons")
with cols[3]:
    st.metric("Reproducible", "✓", "Hash-verified")

st.markdown("---")

# System Status
st.subheader("System Status")
status_cols = st.columns(4)
with status_cols[0]:
    st.info("**Dataset**\nSynthetic (Demo)")
with status_cols[1]:
    st.info("**Provider**\nFakeLLM")
with status_cols[2]:
    st.info("**Projects**\n0")
with status_cols[3]:
    st.info("**Experiments**\n0")

st.markdown("---")

# Architecture overview
st.subheader("How It Works")
st.markdown("""
```
User Request → LangGraph Agent → Typed Tool Registry → Deterministic Quant Core
                                    ↓
                            Experiment Memory → Critic → Report
```

**Q-Research separates LLM reasoning from deterministic execution.**
- LLM proposes research plans and factor candidates
- Deterministic tools compute all metrics (IC, Sharpe, drawdown, etc.)
- Human approval required before accessing Test data
- Critic reviews results with evidence-based rules
- Every experiment is tracked and reproducible
""")
