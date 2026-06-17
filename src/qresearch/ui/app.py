"""Q-Research Streamlit UI — multi-page application."""
import streamlit as st

st.set_page_config(
    page_title="Q-Research",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Page Routing ────────────────────────────────────────────────────

PAGES = {
    "Home": "qresearch.ui.pages.01_home",
    "New Research": "qresearch.ui.pages.02_new_research",
    "Agent Run": "qresearch.ui.pages.03_agent_run",
    "Experiments": "qresearch.ui.pages.04_experiment",
    "Critic Report": "qresearch.ui.pages.05_critic_report",
    "Audit & Memory": "qresearch.ui.pages.06_audit_memory",
}


def main():
    st.sidebar.title("🔬 Q-Research")
    st.sidebar.caption("Auditable Quant Research Agent")

    page = st.sidebar.radio("Navigation", list(PAGES.keys()))

    # Show system status in sidebar
    with st.sidebar.expander("System Status"):
        st.write("Provider: fake (Demo Mode)")
        st.write("Dataset: synthetic")
        st.write("Network: disabled")

    # Route to selected page
    page_module = PAGES[page]
    try:
        __import__(page_module)
    except ImportError:
        st.error(f"Page {page} not available.")


if __name__ == "__main__":
    main()
