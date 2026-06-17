"""Shared Streamlit UI components."""
import streamlit as st


def approval_card(title: str, subject_hash: str, status: str):
    """Render an approval card with object hash."""
    with st.container(border=True):
        st.subheader(f"📋 {title}")
        st.caption(f"Subject Hash: `{subject_hash}`")
        st.info(f"Status: **{status}**")
        return st


def metric_row(metrics: dict[str, str | None]):
    """Render a row of metrics."""
    cols = st.columns(len(metrics))
    for i, (label, value) in enumerate(metrics.items()):
        with cols[i]:
            st.metric(label, value or "—")
