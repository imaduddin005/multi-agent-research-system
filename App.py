import streamlit as st
from pipeline import run_research_pipeline

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔎",
    layout="centered",
)

# ---------- Styling ----------
st.markdown("""
<style>
    .main { max-width: 820px; margin: 0 auto; }

    .hero-title {
        font-size: 2.1rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        color: #6b7280;
        font-size: 1.02rem;
        margin-bottom: 1.6rem;
    }

    div[data-testid="stTextInput"] input {cle
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        font-size: 1rem;
        border: 1.5px solid #e5e7eb;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #4f46e5;
        box-shadow: 0 0 0 1px #4f46e5;
    }

    div[data-testid="stButton"] button {
        background: #4f46e5;
        color: white;
        border-radius: 10px;
        padding: 0.6rem 1.4rem;
        font-weight: 600;
        border: none;
        width: 100%;
    }
    div[data-testid="stButton"] button:hover {
        background: #4338ca;
        color: white;
    }

    .report-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 2rem 2.2rem;
        margin-top: 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }

    .meta-row {
        display: flex;
        gap: 0.6rem;
        margin-bottom: 1.2rem;
        flex-wrap: wrap;
    }
    .pill {
        background: #eef2ff;
        color: #4338ca;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .score-pill {
        background: #ecfdf5;
        color: #047857;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown('<div class="hero-title">🔎 AI Research Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Enter a topic. The agent searches, reads the source, '
    'and writes a structured report.</div>',
    unsafe_allow_html=True
)

# ---------- Input ----------
col1, col2 = st.columns([5, 1.3])
with col1:
    topic = st.text_input(
        "Topic",
        placeholder="e.g. Attention Is All You Need",
        label_visibility="collapsed",
    )
with col2:
    run_clicked = st.button("Research", use_container_width=True)

# ---------- Run pipeline ----------
if run_clicked:
    if not topic.strip():
        st.warning("Enter a topic first.")
    else:
        status_box = st.empty()
        steps = [
            "Searching the web...",
            "Reading the top source...",
            "Drafting the report...",
            "Reviewing the report...",
        ]

        try:
            with st.spinner(steps[0]):
                result = run_research_pipeline(topic.strip())
            st.session_state["last_result"] = result
            st.session_state["last_topic"] = topic.strip()
        except Exception as e:
            st.error(f"Something went wrong while researching: {e}")
            st.session_state.pop("last_result", None)

# ---------- Display result ----------
if "last_result" in st.session_state:
    result = st.session_state["last_result"]
    shown_topic = st.session_state.get("last_topic", "")

    # Try to pull a score out of the critic feedback, e.g. "Score: 8/10"
    score_label = ""
    feedback = result.get("feedback", "")
    for line in feedback.splitlines():
        if line.strip().lower().startswith("score"):
            score_label = line.strip()
            break

    st.markdown('<div class="report-card">', unsafe_allow_html=True)

    meta_html = f'<div class="meta-row"><span class="pill">{shown_topic}</span>'
    if score_label:
        meta_html += f'<span class="score-pill">{score_label}</span>'
    meta_html += '</div>'
    st.markdown(meta_html, unsafe_allow_html=True)

    st.markdown(result.get("report", "_No report generated._"))

    st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("Critic feedback"):
        st.markdown(feedback if feedback else "_No feedback available._")

    with st.expander("Raw research (search results + scraped source)"):
        st.markdown("**Search results**")
        st.text(result.get("search_results", ""))
        st.markdown("**Scraped content**")
        st.text(result.get("scraped_content", ""))

    st.download_button(
        "Download report as Markdown",
        data=result.get("report", ""),
        file_name=f"{shown_topic.replace(' ', '_')}_report.md",
        mime="text/markdown",
        use_container_width=True,
    )