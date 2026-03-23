"""
app.py — Streamlit frontend for the Automated Web Research Assistant.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import base64
import os
import time
import threading
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
#  Page Config & Custom Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* ---- Import Premium Font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&display=swap');

    /* ---- Global Overrides ---- */
    html, body, .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ---- Hero Header ---- */
    .hero-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        border-radius: 16px;
        padding: 2.5rem 2rem;
        margin-bottom: 2rem;
        border: 1px solid rgba(255,255,255,0.06);
        position: relative;
        overflow: hidden;
    }
    .hero-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 50%, rgba(120, 80, 255, 0.08) 0%, transparent 50%),
                    radial-gradient(circle at 70% 80%, rgba(80, 200, 255, 0.06) 0%, transparent 50%);
        animation: float 8s ease-in-out infinite;
    }
    @keyframes float {
        0%, 100% { transform: translate(0, 0); }
        50% { transform: translate(-20px, 10px); }
    }
    .hero-header h1 {
        color: #ffffff;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0 0 0.3rem 0;
        position: relative;
        letter-spacing: -0.5px;
    }
    .hero-header p {
        color: rgba(255,255,255,0.55);
        font-size: 1rem;
        margin: 0;
        position: relative;
        font-weight: 400;
    }
    .hero-header .badge {
        display: inline-block;
        background: linear-gradient(135deg, #7c3aed, #2563eb);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
        position: relative;
    }

    /* ---- Glass Card ---- */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(124, 58, 237, 0.3);
        box-shadow: 0 4px 24px rgba(124, 58, 237, 0.08);
    }

    /* ---- Thought Trace Items ---- */
    .trace-item {
        display: flex;
        gap: 12px;
        padding: 10px 14px;
        margin: 4px 0;
        border-radius: 8px;
        background: rgba(255,255,255,0.02);
        border-left: 3px solid rgba(124, 58, 237, 0.4);
        animation: slideIn 0.3s ease-out;
        font-size: 0.88rem;
    }
    @keyframes slideIn {
        from { opacity: 0; transform: translateX(-12px); }
        to   { opacity: 1; transform: translateX(0); }
    }
    .trace-item .trace-agent {
        font-weight: 600;
        color: #a78bfa;
        white-space: nowrap;
        min-width: 110px;
    }
    .trace-item .trace-msg {
        color: rgba(255,255,255,0.75);
        line-height: 1.5;
    }
    .trace-item .trace-time {
        color: rgba(255,255,255,0.25);
        font-size: 0.72rem;
        margin-left: auto;
        white-space: nowrap;
        font-family: 'JetBrains Mono', monospace;
    }

    /* ---- Agent phase badges ---- */
    .phase-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0 4px 6px 0;
    }
    .phase-planner    { background: rgba(59, 130, 246, 0.15); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.3); }
    .phase-researcher { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .phase-writer     { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
    .phase-done       { background: rgba(124, 58, 237, 0.15); color: #a78bfa; border: 1px solid rgba(124, 58, 237, 0.3); }

    /* ---- Stats Row ---- */
    .stat-card {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.1), rgba(37, 99, 235, 0.1));
        border: 1px solid rgba(124, 58, 237, 0.15);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .stat-card .stat-value {
        font-size: 1.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #a78bfa, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-card .stat-label {
        font-size: 0.78rem;
        color: rgba(255,255,255,0.45);
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }

    /* ---- Pulse animation for "Running" state ---- */
    .pulse-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #34d399;
        margin-right: 8px;
        animation: pulse 1.4s infinite;
    }
    @keyframes pulse {
        0%   { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.5); }
        70%  { box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }
        100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
    }

    /* ---- Streamlit overrides ---- */
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        color: white !important;
        font-size: 1rem !important;
        padding: 0.8rem 1rem !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: rgba(124, 58, 237, 0.5) !important;
        box-shadow: 0 0 0 2px rgba(124, 58, 237, 0.15) !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        box-shadow: 0 4px 20px rgba(124, 58, 237, 0.35) !important;
        transform: translateY(-1px) !important;
    }

    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    /* footer {visibility: hidden;} */
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* ---- Sidebar Styling ---- */
    section[data-testid="stSidebar"] > div {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
#  Session State Defaults
# ---------------------------------------------------------------------------

if "research_running" not in st.session_state:
    st.session_state.research_running = False
if "research_complete" not in st.session_state:
    st.session_state.research_complete = False
if "final_state" not in st.session_state:
    st.session_state.final_state = None
if "thought_trace" not in st.session_state:
    st.session_state.thought_trace = []
if "start_time" not in st.session_state:
    st.session_state.start_time = None


# ---------------------------------------------------------------------------
#  Sidebar — Configuration
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    st.markdown("""
    <div class="glass-card" style="padding: 1rem;">
        <p style="font-size: 0.82rem; color: rgba(255,255,255,0.5); margin: 0;">
            API keys are loaded from your <code>.env</code> file.
            Create one from <code>.env.example</code>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Show key status
    keys = {
        "Google Gemini": bool(os.getenv("GOOGLE_API_KEY")),
        "Anthropic Claude": bool(os.getenv("ANTHROPIC_API_KEY")),
        "Tavily Search": bool(os.getenv("TAVILY_API_KEY")),
    }

    for name, ok in keys.items():
        icon = "✅" if ok else "❌"
        st.markdown(f"{icon} **{name}**")

    all_required = keys["Google Gemini"] and keys["Tavily Search"]

    if not all_required:
        st.error("Google Gemini and Tavily API keys are required.")

    if not keys["Anthropic Claude"]:
        st.info("Claude key not found — will use Gemini Pro for writing.")

    st.markdown("---")
    st.markdown("### 📖 How It Works")
    st.markdown("""
    1. **🗺️ Planner** decomposes your goal into 5 targeted search queries
    2. **🔬 Researcher** executes each query via Tavily AI, browses top-3 authority-ranked pages with Playwright, and runs Gemini Vision extraction
    3. **🔍 Critic** audits research for recency, diversity, and completeness (must score ≥85%)
    4. **✍️ Synthesizer** compiles everything into a cited Markdown report
    
    *The Critic can loop back to the Planner up to 3 times to fill knowledge gaps.*
    """)

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; font-size:0.72rem; color:rgba(255,255,255,0.25);'>"
        "Built with LangGraph • Gemini • Claude • Tavily • Playwright"
        "</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
#  Hero Header
# ---------------------------------------------------------------------------

st.markdown("""
<div class="hero-header">
    <div class="badge">Multi-Agent • LangGraph</div>
    <h1>🔬 AI Research Assistant</h1>
    <p>Enter a research topic and let a team of AI agents search, browse, analyze, and write a comprehensive report for you.</p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
#  Input Section
# ---------------------------------------------------------------------------

col_input, col_btn = st.columns([4, 1])

with col_input:
    research_goal = st.text_input(
        "Research Goal",
        placeholder="e.g., What are the latest breakthroughs in nuclear fusion energy?",
        label_visibility="collapsed",
        key="research_input",
    )

with col_btn:
    start_btn = st.button(
        "🚀 Research",
        disabled=st.session_state.research_running or not all_required,
        use_container_width=True,
        key="start_button",
    )


# ---------------------------------------------------------------------------
#  Research Execution
# ---------------------------------------------------------------------------

def run_pipeline(goal: str):
    """Run the research pipeline and update session state."""
    from agents import run_research

    final_state = run_research(
        goal,
        max_iterations=3,
        thread_id=f"streamlit_{int(time.time())}",
        use_persistence=False,
    )
    return final_state


if start_btn and research_goal:
    st.session_state.research_running = True
    st.session_state.research_complete = False
    st.session_state.final_state = None
    st.session_state.thought_trace = []
    st.session_state.start_time = time.time()

    # Run pipeline with a spinner
    with st.status("🔬 **Research in progress…**", expanded=True) as status:
        st.write("🗺️ Planning search queries…")

        try:
            final_state = run_pipeline(research_goal)

            st.session_state.final_state = final_state
            st.session_state.thought_trace = final_state.get("thought_trace", [])
            st.session_state.research_complete = True
            status.update(label="✅ **Research complete!**", state="complete", expanded=False)

        except Exception as exc:
            status.update(label="❌ **Research failed**", state="error")
            st.error(f"An error occurred: {exc}")

        finally:
            st.session_state.research_running = False


# ---------------------------------------------------------------------------
#  Results Display
# ---------------------------------------------------------------------------

if st.session_state.research_complete and st.session_state.final_state:
    state = st.session_state.final_state
    elapsed = time.time() - (st.session_state.start_time or time.time())

    # ---- Stats Row ----
    st.markdown("")
    c1, c2, c3, c4, c5 = st.columns(5)

    plan = state.get("research_plan", {})
    num_queries = len(plan.get("queries", [])) + len(plan.get("gap_queries", []))
    num_vault = len(state.get("raw_data_vault", []))
    num_visual = len(state.get("visual_analysis", []))
    num_screenshots = len(state.get("screenshots", []))
    num_iterations = state.get("iteration_count", 0)

    with c1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{num_queries}</div>
            <div class="stat-label">Search Queries</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{num_vault}</div>
            <div class="stat-label">Vault Entries</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{num_visual}</div>
            <div class="stat-label">Visual Extracts</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{num_iterations}</div>
            <div class="stat-label">Critic Loops</div>
        </div>
        """, unsafe_allow_html=True)
    with c5:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{int(elapsed)}s</div>
            <div class="stat-label">Total Time</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ---- Tabs: Report | Thought Trace | Quality Audit | Screenshots | Errors ----
    tab_report, tab_trace, tab_audit, tab_screenshots, tab_errors = st.tabs([
        "📄 Research Report",
        "🧠 Live Thought Trace",
        "🔍 Quality Audit",
        "📸 Screenshots",
        "⚠️ Error Log",
    ])

    # ---- Tab 1: Report ----
    with tab_report:
        report = state.get("final_markdown", "")
        if report:
            st.markdown("""
            <div class="glass-card">
            """, unsafe_allow_html=True)

            st.markdown(report)

            st.markdown("</div>", unsafe_allow_html=True)

            # Download button
            st.download_button(
                label="⬇️ Download Report (.md)",
                data=report,
                file_name=f"research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
            )
        else:
            st.warning("No report was generated.")

    # ---- Tab 2: Thought Trace ----
    with tab_trace:
        trace = state.get("thought_trace", [])
        if trace:
            st.markdown(f"""
            <div style="margin-bottom: 1rem;">
                <span class="phase-badge phase-planner">🗺️ Planner</span>
                <span class="phase-badge phase-researcher">🔬 Researcher</span>
                <span class="phase-badge" style="background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3);">🔍 Critic</span>
                <span class="phase-badge phase-writer">✍️ Synthesizer</span>
                <span class="phase-badge phase-done">⚡ System</span>
            </div>
            """, unsafe_allow_html=True)

            start_ts = trace[0]["timestamp"] if trace else time.time()

            for entry in trace:
                rel_time = entry["timestamp"] - start_ts
                st.markdown(f"""
                <div class="trace-item">
                    <span class="trace-agent">{entry['agent']}</span>
                    <span class="trace-msg">{entry['message']}</span>
                    <span class="trace-time">+{rel_time:.1f}s</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No trace data available.")

    # ---- Tab 3: Screenshots ----
    with tab_screenshots:
        screenshots = state.get("screenshots", [])
        if screenshots:
            cols = st.columns(2)
            for i, ss in enumerate(screenshots):
                with cols[i % 2]:
                    st.markdown(f"""
                    <div class="glass-card" style="padding: 0.8rem;">
                        <p style="font-size: 0.78rem; color: rgba(255,255,255,0.5); margin: 0 0 8px 0; word-break: break-all;">
                            🌐 {ss.get('url', 'Unknown')}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    try:
                        img_bytes = base64.b64decode(ss["b64"])
                        st.image(img_bytes, use_container_width=True)
                    except Exception:
                        st.caption("Could not decode screenshot.")
        else:
            st.info("No screenshots were captured during this research session.")

    # ---- Tab: Quality Audit ----
    with tab_audit:
        critique_log = state.get("critique_log", [])
        if critique_log:
            for c in critique_log:
                iteration = c.get("iteration", "?")
                overall = c.get("overall_score", 0)
                verdict = c.get("verdict", "?")
                v_emoji = "✅" if verdict == "pass" else "❌"
                v_color = "#34d399" if verdict == "pass" else "#f87171"

                st.markdown(f"""
                <div class="glass-card">
                    <h4 style="margin:0 0 0.5rem 0;">Iteration {iteration} — <span style="color:{v_color}">{overall}/100 {v_emoji}</span></h4>
                    <div style="display:flex; gap:2rem; margin-bottom:0.8rem;">
                        <div><strong>Recency:</strong> {c.get('recency_score', 0)}/100</div>
                        <div><strong>Diversity:</strong> {c.get('diversity_score', 0)}/100</div>
                        <div><strong>Completeness:</strong> {c.get('completeness_score', 0)}/100</div>
                    </div>
                """, unsafe_allow_html=True)

                issues = c.get("issues", [])
                if issues:
                    st.markdown("**Issues:**")
                    for issue in issues[:5]:
                        st.markdown(f"- ⚡ {issue}")

                gaps = c.get("gaps", [])
                if gaps:
                    st.markdown("**Knowledge Gaps:**")
                    for gap in gaps[:5]:
                        st.markdown(f"- 📌 {gap}")

                st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("No quality audit data available.")

    # ---- Tab: Error Log ----
    with tab_errors:
        error_log = state.get("error_log", [])
        if error_log:
            for e in error_log:
                etype = e.get("error_type", "UNKNOWN")
                color_map = {
                    "CAPTCHA": "#fbbf24",
                    "HTTP_ERROR": "#f87171",
                    "TIMEOUT": "#fbbf24",
                    "SEARCH_ERROR": "#f87171",
                    "EXCEPTION": "#f87171",
                }
                color = color_map.get(etype, "#94a3b8")
                st.markdown(f"""
                <div class="trace-item" style="border-left-color: {color};">
                    <span class="trace-agent" style="color: {color};">[{etype}]</span>
                    <span class="trace-msg">{e.get('url', 'N/A')[:60]} — {e.get('message', '')[:100]}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align:center; padding:2rem;">
                <div style="font-size:2rem;">✅</div>
                <p style="color:rgba(255,255,255,0.5);">No errors encountered during research.</p>
            </div>
            """, unsafe_allow_html=True)

elif not st.session_state.research_running and not st.session_state.research_complete:
    # ---- Empty State ----
    st.markdown("")
    st.markdown("""
    <div style="text-align: center; padding: 4rem 2rem;">
        <div style="font-size: 4rem; margin-bottom: 1rem;">🧪</div>
        <h3 style="color: rgba(255,255,255,0.6); font-weight: 500;">Enter a research topic above to get started</h3>
        <p style="color: rgba(255,255,255,0.3); max-width: 500px; margin: 0.5rem auto;">
            The AI agents will search the web, browse relevant pages,
            capture screenshots, and write a comprehensive research report — all automatically.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Example queries
    st.markdown("")
    st.markdown("##### 💡 Try these examples:")
    example_cols = st.columns(3)
    examples = [
        "Latest breakthroughs in quantum computing 2025",
        "Comparison of Rust vs Go for backend development",
        "State of AI regulation in the European Union",
    ]
    for col, example in zip(example_cols, examples):
        with col:
            st.markdown(f"""
            <div class="glass-card" style="cursor: pointer; text-align: center; padding: 1rem;">
                <p style="color: rgba(255,255,255,0.7); font-size: 0.85rem; margin: 0;">
                    {example}
                </p>
            </div>
            """, unsafe_allow_html=True)
