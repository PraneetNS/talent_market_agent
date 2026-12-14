"""Custom-styled Streamlit frontend for the Talent Market Scout graph."""

import html
import hmac
import os
import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from langgraph.types import Command  # noqa: E402

from scout.config import missing_settings  # noqa: E402
from scout.graph import build_graph  # noqa: E402
from scout.memory import clear_preferences, get_store, load_location  # noqa: E402
from scout.render import brief_to_markdown  # noqa: E402

try:
    MAX_RUNS_PER_SESSION = int(os.getenv("MAX_RUNS_PER_SESSION", "8"))
except ValueError:
    MAX_RUNS_PER_SESSION = 8

THEMES = {
    "Dark": {
        "bg": "#0B1120",
        "surface": "#111827",
        "surface_alt": "#1E293B",
        "sidebar": "#0F172A",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "border": "#1F2937",
        "accent": "#6366F1",
        "accent_soft": "rgba(99, 102, 241, 0.16)",
        "accent_2": "#38BDF8",
        "good": "#10B981",
        "good_soft": "rgba(16, 185, 129, 0.16)",
        "warn": "#F59E0B",
        "warn_soft": "rgba(245, 158, 11, 0.16)",
        "bad": "#EF4444",
        "bad_soft": "rgba(239, 68, 68, 0.16)",
    },
    "Light": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "sidebar": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "#E2E8F0",
        "accent": "#4F46E5",
        "accent_soft": "rgba(79, 70, 229, 0.10)",
        "accent_2": "#0284C7",
        "good": "#059669",
        "good_soft": "rgba(5, 150, 105, 0.12)",
        "warn": "#D97706",
        "warn_soft": "rgba(217, 119, 6, 0.12)",
        "bad": "#DC2626",
        "bad_soft": "rgba(220, 38, 38, 0.12)",
    },
}

st.set_page_config(
    page_title="Talent Market Scout",
    page_icon=":mag:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_graph():
    """Share one compiled graph, checkpointer, and store across browser sessions."""
    return build_graph(store=get_store())


def init_session() -> None:
    """Give each browser session its own thread, theme, and run counter."""
    defaults = {
        "phase": "idle",
        "thread_id": str(uuid4()),
        "runs": 0,
        "trace": [],
        "pause": None,
        "pause_no": 0,
        "pending": None,
        "authed": False,
        "notice": "",
        "theme": "Dark",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def inject_theme(theme_name: str) -> None:
    """Apply a cohesive Light or Dark design system over Streamlit's base widgets."""
    t = THEMES.get(theme_name, THEMES["Dark"])
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .stApp {{
            background-color: {t["bg"]};
            color: {t["text"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {t["sidebar"]};
            border-right: 1px solid {t["border"]};
        }}
        section[data-testid="stSidebar"] * {{
            color: {t["text"]};
        }}
        header[data-testid="stHeader"] {{
            background-color: transparent;
        }}
        #MainMenu, footer, [data-testid="stDecoration"] {{
            visibility: hidden;
            height: 0;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }}
        .stTextInput input, .stTextArea textarea, .stNumberInput input {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 10px !important;
        }}
        .stTextInput input:focus, .stTextArea textarea:focus, .stNumberInput input:focus {{
            border-color: {t["accent"]} !important;
            box-shadow: 0 0 0 2px {t["accent_soft"]} !important;
        }}
        .stTextInput label, .stTextArea label, .stNumberInput label,
        .stCheckbox label, .stRadio label {{
            color: {t["text"]} !important;
            font-weight: 500;
        }}
        div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {{
            border-radius: 10px !important;
            font-weight: 600 !important;
            border: 1px solid {t["border"]} !important;
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
            padding: 0.5rem 1.1rem !important;
            transition: all 0.15s ease;
        }}
        div.stButton > button:hover, div.stFormSubmitButton > button:hover, div.stDownloadButton > button:hover {{
            border-color: {t["accent"]} !important;
            color: {t["accent"]} !important;
        }}
        div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {{
            background: linear-gradient(135deg, {t["accent"]}, {t["accent_2"]}) !important;
            color: #FFFFFF !important;
            border: none !important;
        }}
        div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover {{
            opacity: 0.92;
            color: #FFFFFF !important;
        }}
        .tms-hero {{
            background: linear-gradient(135deg, {t["surface"]} 0%, {t["surface_alt"]} 100%);
            border: 1px solid {t["border"]};
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
        }}
        .tms-hero h1 {{
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {t["text"]};
        }}
        .tms-hero p {{
            margin: 0.45rem 0 0.9rem 0;
            color: {t["muted"]};
            font-size: 0.96rem;
        }}
        .tms-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }}
        .tms-badge {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: {t["accent_soft"]};
            color: {t["accent"]};
            border: 1px solid {t["border"]};
        }}
        .tms-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }}
        .tms-card-title {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t["muted"]};
            font-weight: 600;
            margin-bottom: 0.4rem;
        }}
        .tms-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.9rem;
            margin-bottom: 1rem;
        }}
        .tms-kpi {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 14px;
            padding: 1rem 1.15rem;
        }}
        .tms-kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t["muted"]};
            font-weight: 600;
        }}
        .tms-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {t["text"]};
            margin: 0.25rem 0 0.15rem 0;
        }}
        .tms-kpi-sub {{
            font-size: 0.82rem;
            color: {t["muted"]};
        }}
        .tms-pill {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin: 0.18rem 0.25rem 0.18rem 0;
            background: {t["surface_alt"]};
            color: {t["text"]};
            border: 1px solid {t["border"]};
        }}
        .tms-pill-high {{ background: {t["good_soft"]}; color: {t["good"]}; border-color: transparent; }}
        .tms-pill-medium {{ background: {t["warn_soft"]}; color: {t["warn"]}; border-color: transparent; }}
        .tms-pill-low {{ background: {t["bad_soft"]}; color: {t["bad"]}; border-color: transparent; }}
        .tms-insight {{
            display: flex;
            align-items: flex-start;
            gap: 0.75rem;
            padding: 0.65rem 0;
            border-bottom: 1px solid {t["border"]};
        }}
        .tms-insight:last-child {{ border-bottom: none; }}
        .tms-bar-row {{
            margin-bottom: 0.6rem;
        }}
        .tms-bar-head {{
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            margin-bottom: 0.2rem;
            color: {t["text"]};
        }}
        .tms-bar-track {{
            width: 100%;
            height: 8px;
            background: {t["surface_alt"]};
            border-radius: 999px;
            overflow: hidden;
        }}
        .tms-bar-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, {t["accent"]}, {t["accent_2"]});
        }}
        .tms-memory-box {{
            background: {t["surface_alt"]};
            border: 1px solid {t["border"]};
            border-radius: 10px;
            padding: 0.65rem 0.8rem;
            margin: 0.4rem 0 0.8rem 0;
            font-size: 0.85rem;
        }}
        .tms-pause-banner {{
            background: {t["accent_soft"]};
            border: 1px solid {t["accent"]};
            border-radius: 14px;
            padding: 1rem 1.25rem;
            margin: 0.75rem 0 1rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def current_user_id() -> str:
    return st.session_state.get("user_id", "demo").strip() or "demo"


def run_config() -> dict:
    return {
        "configurable": {
            "thread_id": st.session_state.thread_id,
            "user_id": current_user_id(),
            "review_plan": bool(st.session_state.get("review_plan", False)),
        },
        "max_concurrency": 3,
    }


# Callbacks only queue work, so a Streamlit rerun can never invoke the graph twice.
def start_run() -> None:
    text = st.session_state.request_text.strip()
    if not text or st.session_state.runs >= MAX_RUNS_PER_SESSION:
        return
    st.session_state.runs += 1
    st.session_state.thread_id = str(uuid4())
    st.session_state.trace = []
    st.session_state.pause = None
    st.session_state.pending = {
        "request": None,
        "raw_input": text,
        "needs_clarification": False,
        "clarifying_questions": [],
        "clarifying_answers": [],
        "search_plan": None,
        "postings": [],
        "retry_count": 0,
        "enough_postings": False,
        "batch_results": [],
        "merged_analysis": None,
        "brief": None,
        "assumptions": [],
        "errors": [],
    }


def submit_answers() -> None:
    questions = st.session_state.pause["questions"]
    answers = [
        st.session_state.get(f"answer_{st.session_state.pause_no}_{i}", "")
        for i in range(len(questions))
    ]
    st.session_state.pending = Command(resume=answers)


def approve_plan() -> None:
    st.session_state.pending = Command(resume={"action": "approve"})


def apply_edits() -> None:
    plan = st.session_state.pause["plan"]
    n = st.session_state.pause_no
    titles = [
        line.strip()
        for line in st.session_state[f"plan_titles_{n}"].splitlines()
        if line.strip()
    ]
    decision = {
        "action": "edit",
        "title_variants": None,
        "location": None,
        "max_days_old": None,
        "target_postings": None,
    }
    if titles != plan["title_variants"]:
        decision["title_variants"] = titles
    location = st.session_state[f"plan_location_{n}"].strip()
    if location and location != plan["location"]:
        decision["location"] = location
    for field, key in (("max_days_old", "plan_days"), ("target_postings", "plan_target")):
        value = int(st.session_state[f"{key}_{n}"])
        if value != plan[field]:
            decision[field] = value
    st.session_state.pending = Command(resume=decision)


def new_run() -> None:
    st.session_state.update(
        phase="idle", thread_id=str(uuid4()), trace=[], pause=None, pending=None
    )


def clear_saved() -> None:
    clear_preferences(get_store(), current_user_id())
    st.session_state.notice = "Saved preferences cleared."


def stream_graph(payload) -> None:
    """Run until the graph finishes or pauses, showing each completed node."""
    graph = get_graph()
    st.session_state.phase = "running"
    with st.status("Run trace", expanded=True) as status:
        for node in st.session_state.trace:
            st.write(f"✓ {node}")
        try:
            for chunk in graph.stream(payload, run_config(), stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        st.session_state.pause = update[0].value
                        st.session_state.pause_no += 1
                        st.session_state.phase = (
                            "awaiting_plan"
                            if st.session_state.pause["type"] == "plan_approval"
                            else "awaiting_clarify"
                        )
                        continue
                    st.session_state.trace.append(node)
                    st.write(f"✓ {node}")
        except Exception as error:  # Show the type only so no secret can leak into the page.
            st.session_state.phase = "idle"
            status.update(label=f"Run failed ({type(error).__name__})", state="error")
            return
        if st.session_state.phase == "running":
            st.session_state.phase = "done"
        paused = st.session_state.phase != "done"
        status.update(
            label="Run trace (waiting for you)" if paused else "Run trace",
            state="running" if paused else "complete",
            expanded=paused,
        )


def render_pause() -> None:
    pause, n = st.session_state.pause, st.session_state.pause_no
    if st.session_state.phase == "awaiting_clarify":
        st.markdown(
            '<div class="tms-pause-banner">'
            "<strong>Human-in-the-loop pause · Clarification needed</strong><br>"
            "Answer the questions below so the scout searches the right role and market. "
            "Blank answers are allowed and recorded as assumptions."
            "</div>",
            unsafe_allow_html=True,
        )
        with st.form(f"clarify_{n}"):
            for i, question in enumerate(pause["questions"]):
                st.text_input(question, key=f"answer_{n}_{i}")
            st.form_submit_button("Submit", type="primary", on_click=submit_answers)
    elif st.session_state.phase == "awaiting_plan":
        plan = pause["plan"]
        role = html.escape(str(pause["role"]))
        st.markdown(
            '<div class="tms-pause-banner">'
            f"<strong>Human-in-the-loop pause · Search plan review for {role}</strong><br>"
            "Approve the proposed search plan or adjust any field before the first Adzuna fetch."
            "</div>",
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns([3, 2])
        with col1:
            st.text_area(
                "Title variants (one per line)",
                "\n".join(plan["title_variants"]),
                key=f"plan_titles_{n}",
                height=120,
            )
        with col2:
            st.text_input("Location", plan["location"], key=f"plan_location_{n}")
            st.number_input("Date window in days", 1, 365, plan["max_days_old"], key=f"plan_days_{n}")
            st.number_input("Target postings", 10, 500, plan["target_postings"], key=f"plan_target_{n}")
        left, right = st.columns(2)
        left.button("Approve plan", type="primary", on_click=approve_plan, use_container_width=True)
        right.button("Apply edits and continue", on_click=apply_edits, use_container_width=True)


def _bar_chart_html(title: str, items: dict[str, int], denom: int | None = None) -> str:
    if not items:
        return (
            f'<div class="tms-card"><div class="tms-card-title">{html.escape(title)}</div>'
            '<div style="opacity:0.7;font-size:0.88rem;">No data available for this run.</div></div>'
        )
    top_items = list(items.items())[:8]
    peak = max(count for _, count in top_items) or 1
    rows = []
    for name, count in top_items:
        width = max(4, int((count / peak) * 100))
        suffix = f"{count:,} ({round(100 * count / denom)}%)" if denom else f"{count:,}"
        rows.append(
            '<div class="tms-bar-row">'
            f'<div class="tms-bar-head"><span>{html.escape(name)}</span><span>{suffix}</span></div>'
            f'<div class="tms-bar-track"><div class="tms-bar-fill" style="width:{width}%"></div></div>'
            "</div>"
        )
    return (
        f'<div class="tms-card"><div class="tms-card-title">{html.escape(title)}</div>'
        + "".join(rows)
        + "</div>"
    )


def render_done() -> None:
    values = get_graph().get_state(run_config()).values
    brief = values.get("brief")
    merged = values.get("merged_analysis") or {}
    plan = values.get("search_plan")
    request = values.get("request")

    if brief is None:
        st.warning("The run finished without a brief.")
        st.button("New run", on_click=new_run)
        return

    markdown = brief_to_markdown(brief)
    outlook = brief.hiring_outlook
    outlook_cls = {
        "Favourable": "tms-pill-high",
        "Competitive": "tms-pill-medium",
        "Hard to fill": "tms-pill-low",
    }.get(outlook.label, "tms-pill-medium")

    # Executive Summary + Hiring Outlook card
    st.markdown(
        f"""
        <div class="tms-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.65rem;">
                <div class="tms-card-title" style="margin:0;">Executive Summary &amp; Hiring Outlook</div>
                <span class="tms-pill {outlook_cls}">Outlook: {html.escape(outlook.label)}</span>
            </div>
            <p style="font-size:1.02rem;line-height:1.6;margin:0 0 0.75rem 0;">{html.escape(brief.summary)}</p>
            <div style="font-size:0.88rem;opacity:0.88;"><strong>Hiring outlook:</strong> {html.escape(outlook.reason)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI Strip
    relevant_count = merged.get("relevant_count", brief.run_notes.postings_analysed)
    total_fetched = merged.get("total_fetched", relevant_count)
    employers = merged.get("distinct_employers", 0)
    top5_share = round(100 * merged.get("top_five_employer_share", 0.0))
    recency = merged.get("recency_stats") or {}
    fresh_14d = f"{round(100 * recency['share_14d'])}%" if recency.get("share_14d") is not None else "—"
    med_age = f"Median age {recency['median_age_days']:.1f}d" if recency.get("median_age_days") is not None else "No dates"
    salary = merged.get("salary_stats") or {}
    currency = merged.get("salary_currency") or ""
    pay_val = f"{currency} {salary['median']:,.0f}".strip() if salary.get("median") is not None else "Withheld"
    pay_sub = f"{round(100 * merged.get('pay_disclosure_share', 0.0))}% disclosed ({merged.get('postings_with_salary', 0)} ads)"

    st.markdown(
        f"""
        <div class="tms-kpi-grid">
            <div class="tms-kpi">
                <div class="tms-kpi-label">Relevant Postings</div>
                <div class="tms-kpi-value">{relevant_count:,}</div>
                <div class="tms-kpi-sub">Confirmed of {total_fetched:,} fetched · {merged.get("batches", 0)} batch(es)</div>
            </div>
            <div class="tms-kpi">
                <div class="tms-kpi-label">Distinct Employers</div>
                <div class="tms-kpi-value">{employers:,}</div>
                <div class="tms-kpi-sub">Top 5 share: {top5_share}%</div>
            </div>
            <div class="tms-kpi">
                <div class="tms-kpi-label">Fresh (≤ 14 Days)</div>
                <div class="tms-kpi-value">{fresh_14d}</div>
                <div class="tms-kpi-sub">{html.escape(med_age)}</div>
            </div>
            <div class="tms-kpi">
                <div class="tms-kpi-label">Median Disclosed Pay</div>
                <div class="tms-kpi-value">{html.escape(pay_val)}</div>
                <div class="tms-kpi-sub">{html.escape(pay_sub)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Recommendations card
    skills_html = "".join(
        f'<span class="tms-pill">{html.escape(skill)}</span>'
        for skill in brief.recommendations.top_skills
    ) or '<span style="opacity:0.7;">None extracted</span>'
    st.markdown(
        f"""
        <div class="tms-card">
            <div class="tms-card-title">Recommendations</div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem;">
                <div>
                    <div style="font-size:0.8rem;opacity:0.7;">Suggested title</div>
                    <div style="font-size:1.05rem;font-weight:600;margin-top:0.15rem;">{html.escape(brief.recommendations.suggested_title or "—")}</div>
                </div>
                <div>
                    <div style="font-size:0.8rem;opacity:0.7;">Salary band</div>
                    <div style="font-size:0.95rem;font-weight:600;margin-top:0.15rem;">{html.escape(brief.recommendations.salary_band)}</div>
                </div>
                <div>
                    <div style="font-size:0.8rem;opacity:0.7;">Leading skills</div>
                    <div style="margin-top:0.15rem;">{skills_html}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Visual charts for skills & employers
    if merged:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                _bar_chart_html(
                    "Top Skills Mentioned in Postings",
                    merged.get("top_skills", {}),
                    denom=relevant_count or None,
                ),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                _bar_chart_html("Top Employers Hiring", merged.get("top_employers", {})),
                unsafe_allow_html=True,
            )

    # Evidence-backed Insights
    insight_rows = []
    for item in brief.insights:
        conf_cls = {
            "High": "tms-pill-high",
            "Medium": "tms-pill-medium",
            "Low": "tms-pill-low",
        }.get(item.confidence, "tms-pill-low")
        insight_rows.append(
            '<div class="tms-insight">'
            f'<span class="tms-pill {conf_cls}" style="white-space:nowrap;">{html.escape(item.confidence)} · {item.postings_behind}</span>'
            f'<div style="font-size:0.93rem;line-height:1.5;">{html.escape(item.statement)}</div>'
            "</div>"
        )
    st.markdown(
        '<div class="tms-card"><div class="tms-card-title">Evidence-Backed Insights</div>'
        + "".join(insight_rows)
        + "</div>",
        unsafe_allow_html=True,
    )

    # Tabs for Search Scope, Assumptions/Q&A, Full Markdown Brief, and Raw JSON
    tab_scope, tab_md, tab_json = st.tabs(
        ["Search Plan, Q&A & Assumptions", "Full Markdown Brief", "JSON Export"]
    )
    with tab_scope:
        if plan is not None:
            variants = ", ".join(plan.title_variants)
            scope_note = "Widened to broader region" if plan.location_widened else "Requested scope"
            st.markdown(
                f"**Role:** {request.role if request else '—'} &nbsp;·&nbsp; "
                f"**Location:** {plan.location or 'Nationwide'} ({plan.country_code.upper()}) &nbsp;·&nbsp; "
                f"**Window:** {plan.max_days_old} days &nbsp;·&nbsp; "
                f"**Retries:** {values.get('retry_count', 0)} &nbsp;·&nbsp; "
                f"**Scope:** {scope_note}  \n"
                f"**Title variants:** {variants}"
            )
        if brief.run_notes.questions_asked:
            st.markdown("**Clarifying questions & answers**")
            for q, a in zip(brief.run_notes.questions_asked, brief.run_notes.answers_given):
                st.markdown(f"- *{q}* — **{a or '(blank)'}**")
        if brief.run_notes.assumptions:
            st.markdown("**Assumptions & methodology notes**")
            for assumption in brief.run_notes.assumptions:
                st.markdown(f"- {assumption}")
    with tab_md:
        st.markdown(markdown)
    with tab_json:
        st.code(brief.model_dump_json(indent=2), language="json")

    if values.get("errors"):
        with st.expander("Data issues"):
            for error in dict.fromkeys(values["errors"]):
                st.write(f"- {error}")

    dl1, dl2, dl3 = st.columns([1, 1, 1])
    dl1.download_button(
        "Download brief.json",
        brief.model_dump_json(indent=2),
        "brief.json",
        "application/json",
        use_container_width=True,
    )
    dl2.download_button(
        "Download brief.md",
        markdown,
        "brief.md",
        "text/markdown",
        use_container_width=True,
    )
    dl3.button("New run", on_click=new_run, use_container_width=True)


def main() -> None:
    init_session()
    inject_theme(st.session_state.theme)

    access_code = os.getenv("APP_ACCESS_CODE", "")
    if access_code and not st.session_state.authed:
        st.markdown(
            '<div class="tms-hero"><h1>Talent Market Scout</h1>'
            "<p>Enter the access code to launch live talent market intelligence runs.</p></div>",
            unsafe_allow_html=True,
        )
        entered = st.text_input("Access code", type="password")
        if entered and hmac.compare_digest(entered.encode(), access_code.encode()):
            st.session_state.authed = True
            st.rerun()
        if entered:
            st.error("That access code is not correct.")
        st.stop()

    if missing := missing_settings():
        st.error("Missing required settings: " + ", ".join(missing))
        st.stop()

    with st.sidebar:
        st.markdown("### Controls")
        st.radio("Appearance", ["Dark", "Light"], horizontal=True, key="theme")
        st.divider()
        st.text_input("User ID for saved preferences", "demo", key="user_id")
        saved_loc = load_location(get_store(), current_user_id())
        saved_display = html.escape(saved_loc) if saved_loc else "None saved yet"
        st.markdown(
            f'<div class="tms-memory-box"><strong>Saved location:</strong> {saved_display}</div>',
            unsafe_allow_html=True,
        )
        st.checkbox("Review the search plan before fetching", key="review_plan")
        st.button("Clear my saved preferences", on_click=clear_saved, use_container_width=True)
        if st.session_state.notice:
            st.success(st.session_state.notice)
            st.session_state.notice = ""
        st.divider()
        st.caption(f"Session runs: {st.session_state.runs} / {MAX_RUNS_PER_SESSION}")
        st.caption("Runs call live job and LLM APIs.")

    st.markdown(
        """
        <div class="tms-hero">
            <h1>Talent Market Scout</h1>
            <p>Live Adzuna job-market intelligence powered by LangGraph and Google Gemini — with human-in-the-loop pauses, parallel batch analysis, and deterministic salary &amp; confidence math.</p>
            <div class="tms-badges">
                <span class="tms-badge">Clarification Pause</span>
                <span class="tms-badge">Opt-in Plan Approval</span>
                <span class="tms-badge">Parallel Send Batches</span>
                <span class="tms-badge">Retry &amp; Fallback Model</span>
                <span class="tms-badge">LangGraph Memory Store</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    at_cap = st.session_state.runs >= MAX_RUNS_PER_SESSION
    busy = st.session_state.phase in ("awaiting_clarify", "awaiting_plan")
    req_col, btn_col = st.columns([5, 1], vertical_alignment="bottom")
    with req_col:
        st.text_input("Hiring request", placeholder="Engineer, Texas", key="request_text")
    with btn_col:
        st.button("Run", type="primary", on_click=start_run, disabled=at_cap or busy, use_container_width=True)
    if at_cap:
        st.info(
            f"You have used all {MAX_RUNS_PER_SESSION} runs for this session. Reload the page to start over."
        )

    pending = st.session_state.pending
    if pending is not None:
        st.session_state.pending = None
        stream_graph(pending)
    elif st.session_state.trace:
        with st.status("Run trace", expanded=False, state="complete"):
            for node in st.session_state.trace:
                st.write(f"✓ {node}")

    if st.session_state.phase in ("awaiting_clarify", "awaiting_plan"):
        render_pause()
    elif st.session_state.phase == "done":
        render_done()


main()
