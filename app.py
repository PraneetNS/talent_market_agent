"""Streamlit front end for the Talent Market Scout graph, covering both pauses."""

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
from scout.memory import clear_preferences, get_store  # noqa: E402
from scout.render import brief_to_markdown  # noqa: E402

try:
    MAX_RUNS_PER_SESSION = int(os.getenv("MAX_RUNS_PER_SESSION", "8"))
except ValueError:
    MAX_RUNS_PER_SESSION = 8

st.set_page_config(page_title="Talent Market Scout", page_icon=":mag:")


@st.cache_resource
def get_graph():
    """Share one compiled graph, checkpointer, and store across browser sessions."""
    return build_graph(store=get_store())


def init_session() -> None:
    """Give each browser session its own thread and run counter."""
    defaults = {"phase": "idle", "thread_id": str(uuid4()), "runs": 0, "trace": [],
                "pause": None, "pause_no": 0, "pending": None, "authed": False, "notice": ""}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def run_config() -> dict:
    return {
        "configurable": {
            "thread_id": st.session_state.thread_id,
            "user_id": st.session_state.get("user_id", "demo").strip() or "demo",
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
        "request": None, "raw_input": text, "needs_clarification": False,
        "clarifying_questions": [], "clarifying_answers": [], "search_plan": None,
        "postings": [], "retry_count": 0, "enough_postings": False, "batch_results": [],
        "merged_analysis": None, "brief": None, "assumptions": [], "errors": [],
    }


def submit_answers() -> None:
    questions = st.session_state.pause["questions"]
    answers = [st.session_state.get(f"answer_{st.session_state.pause_no}_{i}", "") for i in range(len(questions))]
    st.session_state.pending = Command(resume=answers)


def approve_plan() -> None:
    st.session_state.pending = Command(resume={"action": "approve"})


def apply_edits() -> None:
    plan = st.session_state.pause["plan"]
    n = st.session_state.pause_no
    titles = [line.strip() for line in st.session_state[f"plan_titles_{n}"].splitlines() if line.strip()]
    decision = {"action": "edit", "title_variants": None, "location": None,
                "max_days_old": None, "target_postings": None}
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
    st.session_state.update(phase="idle", thread_id=str(uuid4()), trace=[], pause=None, pending=None)


def clear_saved() -> None:
    clear_preferences(get_store(), st.session_state.get("user_id", "demo").strip() or "demo")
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
                            "awaiting_plan" if st.session_state.pause["type"] == "plan_approval"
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
        status.update(label="Run trace (waiting for you)" if paused else "Run trace",
                      state="running" if paused else "complete", expanded=paused)


def render_pause() -> None:
    pause, n = st.session_state.pause, st.session_state.pause_no
    if st.session_state.phase == "awaiting_clarify":
        st.subheader("A few questions first")
        with st.form(f"clarify_{n}"):
            for i, question in enumerate(pause["questions"]):
                st.text_input(question, key=f"answer_{n}_{i}")
            st.form_submit_button("Submit", on_click=submit_answers)
    elif st.session_state.phase == "awaiting_plan":
        plan = pause["plan"]
        st.subheader(f"Review the search plan for {pause['role']}")
        st.text_area("Title variants (one per line)", "\n".join(plan["title_variants"]), key=f"plan_titles_{n}")
        st.text_input("Location", plan["location"], key=f"plan_location_{n}")
        st.number_input("Date window in days", 1, 365, plan["max_days_old"], key=f"plan_days_{n}")
        st.number_input("Target postings", 10, 500, plan["target_postings"], key=f"plan_target_{n}")
        left, right = st.columns(2)
        left.button("Approve plan", on_click=approve_plan)
        right.button("Apply edits and continue", on_click=apply_edits)


def render_done() -> None:
    values = get_graph().get_state(run_config()).values
    brief = values.get("brief")
    if brief is None:
        st.warning("The run finished without a brief.")
    else:
        markdown = brief_to_markdown(brief)
        st.markdown(markdown)
        left, right = st.columns(2)
        left.download_button("Download brief.json", brief.model_dump_json(indent=2), "brief.json", "application/json")
        right.download_button("Download brief.md", markdown, "brief.md", "text/markdown")
    if values.get("errors"):
        with st.expander("Data issues"):
            for error in dict.fromkeys(values["errors"]):
                st.write(f"- {error}")
    st.button("New run", on_click=new_run)


def main() -> None:
    init_session()
    st.title("Talent Market Scout")

    access_code = os.getenv("APP_ACCESS_CODE", "")
    if access_code and not st.session_state.authed:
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
        st.text_input("User ID for saved preferences", "demo", key="user_id")
        st.checkbox("Review the search plan before fetching", key="review_plan")
        st.button("Clear my saved preferences", on_click=clear_saved)
        if st.session_state.notice:
            st.success(st.session_state.notice)
            st.session_state.notice = ""
        st.caption("Runs call live job and LLM APIs.")

    at_cap = st.session_state.runs >= MAX_RUNS_PER_SESSION
    st.text_input("Hiring request", placeholder="Engineer, Texas", key="request_text")
    busy = st.session_state.phase in ("awaiting_clarify", "awaiting_plan")
    st.button("Run", on_click=start_run, disabled=at_cap or busy)
    if at_cap:
        st.info(f"You have used all {MAX_RUNS_PER_SESSION} runs for this session. Reload the page to start over.")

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
