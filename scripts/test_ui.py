"""Drive the Streamlit app headlessly against the live Adzuna and Gemini APIs."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def new_app(review_plan: bool = False) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=300).run()
    assert not app.exception, app.exception
    if review_plan:
        app.checkbox(key="review_plan").check().run()
    return app


def click(app: AppTest, label: str) -> AppTest:
    return next(button for button in app.button if button.label == label).click().run()


def start(app: AppTest, request: str) -> AppTest:
    app.text_input(key="request_text").set_value(request).run()
    app = click(app, "Run")
    assert not app.exception, app.exception
    return app


def has_brief(app: AppTest) -> bool:
    text = " ".join(markdown.value for markdown in app.markdown)
    return app.session_state["phase"] == "done" and "Hiring outlook" in text


def clear_run() -> None:
    app = start(new_app(), "Data Analyst, Bangalore")
    assert app.session_state["phase"] == "done", app.session_state["phase"]
    assert has_brief(app)


def clarify_run() -> None:
    app = start(new_app(), "Engineer, Texas")
    assert app.session_state["phase"] == "awaiting_clarify", app.session_state["phase"]
    questions = app.session_state["pause"]["questions"]
    assert 1 <= len(questions) <= 3, questions
    number = app.session_state["pause_no"]
    for index, answer in enumerate(["Software Engineering", "Austin"][: len(questions)]):
        app.text_input(key=f"answer_{number}_{index}").set_value(answer)
    app = click(app, "Submit")
    assert not app.exception, app.exception
    assert has_brief(app)


def plan_run() -> None:
    app = start(new_app(review_plan=True), "Data Analyst, Bangalore")
    assert app.session_state["phase"] == "awaiting_plan", app.session_state["phase"]
    app = click(app, "Approve plan")
    assert not app.exception, app.exception
    assert has_brief(app)


if __name__ == "__main__":
    scenarios = [
        ("clear request goes straight to a brief", clear_run),
        ("ambiguous request pauses for clarification", clarify_run),
        ("plan review pauses and approval completes", plan_run),
    ]
    failed = 0
    for name, scenario in scenarios:
        try:
            scenario()
            print(f"PASS {name}")
        except Exception as error:
            failed += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}")
    sys.exit(1 if failed else 0)
