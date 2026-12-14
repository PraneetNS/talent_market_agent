"""Let the hiring manager answer graph questions in the same terminal session."""

import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

from langgraph.types import Command

# Make the source package available when running the script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scout.graph import build_graph
from scout.memory import clear_preferences, get_store
from scout.nodes import count_relevant_postings
from scout.render import brief_to_markdown
from scout.state import ScoutState


def _plan_decision(plan: dict) -> dict:
    """Let the reviewer keep proposed values by leaving the edit prompts blank."""
    titles = ", ".join(plan["title_variants"])
    print("Search plan approval")
    print(f"Title variants: {titles}")
    print(f"Location: {plan['location']}")
    print(f"Date window: {plan['max_days_old']} days")
    print(f"Target postings: {plan['target_postings']}")
    if input("Press Enter to approve, or type e to edit\n> ").strip().lower() != "e":
        return {"action": "approve"}

    entered_titles = input(f"Title variants, comma-separated [{titles}]\n> ").strip()
    location = input(f"Location [{plan['location']}]\n> ").strip()
    decision = {
        "action": "edit",
        "title_variants": [title.strip() for title in entered_titles.split(",") if title.strip()]
        if entered_titles else None,
        "location": location or None,
    }
    for field, label in (("max_days_old", "Date window in days"), ("target_postings", "Target postings")):
        value = input(f"{label} [{plan[field]}]\n> ").strip()
        try:
            decision[field] = int(value) if value else None
        except ValueError:
            decision[field] = value
    return decision


def main() -> None:
    """Run one hiring request and report the evidence gathered before analysis."""
    parser = argparse.ArgumentParser(description="Collect talent market postings.")
    parser.add_argument("hiring_request", help="Role and location to search for.")
    parser.add_argument("--thread-id", default=str(uuid4()))
    parser.add_argument("--user-id", default="default", help="User key for saved preferences.")
    parser.add_argument("--forget-preferences", action="store_true", help="Clear this user's preferences and exit.")
    parser.add_argument("--review-plan", action="store_true", help="Pause to review the search plan.")
    parser.add_argument("--save-dir", type=Path, help="Save the brief and clarification answers here.")
    args = parser.parse_args()
    user_id = args.user_id.strip() or "default"
    store = get_store()
    if args.forget_preferences:
        clear_preferences(store, user_id)
        print(f"Cleared saved preferences for {user_id}.")
        return

    initial_state: ScoutState = {
        "request": None,
        "raw_input": args.hiring_request,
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
    graph = build_graph(store=store)
    config = {
        "configurable": {"thread_id": args.thread_id, "review_plan": args.review_plan, "user_id": user_id},
        "max_concurrency": 3,
    }
    result = graph.invoke(initial_state, config=config)
    while result.get("__interrupt__"):
        pause = result["__interrupt__"][0].value
        if pause["type"] == "plan_approval":
            response = _plan_decision(pause["plan"])
        else:
            print("Clarifying questions")
            response = [input(f"{question}\n> ") for question in pause["questions"]]
        result = graph.invoke(Command(resume=response), config=config)

    request = result["request"]
    plan = result["search_plan"]
    postings = result["postings"]
    brief = result["brief"]
    print(f"Final request: {request.model_dump_json()}")
    print(f"Search plan: {plan.model_dump_json() if plan else 'Not searched'}")
    print(f"Retry count: {result['retry_count']}")
    print(f"Postings: {len(postings)}")
    title_matches = count_relevant_postings(postings, plan.title_variants) if plan else 0
    print(f"Relevant by title filter: {title_matches}")
    print(f"Confirmed relevant after analysis: {brief.run_notes.postings_analysed}")
    print(f"Assumptions: {json.dumps(result['assumptions'], ensure_ascii=False)}")
    print(f"Errors: {json.dumps(result['errors'], ensure_ascii=False)}")

    markdown = brief_to_markdown(brief)
    print()
    print(markdown, end="")
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        (args.save_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (args.save_dir / "brief.md").write_text(markdown, encoding="utf-8")
        qa = {"questions": result["clarifying_questions"], "answers": result["clarifying_answers"]}
        (args.save_dir / "qa.json").write_text(
            json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
