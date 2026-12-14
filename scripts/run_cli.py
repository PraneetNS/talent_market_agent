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
from scout.nodes import count_relevant_postings
from scout.render import brief_to_markdown
from scout.state import ScoutState


def main() -> None:
    """Run one hiring request and report the evidence gathered before analysis."""
    parser = argparse.ArgumentParser(description="Collect talent market postings.")
    parser.add_argument("hiring_request", help="Role and location to search for.")
    parser.add_argument("--thread-id", default=str(uuid4()))
    parser.add_argument("--save-dir", type=Path, help="Save the brief and clarification answers here.")
    args = parser.parse_args()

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
    graph = build_graph()
    config = {"configurable": {"thread_id": args.thread_id}, "max_concurrency": 3}
    result = graph.invoke(initial_state, config=config)
    while result.get("__interrupt__"):
        questions = result["__interrupt__"][0].value["questions"]
        print("Clarifying questions")
        answers = [input(f"{question}\n> ") for question in questions]
        result = graph.invoke(Command(resume=answers), config=config)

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
