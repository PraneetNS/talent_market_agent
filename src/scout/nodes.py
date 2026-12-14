"""Keep hiring decisions, search, and evidence checks visible as graph steps."""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from .llm import get_llm
from .schemas import ClarityCheck, HiringRequest, Posting, RefinedRequest, SearchPlan
from .state import ScoutState
from .tools import dedupe_postings, search_jobs

# Require a baseline sample of 30 relevant titles before proceeding without broadening.
MIN_RELEVANT_POSTINGS = 30

CURRENCY_BY_COUNTRY = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
}


def intake_node(state: ScoutState) -> dict:
    """Preserve the user's criteria without guessing details during intake."""
    request = get_llm().with_structured_output(HiringRequest).invoke(
        [
            SystemMessage(
                "Extract the role, location, seniority, work mode, and currency from the "
                "hiring request. Use an empty string for any missing role or location. "
                "Never infer seniority, work_mode, or currency. Set each to null unless "
                "the user explicitly states it. Do not invent details."
            ),
            HumanMessage(state["raw_input"]),
        ]
    )
    return {"request": request}


def check_clarity_node(state: ScoutState) -> dict:
    """Ask the hiring manager only about ambiguities that change the search."""
    request = state["request"]
    assert request is not None
    check = get_llm().with_structured_output(ClarityCheck).invoke(
        [
            SystemMessage(
                "Mark the request unclear only if the role or location is missing or "
                "genuinely ambiguous. Engineer could mean software, civil, or mechanical. "
                "Texas could mean a statewide search or a search in a particular city. "
                "Data Analyst in Bangalore is clear. Missing seniority, work mode, or "
                "currency alone never makes a request unclear. For an unclear request, "
                "ask one to three focused questions. For a clear request, return no questions."
            ),
            HumanMessage(request.model_dump_json()),
        ]
    )
    return {
        "needs_clarification": not check.is_clear,
        "clarifying_questions": check.questions[:3],
    }


def clarify_node(state: ScoutState) -> dict:
    """Pause before any side effects because this node restarts on resume."""
    answers = interrupt({"questions": state["clarifying_questions"]})
    return {"clarifying_answers": answers}


def refine_request_node(state: ScoutState) -> dict:
    """Resolve unanswered ambiguities once and record each interpretation."""
    request = state["request"]
    assert request is not None
    refinement = get_llm().with_structured_output(RefinedRequest).invoke(
        [
            SystemMessage(
                "Update the original hiring request using the questions and their answers "
                "in matching order. Preserve details the user has already specified. "
                "When an answer narrows a location, retain its previously stated state "
                "or country. Express the role as a job title rather than a discipline. "
                "If an answer is vague or empty, such as anything, idk, or an empty string, "
                "choose the most common interpretation consistent with the request. "
                "Record each choice as an assumption, for example: User did not specify "
                "engineering discipline; assumed Software Engineer. Use an assumption "
                "only to resolve the role or location. Never infer seniority, work_mode, "
                "or currency. Keep these null unless explicitly stated in the original "
                "request or answers. For Engineer, Texas with answers anything and Austin, "
                "use role Software Engineer, seniority null, and location Austin, Texas. "
                "Do not ask more questions."
            ),
            HumanMessage(
                json.dumps(
                    {
                        "request": request.model_dump(),
                        "questions": state["clarifying_questions"],
                        "answers": state["clarifying_answers"],
                    }
                )
            ),
        ]
    )
    return {"request": refinement.request, "assumptions": refinement.assumptions}


def plan_node(state: ScoutState) -> dict:
    """Set the initial search scope and record defaults that affect the evidence."""
    request = state["request"]
    assert request is not None
    plan = get_llm().with_structured_output(SearchPlan).invoke(
        [
            SystemMessage(
                "Plan an Adzuna job search for the hiring request. Provide two to four "
                "distinct title variants for the same role, accounting for specific "
                "seniority where given. Use the requested location and its two-letter "
                "Adzuna country code, such as in, us, gb, au, ca, de, or fr. Use "
                "max_days_old=30 and target_postings=100."
            ),
            HumanMessage(request.model_dump_json()),
        ]
    )
    if not 2 <= len(plan.title_variants) <= 4:
        raise ValueError("The search plan must contain two to four title variants.")
    country_code = plan.country_code.strip().lower()
    plan = plan.model_copy(
        update={"country_code": country_code, "max_days_old": 30, "target_postings": 100}
    )

    assumptions = []
    if not (request.currency or "").strip():
        currency = CURRENCY_BY_COUNTRY.get(country_code)
        request = request.model_copy(update={"currency": currency})
        if currency:
            assumptions.append(f"Currency assumed to be {currency} based on location")
    if request.work_mode is None:
        assumptions.append("Work mode was not specified and was ignored in the search.")
    if not (request.seniority or "").strip():
        assumptions.append("Seniority was not specified and was ignored in the search.")
    return {"search_plan": plan, "request": request, "assumptions": assumptions}


def fetch_node(state: ScoutState) -> dict:
    """Collect tool results directly so posting evidence survives model turns."""
    plan = state["search_plan"]
    request = state["request"]
    assert plan is not None and request is not None

    model = get_llm().bind_tools([search_jobs])
    messages = [
        SystemMessage(
            "Call search_jobs for each title variant in the provided plan. Use the "
            "planned location, country code, and max_days_old for each call. When a "
            "work mode is specified, use it as a search keyword where appropriate. "
            "Tool replies report how many postings were returned or an error. "
            "Use page numbers as needed to work toward the target posting count. "
            "Avoid repeating identical searches within this turn and stop calling "
            "tools when you have finished. Do not write an analysis."
        ),
        HumanMessage(
            json.dumps({"plan": plan.model_dump(), "work_mode": request.work_mode})
        ),
    ]
    postings = list(state["postings"])
    errors = []

    for _ in range(6):
        response = model.invoke(messages)
        if not response.tool_calls:
            break
        messages.append(response)

        for call in response.tool_calls:
            try:
                if call["name"] != search_jobs.name:
                    result = {"error": f"Unknown search tool: {call['name']}", "results": []}
                else:
                    result = search_jobs.invoke(call["args"])
            except ValidationError:
                result = {"error": "Adzuna search received invalid tool arguments.", "results": []}

            if isinstance(result, dict):
                errors.append(result["error"])
                feedback = result
            else:
                for raw_posting in result:
                    posting = Posting.model_validate(raw_posting)
                    if posting.currency is None:
                        posting = posting.model_copy(update={"currency": request.currency})
                    postings.append(posting)
                # Pagination needs the result count. The posting text stays in graph state.
                feedback = {"results_count": len(result)}

            messages.append(
                ToolMessage(content=json.dumps(feedback), tool_call_id=call["id"])
            )

    unique = dedupe_postings([posting.model_dump() for posting in postings])
    return {"postings": [Posting.model_validate(posting) for posting in unique], "errors": errors}


def broaden_node(state: ScoutState) -> dict:
    """Widen the sample in two predictable steps when coverage is thin."""
    plan = state["search_plan"]
    request = state["request"]
    assert plan is not None and request is not None
    retry_count = state["retry_count"] + 1

    if retry_count == 1:
        updates = {"max_days_old": 60}
        note = "Expanded the posting window from 30 to 60 days."
    else:
        updates = {"max_days_old": 90}
        note = "Expanded the posting window from 60 to 90 days."
        plain_role = re.sub(
            r"^(?:(?:entry[- ]level|mid[- ]level|junior|jr\.?|senior|sr\.?|"
            r"lead|principal|staff|associate)\s+)+",
            "",
            request.role.strip(),
            flags=re.IGNORECASE,
        )
        if plain_role and plain_role.lower() not in {
            title.strip().lower() for title in plan.title_variants
        }:
            updates["title_variants"] = [*plan.title_variants, plain_role]
            note += f" Added {plain_role} as a title variant."

    return {
        "retry_count": retry_count,
        "search_plan": plan.model_copy(update=updates),
        "assumptions": [note],
    }


def count_relevant_postings(postings: list[Posting], title_variants: list[str]) -> int:
    """Share one relevance rule between graph routing and the CLI summary."""
    words = {word for title in title_variants for word in re.findall(r'\w+', title.lower()) if len(word) >= 3}
    return sum(any(word in posting.title.lower() for word in words) for posting in postings)


def check_enough_node(state: ScoutState) -> dict:
    """Base the collection decision on postings related to the hiring role."""
    plan = state["search_plan"]
    assert plan is not None
    relevant_count = count_relevant_postings(state["postings"], plan.title_variants)
    enough = relevant_count >= MIN_RELEVANT_POSTINGS
    if not enough and state["retry_count"] >= 2:
        return {
            "enough_postings": False,
            "assumptions": [
                f"Continued with {relevant_count} postings after 2 broadening retries; "
                "findings may be thin."
            ],
        }
    return {"enough_postings": enough}


def analyse_placeholder_node(state: ScoutState) -> dict:
    """Reserve the handoff to evidence analysis."""
    return {}
