"""Keep batch boundaries, fatal routing, and salary cleanup independently checkable."""

import sys
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scout.analysis import clean_annual_salary, fx_rate, posting_annual_salary
from scout.graph import build_graph, fan_out_batches, route_after_check
from scout.llm import StructuredOutputError, invoke_structured
from scout.nodes import approve_plan_node, broaden_node, check_enough_node, merge_analysis_node
from scout.schemas import BatchAnalysis, HiringRequest, Posting, SearchPlan
from scout.state import ScoutState


if __name__ == "__main__":
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    plan = SearchPlan(
        title_variants=["Data Analyst"],
        location="Bangalore",
        country_code="in",
        max_days_old=30,
        target_postings=100,
        location_aliases=["Bangalore", "Bengaluru"],
    )
    posting = Posting(
        id="0", title="Data Analyst", company="Example", location="Bangalore",
        description="", salary_min=45, currency="USD", salary_period="year",
        location_area=["India", "Karnataka", "Bangalore"],
        salary_is_predicted=False,
    )
    postings = [posting.model_copy(update={"id": str(index)}) for index in range(450)]
    state = {"request": request, "search_plan": plan, "postings": postings}
    sends = fan_out_batches(state)
    assert all(isinstance(send, Send) for send in sends)
    assert [len(send.arg["postings"]) for send in sends] == [100, 100, 100, 100, 50]
    single = fan_out_batches({**state, "postings": postings[:150]})
    assert len(single) == 1 and len(single[0].arg["postings"]) == 150
    assert fan_out_batches({**state, "postings": []}) == "merge_analysis"
    print("Batch fan-out checks passed (450 → 5, 150 → 1, 0 → merge).")

    assert posting_annual_salary(posting.model_copy(update={"salary_is_predicted": True})) is None
    salary = posting_annual_salary(posting)
    assert clean_annual_salary(salary, "USD") == (93_600, "reinterpreted")
    india = posting.model_copy(update={"salary_min": 60_000, "currency": "INR"})
    assert clean_annual_salary(posting_annual_salary(india), india.currency) == (720_000, "reinterpreted")
    assert clean_annual_salary(9_000_000, "USD") == (None, "excluded")
    assert clean_annual_salary(135_000, "USD") == (135_000, "unchanged")
    print("Salary hygiene checks passed.")

    sparse = {"errors": [], "enough_postings": False, "retry_count": 0}
    assert route_after_check({**sparse, "errors": ["[fatal] Access denied"]}) == "start_analysis"
    assert route_after_check({**sparse, "errors": ["Adzuna job search timed out."]}) == "broaden"
    print("Fatal and sparse routing checks passed.")

    empty = merge_analysis_node({**state, "postings": [], "batch_results": [], "retry_count": 0})
    assert empty["merged_analysis"]["batches"] == 0
    assert empty["merged_analysis"]["relevant_count"] == 0
    assert empty["merged_analysis"]["salary_stats"]["n"] == 0
    print("Empty batch merge check passed.")

    city_request = request.model_copy(update={"location": "Belagavi"})
    city_plan = plan.model_copy(update={
        "location": "Belagavi", "location_aliases": ["Belagavi", "Belgaum"],
        "broader_location": "Karnataka",
    })
    city_state = {**state, "request": city_request, "search_plan": city_plan,
                  "postings": postings[:40], "retry_count": 0}
    assert check_enough_node(city_state)["enough_postings"] is False
    assert fan_out_batches(city_state) == "merge_analysis"
    print("Forty out-of-scope title matches do not satisfy the routing threshold.")

    first = broaden_node(city_state)
    assert first["search_plan"].max_days_old == 60
    assert first["search_plan"].location == "Belagavi"
    assert first["search_plan"].location_widened is False
    second = broaden_node({**city_state, "retry_count": 1})
    wide_plan = second["search_plan"]
    assert wide_plan.max_days_old == 90
    assert wide_plan.location == "Karnataka"
    assert wide_plan.location_aliases == ["Karnataka"] and wide_plan.location_widened
    assert check_enough_node({**city_state, "search_plan": wide_plan, "retry_count": 2})["enough_postings"]
    no_broader = city_plan.model_copy(update={"broader_location": ""})
    second = broaden_node({**city_state, "search_plan": no_broader, "retry_count": 1})
    assert second["search_plan"].location == "Belagavi"
    assert second["search_plan"].location_widened is False
    assert len(second["assumptions"]) == 1
    print("Location widens only on the second retry with a named broader region.")

    merge_plan = city_plan.model_copy(update={"target_postings": 40})
    merged = merge_analysis_node({**city_state, "search_plan": merge_plan, "batch_results": []})
    assert "40 title-matched postings were outside Belagavi and were excluded." in merged["assumptions"]
    assert any(note.startswith("The fetch cap (40 postings)") for note in merged["assumptions"])
    print("Location exclusions and fetch-cap disclosures are based on the retrieved postings.")

    messages = [HumanMessage("Return the hiring request.")]
    rate_limited = Mock()
    rate_attempts = []

    def answer_after_backoff(conversation):
        rate_attempts.append(list(conversation))
        if len(rate_attempts) <= 2:
            raise Exception("429 RESOURCE_EXHAUSTED")
        return request

    rate_limited.with_structured_output.return_value.invoke.side_effect = answer_after_backoff
    with patch("scout.llm.get_llm", return_value=rate_limited), patch("scout.llm._sleep") as sleep:
        assert invoke_structured(HiringRequest, messages, retries=0) == request
    assert rate_attempts == [messages, messages, messages]
    delays = [call.args[0] for call in sleep.call_args_list]
    assert len(delays) == 2 and 4 <= delays[0] <= 4.5 and 8 <= delays[1] <= 8.5
    print("Rate limits waited twice and retried the unchanged request without correction retries.")

    malformed = Mock()
    malformed_attempts = []

    def malformed_answer(conversation):
        malformed_attempts.append(list(conversation))
        return object()

    malformed.with_structured_output.return_value.invoke.side_effect = malformed_answer
    with patch("scout.llm.get_llm", return_value=malformed), patch("scout.llm._sleep") as sleep:
        try:
            invoke_structured(HiringRequest, messages)
        except StructuredOutputError:
            pass
        else:
            raise AssertionError("Expected malformed output to exhaust correction retries.")
    assert [len(conversation) for conversation in malformed_attempts] == [1, 2, 3]
    assert "Expected HiringRequest output." in malformed_attempts[-1][-1].content
    sleep.assert_not_called()
    print("Malformed output used two correction retries and raised StructuredOutputError.")

    def echo(state: ScoutState) -> dict:
        return {"search_plan": state["search_plan"]}

    builder = StateGraph(ScoutState)
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("echo", echo)
    builder.add_edge(START, "approve_plan")
    builder.add_edge("approve_plan", "echo")
    builder.add_edge("echo", END)
    checkpointer = build_graph().checkpointer
    assert isinstance(checkpointer, MemorySaver)
    review_graph = builder.compile(checkpointer=checkpointer)
    review_state = {"request": request, "search_plan": plan, "assumptions": []}

    def pause_review(thread_id: str) -> dict:
        config = {"configurable": {"thread_id": thread_id, "review_plan": True}}
        paused = review_graph.invoke(review_state, config)
        assert paused["__interrupt__"][0].value == {
            "type": "plan_approval", "role": request.role, "plan": plan.model_dump(),
        }
        return config

    approved = review_graph.invoke(Command(resume={"action": "approve"}), pause_review("approve"))
    assert approved["search_plan"] == plan
    assert approved["assumptions"] == ["Search plan reviewed and approved by user."]
    print("Plan review interrupts and approval preserves the proposed plan.")

    edits = {"title_variants": ["Business Data Analyst"], "max_days_old": 14}
    edited = review_graph.invoke(Command(resume={"action": "edit", **edits}), pause_review("edit"))
    assert edited["search_plan"] == plan.model_copy(update=edits)
    assert edited["assumptions"] == [
        "Search plan edited by user: title_variants ['Data Analyst'] -> ['Business Data Analyst'], max_days_old 30 -> 14"
    ]
    invalid = review_graph.invoke(
        Command(resume={"action": "edit", "title_variants": [], "max_days_old": 0, "target_postings": 501}),
        pause_review("invalid"),
    )
    assert invalid["search_plan"] == plan
    assert invalid["assumptions"] == [
        "Invalid edit to title_variants ignored.",
        "Invalid edit to max_days_old ignored.",
        "Invalid edit to target_postings ignored.",
    ]
    print("Plan edits update only supplied valid fields and record ignored invalid edits.")

    old_scope = plan.model_copy(update={"broader_location": "Karnataka", "location_widened": True})
    location_config = {"configurable": {"thread_id": "move", "review_plan": True}}
    review_graph.invoke({**review_state, "search_plan": old_scope}, location_config)
    moved = review_graph.invoke(
        Command(resume={"action": "edit", "location": "Mysore, Karnataka"}), location_config
    )
    assert moved["search_plan"] == old_scope.model_copy(update={
        "location": "Mysore, Karnataka", "location_aliases": ["Mysore"],
        "broader_location": "", "location_widened": False,
    })
    print("Changing the location replaces aliases and clears the previous wider scope.")

    disabled = {"configurable": {"thread_id": "disabled", "review_plan": False}}
    assert approve_plan_node(review_state, disabled) == {}
    bypassed = review_graph.invoke(review_state, disabled)
    assert "__interrupt__" not in bypassed and bypassed["search_plan"] == plan
    print("Plan review is bypassed when the flag is off.")

    from scout.memory import clear_preferences, get_store, load_location, save_location
    from scout.nodes import intake_node

    store = get_store()
    save_location(store, "tester", "Pune")
    assert load_location(store, "tester") == "Pune" and load_location(store, "other") == ""
    saved_request = HiringRequest(role="Data Analyst", location="")
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = saved_request
    with patch("scout.nodes.get_llm", return_value=llm):
        filled = intake_node({"raw_input": "Data Analyst"}, {"configurable": {"user_id": "tester"}}, store=store)
        assert filled["request"].location == "Pune" and "saved location" in filled["assumptions"][0]
        assert intake_node({"raw_input": "Data Analyst"}, {"configurable": {}}, store=store)["request"].location == ""
    clear_preferences(store, "tester")
    assert load_location(store, "tester") == ""
    print("Saved location fills a blank location only for that user and can be cleared.")

    models = []

    def limited(*args, **kwargs):
        models.append(kwargs.get("model"))
        client = Mock()
        if kwargs.get("model") == "fallback-model":
            client.with_structured_output.return_value.invoke.return_value = request
        else:
            client.with_structured_output.return_value.invoke.side_effect = RuntimeError("429 quota")
        return client

    with patch("scout.llm.get_llm", side_effect=limited), patch("scout.llm._sleep"), \
            patch("scout.llm.LLM_FALLBACK_MODEL", "fallback-model"):
        assert invoke_structured(HiringRequest, messages, retries=0) == request
    assert models == [None] * 4 + ["fallback-model"]
    print("Persistent rate limits switch once to the fallback model.")

    from scout.memory import load_currency, resolve_report_currency, save_currency

    assert resolve_report_currency(" eur ", "USD", "INR") == ("EUR", "Saved your currency preference: EUR")
    assert resolve_report_currency(None, "USD", "INR") == ("USD", "Currency taken from your saved preference: USD.")
    assert resolve_report_currency(None, None, "INR")[0] == "INR"
    save_location(store, "tester", "Pune")
    save_currency(store, "tester", "EUR")
    assert load_location(store, "tester") == "Pune" and load_currency(store, "tester") == "EUR"
    clear_preferences(store, "tester")
    assert not load_location(store, "tester") and not load_currency(store, "tester")
    print("Reporting currency uses stated, saved, then local values. Clearing removes both preferences.")

    salary_postings = [
        posting.model_copy(update={"id": str(i), "salary_min": pay})
        for i, pay in enumerate((45, 40_000, 50_000, 60_000, 70_000, 9_000_000))
    ]
    batch = BatchAnalysis(
        postings_count=6, skill_counts={}, top_employers={}, salaries_annual=[],
        postings_with_salary=6, relevant_ids=[item.id for item in salary_postings],
    )
    fx_state = {
        **state, "request": request.model_copy(update={"currency": "EUR"}),
        "search_plan": plan.model_copy(update={"country_code": "us"}),
        "postings": salary_postings, "batch_results": [batch], "retry_count": 0,
    }
    with patch("scout.nodes.fx_rate", return_value=(0.5, "2026-12-11")) as rate:
        converted = merge_analysis_node(fx_state)
        rate.assert_called_once_with("USD", "EUR")
    assert converted["merged_analysis"]["salary_currency"] == "EUR"
    assert converted["merged_analysis"]["salary_stats"] == {
        "n": 5, "median": 30_000, "p25": 25_000, "p75": 35_000,
    }
    assert any("1 disclosed salary was interpreted" in note for note in converted["assumptions"])
    assert any("1 implausible disclosed salary was excluded" in note for note in converted["assumptions"])
    assert any("1 USD = 0.5 EUR" in note for note in converted["assumptions"])
    print("USD salary plausibility runs before FX conversion, and converted statistics preserve the count.")

    with patch("scout.nodes.fx_rate", return_value=None):
        unavailable = merge_analysis_node(fx_state)
    assert unavailable["merged_analysis"]["salary_currency"] == "USD"
    assert unavailable["merged_analysis"]["salary_stats"]["median"] == 60_000
    assert "Could not convert salaries to EUR (exchange-rate lookup failed); figures are shown in USD." in unavailable["assumptions"]
    with patch("scout.nodes.fx_rate") as rate:
        same = merge_analysis_node({**fx_state, "request": request.model_copy(update={"currency": "USD"})})
        rate.assert_not_called()
    assert same["merged_analysis"]["salary_stats"] == unavailable["merged_analysis"]["salary_stats"]
    with patch("scout.analysis.httpx.get") as get:
        assert fx_rate("usd", "USD") == (1.0, "")
        get.assert_not_called()
    print("FX lookup failure preserves USD, and same-currency figures make no rate request.")
