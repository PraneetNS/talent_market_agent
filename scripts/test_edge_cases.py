"""Keep batch boundaries, fatal routing, and salary cleanup independently checkable."""

import sys
from pathlib import Path

from langgraph.types import Send

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scout.analysis import clean_annual_salary, posting_annual_salary
from scout.graph import fan_out_batches, route_after_check
from scout.nodes import broaden_node, check_enough_node, merge_analysis_node
from scout.schemas import HiringRequest, Posting, SearchPlan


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
