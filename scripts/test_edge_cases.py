"""Keep batch boundaries, fatal routing, and salary cleanup independently checkable."""

import sys
from pathlib import Path

from langgraph.types import Send

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scout.analysis import clean_annual_salary, posting_annual_salary
from scout.graph import fan_out_batches, route_after_check
from scout.nodes import merge_analysis_node
from scout.schemas import HiringRequest, Posting, SearchPlan


if __name__ == "__main__":
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    plan = SearchPlan(
        title_variants=["Data Analyst"],
        location="Bangalore",
        country_code="in",
        max_days_old=30,
        target_postings=100,
    )
    posting = Posting(
        id="0", title="Data Analyst", company="Example", location="Bangalore",
        description="", salary_min=45, currency="USD", salary_period="year",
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

    empty = merge_analysis_node({"request": request, "postings": [], "batch_results": [], "retry_count": 0})
    assert empty["merged_analysis"]["batches"] == 0
    assert empty["merged_analysis"]["relevant_count"] == 0
    assert empty["merged_analysis"]["salary_stats"]["n"] == 0
    print("Empty batch merge check passed.")
