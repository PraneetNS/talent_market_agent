"""Guard the whole-title matching rules without using either API."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scout.analysis import choose_outlook, derive_metro_parents, is_relevant_title, location_matches, normalize_company
from scout.schemas import Posting


if __name__ == "__main__":
    variants = ["Data Analyst"]
    assert is_relevant_title("Senior Data Analyst", variants)
    assert is_relevant_title("Data Analyst II", variants)
    assert not is_relevant_title("Financial Analyst", variants)
    assert not is_relevant_title("Database Administrator", variants)
    assert not is_relevant_title("Data Entry Operator", variants)
    assert is_relevant_title("Developer (C++)", ["Senior C++ Developer"])
    assert not is_relevant_title("Developer (C#)", ["Senior C++ Developer"])
    assert not is_relevant_title("Anything", ["Senior II"])
    print("Title relevance checks passed.")
    embedded = ["Embedded Engineer", "Firmware Engineer"]
    for title in (
        "Embedded Engr II", "Senior Embedded Software Engineer", "Embedded Developer",
        "Senior Staff, Firmware Verification Engineering",
    ):
        assert is_relevant_title(title, embedded)
    assert not is_relevant_title("Embedded Design", embedded)
    assert not is_relevant_title("Financial Analyst", embedded)
    assert is_relevant_title("Senior Data Analysts", ["Data Analyst"])
    assert not is_relevant_title("Database Administrator", ["Data Analyst"])
    assert not is_relevant_title("Data Entry Operator", ["Data Analyst"])
    print("Title synonyms and plurals preserve whole-variant relevance.")
    assert normalize_company("Oracle") == normalize_company("Oracle Corporation")
    assert normalize_company("Capital One") != normalize_company("Capital One Financial")
    print("Employer normalization checks passed.")
    posting = Posting(
        id="0", title="Data Analyst", company="Example", location="Central district",
        location_area=["India", "Karnataka", "Bangalore"], description="",
        salary_is_predicted=False,
    )
    assert location_matches(posting, ["Bangalore", "Bengaluru"])
    assert not location_matches(posting, ["Belagavi", "Belgaum"])
    assert location_matches(posting, ["karnataka"])
    assert location_matches(posting, [])
    display_only = posting.model_copy(update={"location_area": [], "location": "Bangalore Road, Pune"})
    assert location_matches(display_only, ["Bangalore"])
    embedded_name = display_only.model_copy(update={"location": "Bangalorean Road, Pune"})
    assert not location_matches(embedded_name, ["Bangalore"])
    print("Location hierarchy, aliases, whole words, and blank scope checks passed.")

    austin = posting.model_copy(update={
        "location": "Austin, Texas", "location_area": ["US", "Texas", "Travis County", "Austin"],
    })
    bee_cave = posting.model_copy(update={
        "location": "Bee Cave, Travis County", "location_area": ["US", "Texas", "Travis County", "Bee Cave"],
    })
    houston = posting.model_copy(update={
        "location": "Houston, Texas", "location_area": ["US", "Texas", "Harris County", "Houston"],
    })
    assert location_matches(austin, ["Austin"])
    parents = derive_metro_parents([austin], ["Austin"])
    assert parents == {"Travis County"}
    assert location_matches(bee_cave, ["Austin"], parents)
    assert not location_matches(bee_cave, ["Austin"])
    assert not location_matches(houston, ["Austin"], parents)
    assert derive_metro_parents([bee_cave.model_copy(update={"location": "Austin area"})], ["Austin"]) == set()
    assert derive_metro_parents([austin], ["Texas"]) == set()
    assert derive_metro_parents([posting], ["Bangalore", "Bengaluru"]) == set()
    mysore = posting.model_copy(update={"location": "Mysore, Karnataka", "location_area": ["India", "Karnataka", "Mysore"]})
    assert not location_matches(mysore, ["Bangalore", "Bengaluru"])
    print("County matching applies only to a parent inferred from a strict area match.")

    signals = {
        "relevant_count": 35, "distinct_employers": 20, "fresh_14d_share": 0.70,
        "median_age_days": 10, "thin_evidence": False,
    }
    assert choose_outlook({"relevant_count": 0}) == (
        "Competitive", "Not assessed from data: no relevant postings were found."
    )
    assert choose_outlook({**signals, "median_age_days": 21})[0] == "Hard to fill"
    assert choose_outlook({**signals, "relevant_count": 14, "thin_evidence": True})[0] == "Hard to fill"
    assert choose_outlook(signals)[0] == "Favourable"
    assert choose_outlook({**signals, "relevant_count": 60})[0] == "Competitive"
    assert choose_outlook({**signals, "median_age_days": None})[0] == "Competitive"
    print("Outlook rules cover the empty, hard-to-fill, favourable, and competitive cases.")
