"""Guard the whole-title matching rules without using either API."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scout.analysis import is_relevant_title, normalize_company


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
    assert normalize_company("Oracle") == normalize_company("Oracle Corporation")
    assert normalize_company("Capital One") != normalize_company("Capital One Financial")
    print("Employer normalization checks passed.")
