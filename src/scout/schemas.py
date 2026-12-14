"""Give tool output and the graph a shared vocabulary for market evidence."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HiringRequest(BaseModel):
    """Preserve what the hiring team specified before planning a search."""

    role: str
    location: str
    seniority: str | None = None
    work_mode: Literal["remote", "on-site", "hybrid"] | None = None
    currency: str | None = None


class RefinedRequest(BaseModel):
    """Keep interpretations of vague answers visible alongside the updated request."""

    request: HiringRequest
    assumptions: list[str]


class ClarityCheck(BaseModel):
    """Keep clarification focused on the decisions that affect the search."""

    is_clear: bool
    questions: list[str] = Field(max_length=3)
    reason: str

    @field_validator("questions", mode="before")
    @classmethod
    def limit_questions(cls, questions: list[str]) -> list[str]:
        """Cap the number of questions a hiring manager must answer."""
        if isinstance(questions, (list, tuple)) and len(questions) > 3:
            raise ValueError("Ask at most 3 clarifying questions.")
        return questions


class SearchPlan(BaseModel):
    """Make the scope of the posting sample explicit before collecting it."""

    title_variants: list[str]
    location: str
    country_code: str
    max_days_old: int
    target_postings: int
    location_aliases: list[str] = Field(default_factory=list)
    broader_location: str = ""
    location_widened: bool = False


class Posting(BaseModel):
    """Retain the source and salary provenance needed to interpret each posting."""

    id: str
    title: str
    company: str
    location: str
    description: str
    location_area: list[str] = Field(default_factory=list)
    salary_min: float | None = None
    salary_max: float | None = None
    currency: str | None = None
    salary_period: Literal["year", "month", "hour"] | None = None
    salary_is_predicted: bool
    created: str | None = None
    url: str | None = None


class PostingExtraction(BaseModel):
    """Tie each model judgment to a posting Python can independently identify."""

    posting_id: str
    is_relevant: bool
    skills: list[str]


class BatchExtraction(BaseModel):
    """Group posting judgments without outsourcing any arithmetic to the model."""

    extractions: list[PostingExtraction]


class BatchAnalysis(BaseModel):
    """Keep counts and comparable salary observations available for merging."""

    postings_count: int
    skill_counts: dict[str, int] = Field(
        description="Count each skill once per posting and merge spelling variants."
    )
    top_employers: dict[str, int]
    salaries_annual: list[float] = Field(
        description="Salary observations normalized to one currency and an annual period."
    )
    postings_with_salary: int
    relevant_ids: list[str] = Field(default_factory=list)


class Insight(BaseModel):
    """Pair each finding with its confidence and the size of its evidence base."""

    statement: str
    confidence: Literal["High", "Medium", "Low"]
    postings_behind: int


class Recommendations(BaseModel):
    """Turn observed titles, pay, and skills into hiring decisions."""

    suggested_title: str
    salary_band: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    """Give the hiring team a short explanation of expected difficulty."""

    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="A one-line reason for the outlook.")


class InsightDraft(BaseModel):
    """Let Python attach the evidence and confidence for each written insight."""

    fact_id: str
    statement: str


class BriefDraft(BaseModel):
    """Keep generated wording separate from the measured counts and pay band."""

    summary: str
    insights: list[InsightDraft]
    suggested_title: str
    top_skills: list[str]
    hiring_outlook: HiringOutlook


class RunNotes(BaseModel):
    """Show which answers, assumptions, and postings informed the brief."""

    questions_asked: list[str]
    answers_given: list[str]
    postings_analysed: int
    assumptions: list[str]


class MarketBrief(BaseModel):
    """Keep hiring advice and its supporting evidence together."""

    summary: str = Field(description="A summary of the market in 2–3 sentences.")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
