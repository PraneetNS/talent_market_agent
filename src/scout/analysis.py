"""Keep evidence calculations reproducible from the collected postings."""

# The LLM understands language (skills, relevance, and writing). Python counts and
# calculates every median, percentage, and other number in the brief from real postings.

import re
import statistics
import unicodedata
from collections.abc import Set
from datetime import UTC, datetime
from math import isfinite
from typing import Literal

import httpx

from .schemas import HiringRequest, Posting, SearchPlan

TITLE_IGNORED_TOKENS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate",
    "intern", "trainee", "i", "ii", "iii", "and", "of", "the", "for",
}

# Employers use these role words interchangeably in job titles.
TOKEN_SYNONYMS = {
    "developer": "engineer",
    "programmer": "engineer",
    "engr": "engineer",
    "engineering": "engineer",
}

SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgres sql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "nodejs": "Node.js",
    "node.js": "Node.js",
}

MIN_SALARY_SAMPLE = 5
# Require a baseline of 30 relevant titles before proceeding without broadening.
MIN_RELEVANT_POSTINGS = 30

# Judgment-call thresholds on demand-side posting data only. They are unvalidated.
LONG_OPEN_DAYS = 21
THIN_HARD_TO_FILL_LIMIT = 15
FAVOURABLE_POSTING_LIMIT = 60
FAVOURABLE_EMPLOYER_LIMIT = 30
FAVOURABLE_FRESH_SHARE = 0.70
FAVOURABLE_MEDIAN_AGE_DAYS = 10


def choose_outlook(signals: dict) -> tuple[Literal["Favourable", "Competitive", "Hard to fill"], str]:
    """Apply ordered demand rules independently of the brief-writing model."""
    count = signals["relevant_count"]
    if count == 0:
        return "Competitive", "Not assessed from data: no relevant postings were found."
    age = signals["median_age_days"]
    fresh = signals["fresh_14d_share"]
    if age is not None and age >= LONG_OPEN_DAYS:
        return "Hard to fill", f"median posting age is at least {LONG_OPEN_DAYS} days"
    if signals["thin_evidence"] and count < THIN_HARD_TO_FILL_LIMIT:
        return "Hard to fill", f"the sample is thin with fewer than {THIN_HARD_TO_FILL_LIMIT} relevant postings"
    if (
        count < FAVOURABLE_POSTING_LIMIT
        and signals["distinct_employers"] < FAVOURABLE_EMPLOYER_LIMIT
        and fresh is not None and fresh >= FAVOURABLE_FRESH_SHARE
        and age is not None and age <= FAVOURABLE_MEDIAN_AGE_DAYS
    ):
        return "Favourable", (
            f"fewer than {FAVOURABLE_POSTING_LIMIT} postings and {FAVOURABLE_EMPLOYER_LIMIT} employers, "
            f"with at least {FAVOURABLE_FRESH_SHARE:.0%} fresh within 14 days and median age at most "
            f"{FAVOURABLE_MEDIAN_AGE_DAYS} days"
        )
    return "Competitive", "neither the hard-to-fill nor the favourable demand rule was met"

COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD",
    "ca": "CAD", "de": "EUR", "fr": "EUR",
}


def fx_rate(from_cur: str, to_cur: str) -> tuple[float, str] | None:
    """Try both Frankfurter endpoints before keeping the source currency."""
    source, target = from_cur.upper(), to_cur.upper()
    if source == target:
        return 1.0, ""
    for url, params in (
        ("https://api.frankfurter.dev/v1/latest", {"base": source, "symbols": target}),
        ("https://api.frankfurter.app/latest", {"from": source, "to": target}),
    ):
        try:
            response = httpx.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            rate = float(data["rates"][target])
            date = data["date"]
            if isfinite(rate) and rate > 0 and isinstance(date, str) and date:
                return rate, date
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            continue
    return None

# Deliberately wide sanity bounds for annual pay, not market claims.
PLAUSIBLE_ANNUAL = {
    "USD": (20_000, 1_000_000),
    "INR": (100_000, 100_000_000),
    "GBP": (10_000, 500_000),
    "EUR": (10_000, 500_000),
    "AUD": (15_000, 800_000),
    "CAD": (15_000, 800_000),
}

COMPANY_SUFFIXES = {
    "inc", "incorporated", "llc", "ltd", "limited", "pvt", "private", "corp",
    "corporation", "co", "company", "gmbh", "plc", "llp",
}

# Under 15 postings is directional only. At least 50 is stable enough to share
# with a client, so confidence follows the number of postings behind each fact.
HIGH_CONFIDENCE_MIN = 50
MEDIUM_CONFIDENCE_MIN = 15


def normalize_token(token: str) -> str:
    """Match common role synonyms and plurals with one rule on both sides."""
    token = TOKEN_SYNONYMS.get(token, token)
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def is_relevant_title(title: str, title_variants: list[str]) -> bool:
    """Require the full role vocabulary so shared fragments do not inflate coverage."""
    title_tokens = {normalize_token(token) for token in re.findall(r"[a-z0-9+#]+", title.lower())}
    for variant in title_variants:
        required = {
            normalize_token(token) for token in re.findall(r"[a-z0-9+#]+", variant.lower())
            if token not in TITLE_IGNORED_TOKENS
        }
        if required and required <= title_tokens:
            return True
    return False


def derive_metro_parents(postings: list[Posting], aliases: list[str]) -> set[str]:
    """Infer a local parent from explicit aliases in retrieved area hierarchies."""
    alias_keys = {alias.strip().casefold() for alias in aliases if alias.strip()}
    parents = {}
    # Adzuna can put a county between state and city in US-style hierarchies.
    # The county is a heuristic for the metro area, disclosed in the brief.
    for posting in postings:
        for index, place in enumerate(posting.location_area[3:], start=3):
            if place.strip().casefold() in alias_keys:
                parent = posting.location_area[index - 1].strip()
                if parent:
                    parents.setdefault(parent.casefold(), parent)
    return set(parents.values())


def location_matches(
    posting: Posting, aliases: list[str], metro_parents: Set[str] = frozenset()
) -> bool:
    """Use Adzuna's hierarchy or a complete place name to keep the geographic scope."""
    if not aliases:
        return True
    area = {place.strip().casefold() for place in posting.location_area}
    display = posting.location.casefold()
    return bool(area.intersection(parent.strip().casefold() for parent in metro_parents)) or any(
        alias in area or re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", display)
        for name in aliases
        if (alias := name.strip().casefold())
    )


def is_relevant_posting(
    posting: Posting, plan: SearchPlan, metro_parents: Set[str] = frozenset()
) -> bool:
    """Require both the occupation and geographic scope before analysing a posting."""
    return is_relevant_title(posting.title, plan.title_variants) and location_matches(
        posting, plan.location_aliases, metro_parents
    )


def scope_text(request: HiringRequest, plan: SearchPlan) -> str:
    """Use a fixed disclosure when the evidence covers a wider region."""
    if plan.location_widened:
        return (
            f"Too few postings were found in {request.location}, so the results "
            f"cover the wider region of {plan.location}."
        )
    return f"The search covers {plan.location or 'the United States nationwide'}."


def normalize_skill(raw: str) -> str:
    """Merge common aliases while retaining the spelling of unlisted skills."""
    cleaned = " ".join(raw.split())
    return SKILL_ALIASES.get(cleaned.casefold(), cleaned)


def normalize_company(name: str) -> str:
    """Merge legal name variants while leaving meaningful name words intact."""
    tokens = "".join(
        char for char in name.casefold() if not unicodedata.category(char).startswith("P")
    ).split()
    while tokens and tokens[-1] in COMPANY_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def annualize(value: float, period: Literal["year", "month", "hour"]) -> float:
    """Put disclosed pay on one time basis without changing its currency."""
    return value * {"year": 1, "month": 12, "hour": 2080}[period]


def posting_annual_salary(posting: Posting) -> float | None:
    """Use employer-disclosed pay with a known period to estimate each midpoint."""
    if posting.salary_is_predicted or posting.salary_period is None:
        return None
    amounts = [amount for amount in (posting.salary_min, posting.salary_max) if amount is not None]
    if not amounts:
        return None
    return annualize(statistics.mean(amounts), posting.salary_period)


def clean_annual_salary(
    value: float, currency: str | None,
) -> tuple[float | None, Literal["unchanged", "reinterpreted", "excluded"]]:
    """Flag bad provider units without trusting outliers in the published band."""
    if not isfinite(value):
        return None, "excluded"
    bounds = PLAUSIBLE_ANNUAL.get((currency or "").upper())
    if bounds is None:
        return value, "unchanged"
    lower, upper = bounds
    if lower <= value <= upper:
        return value, "unchanged"
    if value < lower:
        for candidate in (annualize(value, "hour"), annualize(value, "month")):
            if lower <= candidate <= upper:
                return candidate, "reinterpreted"
    return None, "excluded"


def salary_stats(values: list[float]) -> dict:
    """Avoid reporting pay percentiles from a very small sample."""
    result = {"n": len(values), "median": None, "p25": None, "p75": None}
    if len(values) >= MIN_SALARY_SAMPLE:
        p25, _, p75 = statistics.quantiles(values, n=4, method="inclusive")
        result.update(median=statistics.median(values), p25=p25, p75=p75)
    return result


def recency_stats(postings: list[Posting]) -> dict:
    """Measure recency against dated postings and report missing or invalid dates."""
    now = datetime.now(UTC)
    ages = []
    ignored = 0
    for posting in postings:
        try:
            created = datetime.fromisoformat(posting.created or "")
        except ValueError:
            ignored += 1
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        ages.append(max(0.0, (now - created).total_seconds() / 86400))
    return {
        "share_last_7_days": sum(age <= 7 for age in ages) / len(ages) if ages else None,
        "share_last_14_days": sum(age <= 14 for age in ages) / len(ages) if ages else None,
        "median_age_days": statistics.median(ages) if ages else None,
        "ignored": ignored,
    }


def confidence_for(n: int) -> Literal["High", "Medium", "Low"]:
    """Apply one evidence threshold to every published finding."""
    if n >= HIGH_CONFIDENCE_MIN:
        return "High"
    if n >= MEDIUM_CONFIDENCE_MIN:
        return "Medium"
    return "Low"


def build_facts(merged: dict, request: HiringRequest, plan: SearchPlan) -> list[dict]:
    """Provide the brief writer with statements whose numbers Python computed."""
    relevant = merged["relevant_count"]
    fetched = merged["total_fetched"]
    recency = merged["recency_stats"]
    employers = list(merged["top_employers"].items())[:5]
    salary = merged["salary_stats"]
    currency = merged["salary_currency"] or "currency unspecified"
    facts = []

    def add(fact_id: str, text: str, count: int) -> None:
        """Attach the evidence size and confidence before the model sees the fact."""
        facts.append(
            {"id": fact_id, "text": text, "postings_behind": count, "confidence": confidence_for(count)}
        )

    add(
        "volume",
        f"Found {relevant:,} relevant postings out of {fetched:,} fetched "
        f"within the {plan.max_days_old}-day search window.",
        relevant,
    )
    if plan.location_widened:
        add("scope", scope_text(request, plan), relevant)
    elif parents := merged.get("metro_inclusions"):
        add("scope", f"The search covers {plan.location} and includes postings elsewhere in {', '.join(parents)}.", relevant)
    if merged["retry_count"] >= 2 and relevant < MIN_RELEVANT_POSTINGS:
        add(
            "thin_evidence",
            f"Findings are thin: only {relevant:,} relevant postings were found out of "
            f"{fetched:,} fetched even after broadening to {plan.max_days_old} days.",
            relevant,
        )
    if recency["median_age_days"] is None:
        recency_text = f"No relevant postings had a usable date ({recency['ignored']:,} ignored)."
    else:
        recency_text = (
            f"Of dated relevant postings, {recency['share_last_7_days']:.0%} were from "
            f"the last 7 days and {recency['share_last_14_days']:.0%} from the last 14 days. "
            f"Median age was {recency['median_age_days']:.1f} days "
            f"({recency['ignored']:,} missing or invalid dates ignored)."
        )
    add("recency", recency_text, relevant)

    employer_text = ", ".join(f"{name} ({count:,})" for name, count in employers)
    add(
        "employers",
        f"Employers with the most postings: {employer_text}." if employers
        else "No employers were identified among the relevant postings.",
        sum(count for _, count in employers),
    )
    add(
        "employer_breadth",
        f"There were {merged['distinct_employers']:,} distinct employers, and the top "
        f"five accounted for {merged['top_five_employer_share']:.0%} of relevant postings.",
        relevant,
    )
    if salary["n"] >= MIN_SALARY_SAMPLE:
        add(
            "salary",
            f"Median disclosed annual pay was {currency} {salary['median']:,.0f}. "
            f"The middle 50% was {currency} {salary['p25']:,.0f} to {salary['p75']:,.0f} "
            f"across {salary['n']:,} salaries.",
            salary["n"],
        )
    if relevant:
        disclosure_text = (
            f"{merged['pay_disclosure_share']:.0%} of relevant postings disclosed pay "
            f"({merged['postings_with_salary']:,} of {relevant:,})."
        )
    else:
        disclosure_text = "No relevant postings were available to measure pay disclosure."
    add("pay_disclosure", disclosure_text, relevant)
    for index, (skill, count) in enumerate(list(merged["top_skills"].items())[:8], start=1):
        percent = count / relevant if relevant else 0
        add(
            f"skill_{index}",
            f"{skill} is mentioned in the text of {count:,} of {relevant:,} "
            f"relevant postings ({percent:.0%}).",
            count,
        )
    return facts
