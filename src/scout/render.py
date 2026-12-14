"""Render the validated brief without involving the model a second time."""

from .schemas import MarketBrief


def brief_to_markdown(brief: MarketBrief) -> str:
    """Keep terminal and saved versions of the brief identical."""
    recommendations = brief.recommendations
    outlook = brief.hiring_outlook
    notes = brief.run_notes
    skills = ", ".join(recommendations.top_skills) or "None identified"
    lines = [
        "# Talent market brief",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Insights",
        "",
        *(
            f"- [{insight.confidence} | {insight.postings_behind} postings] {insight.statement}"
            for insight in brief.insights
        ),
        "",
        "## Recommendations",
        "",
        f"- **Suggested title** — {recommendations.suggested_title}",
        f"- **Salary band** — {recommendations.salary_band}",
        f"- **Top skills** — {skills}",
        "",
        "## Hiring outlook",
        "",
        f"**{outlook.label}** — {outlook.reason}",
        "",
        "## Run notes",
        "",
        f"- Postings analysed — {notes.postings_analysed}",
    ]
    if notes.questions_asked:
        for index, question in enumerate(notes.questions_asked):
            answer = notes.answers_given[index].strip() if index < len(notes.answers_given) else ""
            lines.append(f"- **Question** — {question} **Answer** — {answer or '(blank)'}")
    else:
        lines.append("- No clarification questions were asked.")
    if notes.assumptions:
        lines.extend(["", "Assumptions", "", *(f"- {note}" for note in notes.assumptions)])
    return "\n".join(lines) + "\n"
