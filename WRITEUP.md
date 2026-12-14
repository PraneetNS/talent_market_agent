# Talent Market Scout Agent

## Architecture

The CLI starts a LangGraph run from a role and location. The graph deduplicates Adzuna results and checks each posting against both the title variants and the requested place. The first retry expands the window from 30 to 60 days when fewer than 30 results match. The second expands it to 90 days and uses the containing region if the plan names one. A fatal search error skips broadening. Gemini then checks occupational fit in batches, while Python calculates evidence counts, salary, recency, and confidence. Markdown and JSON represent the same validated brief.

The Bangalore sample retrieved 109 postings. All 64 title matches passed the location filter, and analysis confirmed 54. Only four confirmed postings disclosed salary, so the brief withheld the band. An earlier Austin run exposed an employer-counting problem when Oracle and Oracle Corporation appeared separately. Employer grouping now strips legal suffixes and preserves the first display name.

## Human-in-the-loop

The clear Bangalore request proceeded directly to search. The Texas request paused for an engineering discipline and city, then resumed with the same thread ID. The regenerated Austin brief confirmed 21 postings and based its low-confidence pay band on 10 disclosed salaries. The CLI records the answers in the brief and in a separate export. The clarification node performs no side effects before its interrupt because LangGraph restarts that node on resume. There is one pause per run. If the answers leave the role unresolved, the graph skips searching. In the live vague Engineer run, two `idk` answers led to a nationwide U.S. search for Software Engineer, with both assumptions recorded.

## Failure modes

Unusual titles can be missed before analysis, and Adzuna's short descriptions can omit skills employers expect. Geographic matching depends on the area hierarchy and Gemini's aliases, so a nearby suburb can be excluded. Deduplication can group distinct ads listed under the same title, company, and location. When the fetch cap is reached, counts from the retrieved postings are a lower bound. Pay bands exclude estimated or implausible amounts. The outlook uses posting demand alone, and a paused run can only resume while the CLI process remains alive.

An earlier Texas attempt exhausted Gemini's extraction retries and kept the title matches without skills. After the output budget was raised, live batches returned skills. The brief records when extraction fails and title matches were retained without Gemini confirmation. Gemini can still phrase a concentration figure awkwardly, even when it uses the supplied counts.

The initial Belagavi diagnosis found title matches in the Bangalore area. The live location-scoped rerun found no city matches, widened to Karnataka on the second retry, and identified the results as regional. Its location exclusion count used Karnataka as the effective scope. In the Austin run, 76 of 106 title matches failed the city filter. Among the excluded listings were 52 labeled Bee Cave, 18 labeled Tarrytown, and one labeled Travis Heights, illustrating how provider geography can omit the city name.

## What's next

Compare the rejected titles and extracted skills with a manually labelled sample before changing the relevance threshold. Measure which salary-unit corrections agree with the original ads, and test regional searches against known locations before relying on nationwide fallbacks. Consider durable checkpoints only if users need to resume after closing the CLI.
