# Talent Market Scout Agent

## Architecture

The CLI starts a LangGraph run from a role and location. The graph deduplicates Adzuna results and requires both a title match and a location match. An exact alias in the area hierarchy can identify a county below the state level. The filter uses that county as a metro heuristic and discloses its inclusions. When fewer than 30 results match, the default window expands from 30 to 60 days on the first retry. The second brings it to 90 days and uses the containing region if the plan names one. Gemini checks occupational fit in batches, while Python calculates the evidence counts, salary, recency, and confidence.

The Bangalore sample retrieved 130 postings. Of those, 61 matched the title and location, and analysis confirmed 60. Only four confirmed postings disclosed salary, so the brief withheld the band. An earlier Austin run exposed an employer-counting problem when Oracle and Oracle Corporation appeared separately. Employer grouping now strips legal suffixes and preserves the first display name.

## Human-in-the-loop

The clear Bangalore sample proceeded directly to search. The Texas sample paused for an engineering discipline and city, then resumed with the same thread ID. The regenerated Austin brief confirmed 101 postings and based its medium-confidence pay band on 15 disclosed salaries. The CLI records clarification answers in the brief and in a separate export. If the answers leave the role unresolved, the graph skips searching. If only the location remains unknown, it records the nationwide default.

With `--review-plan`, a second kind of pause lets the reviewer approve or edit the proposed title variants, location, date window, and posting target before the first fetch. It is opt-in so clear requests still go straight through. Two live runs used it on Data Analyst, Bangalore. Approving unchanged confirmed 145 of 183 retrieved postings. Removing the Data Analytics Specialist variant and setting a 14-day window confirmed 132 of 180, and the brief recorded the edit as an assumption. Invalid edits, such as a zero-day window, keep the old value and are recorded as ignored. Both interrupting nodes defer work until resume so replaying either node has no duplicate effects.

## Failure modes

Unusual titles can be missed before analysis, and Adzuna's short descriptions can omit skills employers expect. Geographic matching depends on the area hierarchy and Gemini's aliases. A nearby suburb can be missed, and a county can exceed a city's actual labor market. When the fetch cap is reached, counts from the retrieved postings are a lower bound. Pay bands exclude estimated or implausible amounts. The outlook uses posting demand alone, and a paused run can only resume while the CLI process remains alive.

The CLI caps batch concurrency at three. Structured Gemini calls repeat the same request after rate limits, waiting 4, 8, and 16 seconds plus small jitter. Malformed output has a separate correction budget. If extraction fails, the brief records that the filter matches were retained without Gemini confirmation.

The initial Belagavi diagnosis found title matches in the Bangalore area, which showed why location needs a separate filter. In the regenerated Austin sample, 66 postings qualified through Travis County, including postings tagged Bee Cave, Tarrytown, and Balcones. The brief discloses that inclusion.

A later Belagavi diagnostic showed that narrow title variants missed titles such as Embedded Engr II and Embedded Developer even when the location matched. The filter now normalizes title synonyms and plurals on both sides, and the planner is instructed to include a broad variant without a technology qualifier. The live rerun planned Embedded Engineer, Rust Embedded Engineer, and Firmware Engineer. In that run 87 of 149 retrieved postings passed the title and location filter, compared with 25 before, and analysis confirmed 84. The comparison is not like-for-like: the rerun reached the Karnataka fallback after two retries and retrieved a different set, so part of the gain may come from the wider scope.

All three live outlook checks displayed Competitive, and so did the Belagavi rerun and every sample, so the label showed no diversity in practice. Machine Learning Engineer in Bangalore had 70 relevant postings, 52 distinct employers, 59% dated within 14 days, and 9% pay disclosure. Warehouse Associate in Chicago had 60 postings, 27 employers, 88% within 14 days, and 73% pay disclosure. Both received Competitive despite those differences. Marine Biologist in Mumbai returned no relevant postings, so Competitive was the neutral default and its reason said the outlook was unassessed. The machine-learning plan also used Engineer by itself, which illustrates why broader title variants still need an occupational relevance check.

## What's next

Compare the rejected titles and extracted skills with a manually labelled sample before changing the relevance threshold. Measure which salary-unit corrections agree with the original ads, and test regional searches against known locations before relying on nationwide fallbacks. Consider durable checkpoints only if users need to resume after closing the CLI.
