# Talent Market Scout Agent

## Architecture

The CLI starts a LangGraph run from a role and location. The graph turns the request into an Adzuna search plan, deduplicates results, and broadens the date window from 30 to 60 to 90 days when fewer than 30 titles match. A fatal search error skips broadening. Title matching requires every meaningful token in at least one variant. Gemini then checks the posting text in batches, while Python merges employers, calculates salary and recency statistics, and attaches the evidence count and confidence to each finding. Markdown and JSON represent the same validated brief.

The live Bangalore sample illustrates why both relevance counts matter. The title filter found 69 matches among 147 fetched postings, and analysis confirmed 57. Only four confirmed postings disclosed salary, so the brief withheld the band. The earlier Austin run also exposed an employer-counting problem when Oracle and Oracle Corporation appeared separately. Employer grouping now strips legal suffixes and preserves the first display name.

## Human-in-the-loop

The clear Bangalore request proceeded directly to search. The Texas request paused for an engineering discipline and city, then resumed with the same thread ID. The final Texas brief confirmed 59 postings and based its low-confidence pay band on eight disclosed salaries. The CLI records the answers in the brief and in a separate export. The clarification node performs no side effects before its interrupt because LangGraph restarts that node on resume. There is one pause per run. If the answers leave the role unresolved, the graph skips searching. In the live vague Engineer run, two `idk` answers led to a nationwide U.S. search for Software Engineer, with both assumptions recorded.

## Failure modes

The title filter skips postings with titles that use unexpected wording, and Adzuna's short descriptions can omit tools that the employer expects. Skill shares therefore describe mentions in the text and are lower bounds. Employer suffix cleanup resolves some spelling variants but cannot reliably identify subsidiaries or staffing intermediaries. Adzuna's location matching affects the sample, and the pay bands exclude model-predicted or implausible amounts. The outlook uses posting demand alone, so it should not be read as an estimate of candidate availability. A paused run can only resume while the CLI process remains alive.

The first Texas attempt exhausted Gemini's extraction retries on a 156-posting batch. It kept the title matches and omitted skills. I raised the extraction output budget, and subsequent live samples returned skills. If extraction fails, the brief records that those results were retained without Gemini confirmation. Gemini can still phrase a concentration figure awkwardly, even when it uses the supplied counts.

The Belagavi search broadened twice and found 24 title matches, but none survived analysis for Rust embedded work. The brief withheld a data-based outlook instead of treating those matches as market evidence.

## What's next

Compare the rejected titles and extracted skills with a manually labelled sample before changing the relevance threshold. Measure which salary-unit corrections agree with the original ads, and test regional searches against known locations before relying on nationwide fallbacks. Consider durable checkpoints only if users need to resume after closing the CLI.
