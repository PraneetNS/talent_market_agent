# Talent Market Scout Agent

## Architecture

The CLI starts a LangGraph run from a role and location. The graph turns the request into an Adzuna search plan, deduplicates results, and broadens the date window from 30 to 60 to 90 days when fewer than 30 titles match. A fatal search error skips broadening. Title matching requires every meaningful token in at least one variant. Gemini then checks the posting text in batches, while Python merges employers, calculates salary and recency statistics, and attaches the evidence count and confidence to each finding. Markdown and JSON represent the same validated brief.

The live Bangalore sample illustrates why both relevance counts matter. The title filter found 52 matches among 63 fetched postings, and analysis confirmed 48. Only four confirmed postings disclosed salary, so the brief withheld the band. An earlier Austin run exposed an employer-counting problem when Oracle and Oracle Corporation appeared separately. Employer grouping now strips legal suffixes and preserves the first display name.

## Human-in-the-loop

The clear Bangalore request proceeded directly to search. The Texas request paused for an engineering discipline and city, then resumed with the same thread ID. The regenerated Texas brief confirmed 100 postings and based its medium-confidence pay band on 16 disclosed salaries. The CLI records the answers in the brief and in a separate export. The clarification node performs no side effects before its interrupt because LangGraph restarts that node on resume. There is one pause per run. If the answers leave the role unresolved, the graph skips searching. In the live vague Engineer run, two `idk` answers led to a nationwide U.S. search for Software Engineer, with both assumptions recorded.

## Failure modes

The title filter skips postings with titles that use unexpected wording, and Adzuna's short descriptions can omit tools that the employer expects. Skill shares therefore describe mentions in the text and are lower bounds. Employer suffix cleanup resolves some spelling variants but cannot reliably identify subsidiaries or staffing intermediaries. Adzuna's location matching affects the sample, and the pay bands exclude model-predicted or implausible amounts. The outlook uses posting demand alone, so it should not be read as an estimate of candidate availability. A paused run can only resume while the CLI process remains alive.

An earlier Texas attempt exhausted Gemini's extraction retries and kept the title matches without skills. After the output budget was raised, live batches returned skills. The brief records when extraction fails and title matches were retained without Gemini confirmation. Gemini can still phrase a concentration figure awkwardly, even when it uses the supplied counts.

The initial Belagavi diagnosis found title matches only in the Bangalore area. Gemini rejected them all, including firmware engineers. The revised prompt uses the search title variants and accepts the occupation even if the posting does not mention Rust. The rerun found occupation matches, but title relevance cannot establish whether a posting is local to Belagavi.

## What's next

Compare the rejected titles and extracted skills with a manually labelled sample before changing the relevance threshold. Measure which salary-unit corrections agree with the original ads, and test regional searches against known locations before relying on nationwide fallbacks. Consider durable checkpoints only if users need to resume after closing the CLI.
