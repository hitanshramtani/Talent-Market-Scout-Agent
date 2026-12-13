# Write-up (1 page): Talent Market Scout Agent

## Architecture
_To finish after your own runs. Explain the graph (see README) and each `AgentState` field: `request`, `qa`,
`questions`, `is_clear`, `clarify_rounds`, `assumptions`, `plan`, `postings`, `query_totals`, `retry_count`,
`batch_results` (reducer, merged from parallel Send workers), `stats`, `brief`, `run_notes` (reducer).
Key decision: the LLM extracts and writes; code computes every number, confidence tag and the outlook._

## Human-in-the-loop
_Pause 1: `ask_user` calls `interrupt({questions})`; the run resumes with `Command(resume=answers)` on the same
`thread_id` via the Postgres checkpointer. The node has no side effects before `interrupt()` because it re-executes on
resume. Pause 2 (optional): `approve_plan`. Vague answers: after `max_clarify_rounds` the agent proceeds with a
recorded assumption instead of looping._

## Failure modes (be honest)
_Fill from your real runs. Candidates: truncated descriptions limit skill recall; the title-token relevance filter can
drop valid unusual titles; outlook is a demand proxy; Adzuna salary coverage is patchy; location broadening mixes
scopes; the LLM relevance flag is not validated against labelled ground truth._

## What's next
_Full-description sources where ToS allows, supply-side signals, a labelled relevance eval set, a LangGraph Store for
cross-run memory, streaming progress to the UI._
