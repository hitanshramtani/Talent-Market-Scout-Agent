# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that turns a hiring request ("Data Analyst, Bangalore") into an
evidence-backed talent-market brief: open jobs, pay, in-demand skills, and hiring difficulty.

Backend: single-file **FastAPI** (`backend.py`) · UI: **Streamlit** (`app.py`) · Storage: **PostgreSQL** ·
LLM: OpenAI · Jobs data: Adzuna.

## Features
- Explicit `StateGraph` with typed state; both routing decisions are conditional edges (clarify-or-skip, enough-postings-or-broaden)
- `interrupt()` + `Command(resume=...)` pause for 1-3 clarifying questions, plus an **optional 2nd pause** to approve/edit the search plan
- `PostgresSaver` checkpointer (falls back to `MemorySaver` if Postgres is down): a paused run resumes on the same thread, even after a server restart
- Jobs API as a `@tool` bound to the model (`tool_choice="required"`); backoff on 429/5xx/timeouts; dedupe by id and by title+company+location
- Parallel batch analysis with the **Send API**, merged through a reducer
- Pydantic structured output everywhere; retry + fallback model on malformed output
- **Every number comes from code, not the LLM** (counts, median/quartiles, disclosure rate, skill counts, confidence tags, hiring outlook). The LLM only extracts per-posting facts and writes prose
- Skills counted once per posting; variants merged (alias table + fuzzy match)
- Salary normalisation: hourly→annual, outlier trimming, optional live FX conversion; Adzuna-*predicted* pay is excluded by default so the disclosure rate stays honest
- **Voice + text**: speak or type the request, answer clarifying questions by voice, hear questions and the summary read aloud (OpenAI STT/TTS)
- **Settings sidebar**: every threshold with default + hover help, one-click reset
- Run history in Postgres, saved preferences (currency), an evidence table linking to every posting, charts, JSON/Markdown download

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # then paste OPENAI_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
docker compose up -d      # PostgreSQL (or point DATABASE_URL at your own Postgres)
```
Free Adzuna keys: https://developer.adzuna.com/

## Run
```bash
uvicorn backend:app --port 8000     # terminal 1
streamlit run app.py                # terminal 2
python make_samples.py              # optional: writes samples/ (one clear run, one ambiguous run)
```
`GET http://localhost:8000/health` shows whether the DB and keys were detected.

## Graph
```
START → intake → check_clarity ──(unclear)──► ask_user ⏸ interrupt() ──┐
                     ▲                                                  │
                     └──────────────────────────────────────────────────┘
                     │ (clear)
                     ▼
               plan_search ──(approval on)──► approve_plan ⏸ interrupt()
                     │                                │
                     ▼                                ▼
               fetch_postings (model tool-calls → Adzuna, dedupe) ◄──────── broaden (max 2 retries)
                     │ new postings                                              ▲ too few CONFIRMED relevant
                     ▼                                                           │
         analyse_batch × N (Send, parallel; only unseen postings) ──► check_enough (routing #2)
                                                                                 │ enough, or retries used up
                                                                                 ▼
                                                              compute_stats → write_brief → END
```
Routing #2 counts postings **confirmed relevant by the LLM review**, not just title matches, so a search that returns
many look-alike titles still triggers a broaden-and-retry. Retries only send *new* postings to the LLM.
![alt text](execution_graph_example.png)

The UI shows this graph for every run (**🗺️ Agent execution graph**): green = ran (×N for loops and parallel batches),
orange = paused waiting for you, dashed grey = branch not taken, plus a per-step timeline. The trace is recorded from
LangGraph's `stream(stream_mode="updates")` and stored with the run, so history runs show it too.
See `docs/execution_graph_example.png`.

### Guardrails on the brief
- Salary figures are shown only when at least `min_salary_n` relevant postings disclose pay.
- The LLM writes only the 2-3 sentence summary; every number in it is validated against the computed stats, and an
  invented number triggers a deterministic summary instead (noted in the run notes).
- Confidence tags, suggested title, hiring outlook and its one-line reason are all produced by code from the same thresholds.

## Known limitations
- Adzuna returns **truncated descriptions**, so skills come from snippets (skill confidence is capped at Medium by default).
- Hiring outlook is a **demand-side proxy** (volume + freshness); a jobs API has no supply-side data. Thresholds are in the sidebar.
- Adzuna has no remote filter, so work mode is advisory.
- "Open jobs in market" is an estimate: API match count × de-duplication ratio × relevance rate.
- Pay disclosure is low in some markets; the brief refuses a salary band below `min_salary_n` disclosed salaries.
- Voice quality depends on the browser mic and the OpenAI STT model.

> Never commit the assessment PDF or your `.env`. Both are in `.gitignore`.
