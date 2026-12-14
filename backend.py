"""
Talent Market Scout Agent -- monolithic backend (LangGraph + LangChain + FastAPI + PostgreSQL).

Sections
  1. Config & settings spec        (every tunable threshold, with a tooltip text for the UI)
  2. Pydantic schemas              (structured output: clarity, plan, extraction, brief)
  3. Jobs tool                     (@tool wrapping the Adzuna API, retries/backoff)
  4. Pure helpers                  (skill merging, salary normalisation, confidence, outlook)
  5. Graph state + nodes + graph   (typed state, interrupt()/Command(resume=...), Send API)
  6. Persistence                   (PostgresSaver checkpointer, run history, user prefs)
  7. FastAPI app                   (runs, resume, history, prefs, voice: /transcribe /speak)

Run:  uvicorn backend:app --reload --port 8000
"""
import difflib
import json
import logging
import operator
import os
import re
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Optional, TypedDict

import numpy as np
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

load_dotenv()
log = logging.getLogger("scout")
logging.basicConfig(level=logging.INFO)

# =============================================================================
# 1. CONFIG & SETTINGS SPEC
# =============================================================================
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
FALLBACK_MODEL = os.getenv("OPENAI_FALLBACK_MODEL", "gpt-4o")
STT_MODEL = os.getenv("OPENAI_STT_MODEL", "whisper-1")
TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "tts-1")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://scout:scout@localhost:5432/scout")

# Adzuna country code -> (name, local currency)
ADZUNA_COUNTRIES = {
    "at": ("Austria", "EUR"), "au": ("Australia", "AUD"), "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"), "ca": ("Canada", "CAD"), "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"), "es": ("Spain", "EUR"), "fr": ("France", "EUR"),
    "gb": ("United Kingdom", "GBP"), "in": ("India", "INR"), "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"), "nl": ("Netherlands", "EUR"), "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"), "sg": ("Singapore", "SGD"), "us": ("United States", "USD"),
    "za": ("South Africa", "ZAR"),
}


def _s(key, group, label, typ, default, help_, **kw):
    return dict(key=key, group=group, label=label, type=typ, default=default, help=help_, **kw)


G_HITL, G_SEARCH, G_ANALYSIS, G_CONF, G_OUTLOOK = (
    "Human-in-the-loop", "Search & fetching", "Analysis", "Confidence tags", "Hiring outlook")

SETTINGS_SPEC = [
    # ---- Human-in-the-loop
    _s("enable_clarify", G_HITL, "Ask clarifying questions", "bool", True,
       "If off, the agent never pauses. It picks the most common interpretation of an ambiguous request "
       "and records that as an assumption in the run notes."),
    _s("max_clarify_rounds", G_HITL, "Max clarification rounds", "int", 2,
       "How many times the agent may pause and ask. After this it proceeds with assumptions "
       "(this is how vague answers are handled).", min=1, max=3, step=1),
    _s("require_plan_approval", G_HITL, "Approve search plan (2nd pause)", "bool", False,
       "Pause after drafting the search plan so you can edit title variants, location and date range "
       "before any jobs are fetched."),
    # ---- Search
    _s("target_postings", G_SEARCH, "Target postings", "int", 150,
       "How many unique postings the fetch step tries to collect before stopping.", min=20, max=500, step=10),
    _s("min_postings", G_SEARCH, "Min relevant postings (retry trigger)", "int", 20,
       "If fewer postings than this are CONFIRMED relevant by the LLM review, the agent broadens the search "
       "(longer date range, title synonyms, then wider location) and fetches again.", min=1, max=200, step=1),
    _s("max_retries", G_SEARCH, "Max broaden-and-retry loops", "int", 2,
       "Upper bound on broaden/fetch cycles. The brief states clearly when retries were used up.",
       min=0, max=2, step=1),
    _s("max_days_old", G_SEARCH, "Posting age window (days)", "int", 30,
       "Only postings created within this many days are fetched. Broadening can extend it up to 180.",
       min=7, max=180, step=1),
    _s("max_api_calls", G_SEARCH, "Max Adzuna calls per fetch", "int", 8,
       "Hard budget of API calls per fetch pass (protects your free-tier rate limit).", min=1, max=20, step=1),
    _s("min_title_match", G_SEARCH, "Title match threshold", "float", 0.6,
       "Share of a title variant's words that must appear in a posting's title for it to count as relevant "
       "before LLM analysis. Higher = stricter.", min=0.0, max=1.0, step=0.05),
    # ---- Analysis
    _s("batch_size", G_ANALYSIS, "LLM batch size", "int", 40,
       "Postings per LLM extraction call. Batches run in parallel (LangGraph Send API) and are merged. "
       "Always batched, so >200 postings never overflow the context window.", min=10, max=100, step=5),
    _s("skill_merge_similarity", G_ANALYSIS, "Skill merge similarity", "float", 0.88,
       "Spelling variants whose similarity is at/above this are merged (e.g. 'Postgres' and 'PostgreSQL' "
       "are also merged by an alias table). Lower = more aggressive merging.", min=0.6, max=1.0, step=0.01),
    _s("top_n_skills", G_ANALYSIS, "Top skills to report", "int", 10, "Length of the skills list.",
       min=3, max=25, step=1),
    _s("top_n_employers", G_ANALYSIS, "Top employers to report", "int", 10, "Length of the employer list.",
       min=3, max=25, step=1),
    _s("hourly_cutoff", G_ANALYSIS, "Hourly-rate cutoff", "int", 200,
       "Salary values below this are treated as HOURLY and annualised x2080 hours.", min=10, max=2000, step=10),
    _s("salary_outlier_multiple", G_ANALYSIS, "Salary outlier multiple", "float", 4.0,
       "Salaries further than this multiple above/below the median are dropped as outliers/data errors.",
       min=1.5, max=10.0, step=0.5),
    _s("include_predicted_salary", G_ANALYSIS, "Count Adzuna-predicted salaries", "bool", False,
       "Adzuna sometimes ESTIMATES pay when the employer gave none. Off (default) = only employer-disclosed "
       "pay is used, so the disclosure rate stays honest."),
    _s("min_salary_n", G_ANALYSIS, "Min postings for a pay band", "int", 5,
       "Below this many disclosed salaries the brief refuses to give a salary band.", min=2, max=50, step=1),
    # ---- Confidence
    _s("high_min_n", G_CONF, "High confidence: min postings", "int", 30,
       "An insight backed by at least this many postings is tagged High.", min=5, max=200, step=1),
    _s("medium_min_n", G_CONF, "Medium confidence: min postings", "int", 10,
       "At least this many (but fewer than High) = Medium; fewer = Low.", min=2, max=100, step=1),
    _s("salary_spread_limit", G_CONF, "Salary spread limit (IQR/median)", "float", 0.8,
       "If the middle-50% pay range is wider than this fraction of the median, the pay insight is "
       "downgraded one level (mixed evidence).", min=0.2, max=2.0, step=0.05),
    _s("cap_skill_confidence", G_CONF, "Cap skills at Medium", "bool", True,
       "Adzuna returns truncated descriptions, so skills are read from snippets. When on, "
       "skill insights are never tagged High."),
    # ---- Outlook
    _s("competitive_volume", G_OUTLOOK, "'Competitive' volume", "int", 100,
       "Estimated open relevant postings at/above this => at least 'Competitive'. Below => 'Favourable'.",
       min=10, max=2000, step=10),
    _s("hard_volume", G_OUTLOOK, "'Hard to fill' volume", "int", 500,
       "Estimated open relevant postings at/above this (plus enough fresh postings) => 'Hard to fill'.",
       min=50, max=10000, step=50),
    _s("hard_fresh_share", G_OUTLOOK, "'Hard to fill' freshness share", "float", 0.5,
       "Share of postings that must be recent for 'Hard to fill' (fresh demand = active hiring pressure).",
       min=0.1, max=1.0, step=0.05),
    _s("fresh_days", G_OUTLOOK, "Fresh posting window (days)", "int", 14,
       "A posting this young or younger counts as fresh.", min=3, max=60, step=1),
]
DEFAULT_SETTINGS = {s["key"]: s["default"] for s in SETTINGS_SPEC}


def resolve_settings(over: Optional[dict] = None) -> dict:
    over = over or {}
    out = {}
    for s in SETTINGS_SPEC:
        v = over.get(s["key"], s["default"])
        try:
            if s["type"] == "bool":
                v = bool(v)
            elif s["type"] == "int":
                v = int(min(max(int(v), s["min"]), s["max"]))
            elif s["type"] == "float":
                v = float(min(max(float(v), s["min"]), s["max"]))
        except (TypeError, ValueError):
            v = s["default"]
        out[s["key"]] = v
    return out


# =============================================================================
# 2. SCHEMAS (structured output)
# =============================================================================
class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if role and location are specific enough to search a jobs API.")
    questions: list[str] = Field(default_factory=list, description="1-3 short targeted questions; empty if clear.")
    role: str = Field(default="", description="Resolved role title (use the user's answers if given).")
    location: str = Field(default="", description="Resolved location, empty if nationwide.")
    country: str = Field(default="", description="Adzuna 2-letter country code, or empty if unknown.")
    seniority: str = ""
    work_mode: str = ""
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made to resolve vagueness.")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-5 job title variants that a posting for this role may use.")
    where: str = Field(default="", description="Location string for the jobs API; empty for nationwide.")
    country: str = Field(default="", description="Adzuna 2-letter country code.")
    rationale: str = ""


class TitleVariants(BaseModel):
    variants: list[str] = Field(description="Up to 4 synonym titles for the same role.")


class PostingExtract(BaseModel):
    i: int = Field(description="Index of the posting exactly as given in the input.")
    relevant: bool = Field(description="True only if the posting is genuinely for the target role.")
    skills: list[str] = Field(default_factory=list,
                              description="Up to 12 hard skills/tools/technologies/certifications explicitly named "
                                          "in the text. Short canonical names. No soft skills.")
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"] = "unknown"


class BatchExtract(BaseModel):
    items: list[PostingExtract]


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_count: int = Field(description="Number of postings backing this finding.")


class SalaryBand(BaseModel):
    currency: str
    period: str = "year"
    low: float
    median: float
    high: float
    based_on_postings: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    top_skills: list[str] = Field(default_factory=list)


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    postings_relevant: int = 0
    retries_used: int = 0
    assumptions: list[str] = Field(default_factory=list)
    search_log: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    run_notes: RunNotes


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers, tags, outlook, outlook reason and title are all decided by code."""
    summary: str = Field(description="2-3 plain sentences using ONLY numbers present in the given facts.")


# =============================================================================
# LLM helpers
# =============================================================================
def make_llm(model: Optional[str] = None) -> ChatOpenAI:
    kw = {}
    if os.getenv("OPENAI_TEMPERATURE"):
        kw["temperature"] = float(os.environ["OPENAI_TEMPERATURE"])
    return ChatOpenAI(model=model or OPENAI_MODEL, timeout=90, max_retries=2, **kw)


def structured(schema):
    """Structured-output runnable with a fallback model if the primary returns malformed output."""
    primary = make_llm().with_structured_output(schema, method="function_calling")
    fallback = make_llm(FALLBACK_MODEL).with_structured_output(schema, method="function_calling")
    return primary.with_fallbacks([fallback])


# =============================================================================
# 3. JOBS TOOL (Adzuna)
# =============================================================================
def _clean_html(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()


def _norm_posting(x: dict) -> dict:
    created = x.get("created")
    days = None
    if created:
        try:
            dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
            days = max((datetime.now(timezone.utc) - dt).days, 0)
        except ValueError:
            pass
    return {
        "id": str(x.get("id")),
        "title": _clean_html(x.get("title", "")),
        "company": (x.get("company") or {}).get("display_name") or "Unknown",
        "location": (x.get("location") or {}).get("display_name", ""),
        "created": created,
        "days_old": days,
        "salary_min": x.get("salary_min"),
        "salary_max": x.get("salary_max"),
        "salary_predicted": str(x.get("salary_is_predicted", "0")) == "1",
        "description": _clean_html(x.get("description", "")),
        "url": x.get("redirect_url", ""),
        "contract_time": x.get("contract_time"),
        "category": (x.get("category") or {}).get("label", ""),
    }


@tool
def search_jobs(what: str, where: str = "", country: str = "us", page: int = 1,
                results_per_page: int = 50, max_days_old: int = 30) -> dict:
    """Search real, live job postings on Adzuna.

    Args:
        what: job title keywords, e.g. 'Data Analyst'.
        where: city / state / region, or empty string for nationwide.
        country: 2-letter Adzuna country code (in, us, gb, ca, au, de, fr, ...).
        page: 1-based page number (use higher pages to get more postings for the same query).
        results_per_page: 1-50.
        max_days_old: only postings created within this many days.

    Returns a dict: ok (bool), total (int, matching ads reported by the API), results (list), error (str|None).
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"ok": False, "total": 0, "results": [], "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY missing in .env"}
    country = (country or "us").lower()
    if country not in ADZUNA_COUNTRIES:
        return {"ok": False, "total": 0, "results": [], "error": f"Unsupported Adzuna country '{country}'"}
    params = {"app_id": app_id, "app_key": app_key, "what": what, "content-type": "application/json",
              "results_per_page": min(max(int(results_per_page), 1), 50), "max_days_old": int(max_days_old)}
    if where:
        params["where"] = where
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{max(int(page), 1)}"
    last_err = None
    for attempt in range(3):  # retry with exponential backoff on rate limits / 5xx / timeouts
        try:
            r = requests.get(url, params=params, timeout=20)
            if r.status_code == 429 or r.status_code >= 500:
                last_err = f"HTTP {r.status_code}"
                time.sleep(1.5 * 2 ** attempt)
                continue
            if r.status_code != 200:
                return {"ok": False, "total": 0, "results": [], "error": f"HTTP {r.status_code}: {r.text[:120]}"}
            data = r.json()
            return {"ok": True, "total": int(data.get("count", 0)),
                    "results": [_norm_posting(x) for x in data.get("results", [])], "error": None}
        except (requests.RequestException, ValueError) as e:
            last_err = str(e)[:150]
            time.sleep(1.5 * 2 ** attempt)
    return {"ok": False, "total": 0, "results": [], "error": last_err}


# =============================================================================
# 4. PURE HELPERS (deterministic: every number comes from here, not from the LLM)
# =============================================================================
_STOP = {"and", "of", "the", "a", "an", "for", "in", "at", "to", "with", "-", "&", "level"}
_LEVEL_SYN = {"intern": "intern", "internship": "intern", "trainee": "intern", "senior": "senior", "sr": "senior",
              "junior": "junior", "jr": "junior", "fresher": "junior", "graduate": "junior", "entry": "junior",
              "lead": "lead", "principal": "lead", "staff": "lead"}


def _tok(s: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9\+#\.]+", (s or "").lower()):
        w = w.strip(".")
        if w and w not in _STOP:
            out.append(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return out


def _split_title(s: str):
    toks = _tok(s)
    return ({t for t in toks if t not in _LEVEL_SYN}, {_LEVEL_SYN[t] for t in toks if t in _LEVEL_SYN})


def title_score(title: str, variants: list[str]) -> float:
    """Share of a variant's CORE words found in the title. If the variant names a level (intern/senior/...),
    the title must name the same level, so 'Data Science Intern' no longer matches 'Learning & Development Manager'."""
    tc, tl = _split_title(title)
    best = 0.0
    for v in variants:
        vc, vl = _split_title(v)
        if not vc or (vl and not (vl & tl)):
            continue
        best = max(best, len(vc & tc) / len(vc))
    return best


def _fingerprint(p: dict) -> str:
    return "|".join(re.sub(r"\W+", "", (p.get(k) or "").lower()) for k in ("title", "company", "location"))


_SENIORITY_WORDS = re.compile(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|associate|entry[- ]level|intern)\b", re.I)

# ---- skill canonicalisation
_ALIASES = {
    "PostgreSQL": ["postgres", "postgresql", "psql", "postgre sql"],
    "JavaScript": ["js", "javascript", "java script", "ecmascript"],
    "TypeScript": ["ts", "typescript"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["powerbi", "power bi", "microsoft power bi"],
    "Scikit-learn": ["sklearn", "scikit-learn", "scikit learn"],
    "Kubernetes": ["k8s", "kubernetes"],
    "Node.js": ["node", "nodejs", "node.js"],
    "Machine Learning": ["ml", "machine learning"],
    "MongoDB": ["mongo", "mongodb"],
    "AWS": ["aws", "amazon web services"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Azure": ["azure", "microsoft azure"],
    "C++": ["cpp", "c++"],
    "C#": ["csharp", "c#"],
    "React": ["react", "reactjs", "react.js"],
    "Vue.js": ["vue", "vuejs", "vue.js"],
    "CI/CD": ["cicd", "ci/cd", "ci cd"],
    "SQL": ["sql", "structured query language"],
    "MySQL": ["mysql", "my sql"],
}


def _skill_key(s: str) -> str:
    s = s.lower().replace("++", "pp").replace("#", "sharp")
    return re.sub(r"[^a-z0-9]", "", s)


_ALIAS_KEY, _DISPLAY = {}, {}
for _canon, _alts in _ALIASES.items():
    _ck = _skill_key(_canon)
    _DISPLAY[_ck] = _canon
    for _a in _alts + [_canon]:
        _ALIAS_KEY[_skill_key(_a)] = _ck


def aggregate_skills(per_posting: list[list[str]], similarity: float) -> list[dict]:
    """Count each skill ONCE per posting; merge alias + fuzzy spelling variants."""
    clusters: dict[str, dict] = {}
    for pi, skills in enumerate(per_posting):
        for raw in skills:
            raw = (raw or "").strip()
            k = _skill_key(raw)
            if not k:
                continue
            k = _ALIAS_KEY.get(k, k)
            key = k if k in clusters else next(
                (c for c in clusters if abs(len(c) - len(k)) <= 3 and len(k) >= 5
                 and difflib.SequenceMatcher(None, c, k).ratio() >= similarity), k)
            cl = clusters.setdefault(key, {"names": Counter(), "posts": set()})
            cl["names"][raw] += 1
            cl["posts"].add(pi)
    out = [{"skill": _DISPLAY.get(k, cl["names"].most_common(1)[0][0]), "count": len(cl["posts"])}
           for k, cl in clusters.items()]
    return sorted(out, key=lambda x: (-x["count"], x["skill"].lower()))


_FX: dict = {}


def fx_rate(src: str, dst: str) -> Optional[float]:
    if src == dst:
        return 1.0
    hit = _FX.get((src, dst))
    if hit and time.time() - hit[1] < 6 * 3600:
        return hit[0]
    try:
        r = requests.get(f"https://open.er-api.com/v6/latest/{src}", timeout=8)
        r.raise_for_status()
        rate = float(r.json()["rates"][dst])
        _FX[(src, dst)] = (rate, time.time())
        return rate
    except Exception as e:  # network/format failure -> caller keeps local currency and says so
        log.warning("FX lookup failed: %s", e)
        return None


def salary_mid_annual(p: dict, st: dict) -> Optional[float]:
    """Employer-disclosed pay -> single annual number (hourly values annualised). None if undisclosed."""
    if p.get("salary_predicted") and not st["include_predicted_salary"]:
        return None
    vals = [float(v) for v in (p.get("salary_min"), p.get("salary_max")) if v]
    if not vals:
        return None
    mid = sum(vals) / len(vals)
    return mid * 2080 if mid < st["hourly_cutoff"] else mid


def conf_level(n: int, st: dict, spread: Optional[float] = None, cap_medium: bool = False) -> str:
    lvl = 2 if n >= st["high_min_n"] else 1 if n >= st["medium_min_n"] else 0
    if spread is not None and spread > st["salary_spread_limit"]:
        lvl = max(lvl - 1, 0)
    if cap_medium:
        lvl = min(lvl, 1)
    return ["Low", "Medium", "High"][lvl]


def decide_outlook(volume: float, fresh_share: float, st: dict) -> str:
    """Transparent, demand-side rubric (no supply data is available from a jobs API)."""
    if volume >= st["hard_volume"] and fresh_share >= st["hard_fresh_share"]:
        return "Hard to fill"
    if volume >= st["competitive_volume"]:
        return "Competitive"
    return "Favourable"


# =============================================================================
# 5. GRAPH STATE, NODES, GRAPH
# =============================================================================
def _clean_title(t: str) -> str:
    t = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", t or "")
    t = re.split(r"\s[-–|@]\s|,", t)[0]
    return re.sub(r"\s+", " ", t).strip()


def outlook_reason(outlook: str, vol: float, fresh: float, st: dict, n_rel: int) -> str:
    """One-line reason generated from the SAME numbers/thresholds that decided the outlook."""
    if n_rel == 0:
        return "No usable postings, so demand could not be measured; defaulting to the middle category."
    if outlook == "Hard to fill":
        why = (f"~{vol:,.0f} estimated open postings (at or above the {st['hard_volume']:,} hard-to-fill level) "
               f"and {fresh:.0%} of ads are fresh (needs {st['hard_fresh_share']:.0%}).")
    elif outlook == "Competitive":
        if vol >= st["hard_volume"]:
            why = (f"~{vol:,.0f} estimated open postings is very high, but only {fresh:.0%} are fresh "
                   f"(hard-to-fill needs {st['hard_fresh_share']:.0%}), so demand is competitive rather than extreme.")
        else:
            why = (f"~{vol:,.0f} estimated open postings: at or above the {st['competitive_volume']:,} competitive "
                   f"level, below the {st['hard_volume']:,} hard-to-fill level.")
    else:
        why = f"Only ~{vol:,.0f} estimated open postings, below the {st['competitive_volume']:,} competitive level."
    if n_rel < st["min_postings"]:
        why += f" Small sample ({n_rel} postings): treat as directional."
    return why


def det_summary(req: dict, stats: dict) -> str:
    """Always-truthful fallback summary built only from computed stats."""
    sal, n_rel = stats["salary"], stats["relevant"]
    where = req["location"] or "the selected market"
    parts = [f"{n_rel} relevant postings were analysed for {req['role']} in {where} "
             f"(~{stats['est_volume']:,} estimated open; {stats['recency']['fresh_share']:.0%} posted in the last "
             f"{stats['recency']['fresh_days']} days)."]
    if sal.get("reliable"):
        parts.append(f"Median advertised pay is {sal['currency']} {sal['median']:,.0f} per year, based on "
                     f"{sal['n_used']} postings; only {sal['disclosure_rate']:.0%} of postings disclose pay.")
    else:
        parts.append(f"Pay is rarely disclosed ({sal['disclosure_rate']:.0%} of postings), so no reliable salary band "
                     "can be given.")
    if stats["skills"]:
        names = [x["skill"] for x in stats["skills"][:3]]
        parts.append("The most requested skills are " + ", ".join(names[:-1]) + (" and " if len(names) > 1 else "")
                     + names[-1] + ".")
    return " ".join(parts)


def _numeric_leaves(o):
    if isinstance(o, bool):
        return
    if isinstance(o, (int, float)):
        yield float(o)
    elif isinstance(o, dict):
        for v in o.values():
            yield from _numeric_leaves(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _numeric_leaves(v)


def numbers_ok(text: str, facts: dict) -> bool:
    """True only if every number in the LLM's prose appears in the facts we gave it (no invented figures)."""
    allowed = list(_numeric_leaves(facts))
    for m in re.findall(r"\d[\d,]*\.?\d*", text or ""):
        try:
            v = float(m.replace(",", "").rstrip("."))
        except ValueError:
            continue
        if not any(abs(v - a) <= max(0.5, abs(a) * 0.005) for a in allowed):
            return False
    return True


class AgentState(TypedDict, total=False):
    settings: dict                                   # resolved thresholds for this run
    user_id: str
    request: dict                                    # role, location, country, seniority, work_mode, currency, details
    qa: list                                         # [{question, answer}] collected at the pause
    questions: list                                  # pending clarifying questions (1-3)
    is_clear: bool                                   # routing flag #1
    clarify_rounds: int
    assumptions: list
    plan: dict                                       # title_variants, where, country, max_days_old, target_postings
    postings: list                                   # deduped, title-relevant postings
    query_totals: dict                               # API-reported match counts per query
    raw_fetched: int
    unique_fetched: int
    retry_count: int                                 # routing flag #2 (max 2)
    batch_results: Annotated[list, operator.add]     # merged from parallel Send workers
    stats: dict
    postings_view: list
    brief: dict
    markdown: str
    run_notes: Annotated[list, operator.add]


# ---- Node: intake
def intake(state: AgentState):
    req = {k: (v.strip() if isinstance(v, str) else v) for k, v in (state.get("request") or {}).items()}
    for k in ("role", "location", "country", "seniority", "work_mode", "currency", "details"):
        req.setdefault(k, "")
    prefs = db_get_prefs(state.get("user_id", "default"))
    notes = []
    if not req["currency"] and prefs.get("currency"):
        req["currency"] = prefs["currency"]
        notes.append(f"Currency '{req['currency']}' taken from saved preferences.")
    return {"request": req, "settings": resolve_settings(state.get("settings")), "qa": [], "questions": [],
            "clarify_rounds": 0, "assumptions": [], "retry_count": 0, "postings": [], "query_totals": {},
            "raw_fetched": 0, "unique_fetched": 0, "run_notes": notes}


# ---- Node: check_clarity  (routing decision #1 is made from `is_clear`)
CLARITY_SYS = """You triage hiring requests for a job-market analysis tool that queries a jobs API.
Decide if the ROLE and LOCATION are specific enough to produce one coherent market brief.
Ambiguity examples: 'Engineer' (software? civil? mechanical?), 'Manager' (of what?), 'Texas' is fine as a whole-state
search unless the user hints at a city, but a missing location is ambiguous.
Rules:
- Ask 1-3 SHORT questions, only about things that would change the search. Never ask about salary/skills.
- If clarifying_qa is provided, fold the answers into role/location/etc. and set is_clear=true unless still unusable.
- If an answer is vague ('any', 'not sure', 'whatever'), choose the most common interpretation, record it in
  assumptions, and set is_clear=true.
- country: infer the Adzuna 2-letter code from the location (e.g. Bangalore->in, Texas->us). Empty if unknown.
- Keep role as a clean job title. location empty means nationwide."""


def check_clarity(state: AgentState):
    st, req, qa = state["settings"], state["request"], state.get("qa", [])
    rounds = state.get("clarify_rounds", 0)
    force = (not st["enable_clarify"]) or rounds >= st["max_clarify_rounds"]
    try:
        res: ClarityCheck = structured(ClarityCheck).invoke([
            SystemMessage(CLARITY_SYS),
            HumanMessage(json.dumps({"request": req, "clarifying_qa": qa,
                                     "valid_country_codes": sorted(ADZUNA_COUNTRIES)}))])
    except Exception as e:
        log.warning("clarity check failed: %s", e)
        return {"is_clear": True, "questions": [],
                "run_notes": [f"Clarity check failed ({str(e)[:80]}); proceeded with the request as written."]}
    clear = bool(res.is_clear or not res.questions or force)
    new_req = {**req,
               "role": res.role or req["role"], "location": res.location if res.location or qa else req["location"],
               "country": (res.country or req["country"]).lower(),
               "seniority": res.seniority or req["seniority"], "work_mode": res.work_mode or req["work_mode"]}
    assumptions = list(dict.fromkeys(list(state.get("assumptions", [])) + res.assumptions))
    notes = []
    if force and not res.is_clear and res.questions:
        assumptions.append("Request stayed ambiguous; proceeded with the most common interpretation "
                           f"(role='{new_req['role']}', location='{new_req['location'] or 'nationwide'}').")
        notes.append("Clarification limit reached or disabled; continued with assumptions.")
    return {"request": new_req, "is_clear": clear, "questions": [] if clear else res.questions[:3],
            "assumptions": assumptions, "run_notes": notes}


def route_clarity(state: AgentState) -> str:
    return "plan_search" if state.get("is_clear") else "ask_user"


# ---- Node: ask_user  (HUMAN-IN-THE-LOOP pause #1)
def ask_user(state: AgentState):
    questions = state.get("questions", [])
    # interrupt() raises on first pass (graph pauses, checkpointed). On resume it RETURNS the user's answers.
    # Nothing with side-effects runs before it, so re-executing the node on resume is safe.
    answers = interrupt({"type": "clarify", "questions": questions, "round": state.get("clarify_rounds", 0) + 1})
    pairs = []
    if isinstance(answers, dict):
        pairs = [{"question": q, "answer": str(a)} for q, a in answers.items()]
    elif isinstance(answers, list):
        for i, a in enumerate(answers):
            if isinstance(a, dict):
                pairs.append({"question": a.get("question", questions[i] if i < len(questions) else ""),
                              "answer": str(a.get("answer", ""))})
            else:
                pairs.append({"question": questions[i] if i < len(questions) else "", "answer": str(a)})
    else:
        pairs = [{"question": " / ".join(questions), "answer": str(answers)}]
    return {"qa": list(state.get("qa", [])) + pairs, "clarify_rounds": state.get("clarify_rounds", 0) + 1,
            "questions": []}


# ---- Node: plan_search
PLAN_SYS = """Draft a job-search plan for a jobs API. Give 2-5 title_variants that real postings for this role use
(include the exact role first). Use the request's location as `where` (empty = nationwide) and an Adzuna country code."""


def plan_search(state: AgentState):
    st, req = state["settings"], state["request"]
    prefs = db_get_prefs(state.get("user_id", "default"))
    variants, where, country, why = [req["role"]], req["location"], req.get("country", ""), ""
    try:
        res: SearchPlan = structured(SearchPlan).invoke([
            SystemMessage(PLAN_SYS), HumanMessage(json.dumps({"request": req, "qa": state.get("qa", [])}))])
        variants = [v.strip() for v in res.title_variants if v.strip()][:5] or variants
        where = res.where if res.where or req["location"] == "" else where
        country, why = (res.country or country).lower(), res.rationale
    except Exception as e:
        log.warning("plan failed: %s", e)
    notes, assumptions = [], list(state.get("assumptions", []))
    if country not in ADZUNA_COUNTRIES:
        country = prefs.get("country") if prefs.get("country") in ADZUNA_COUNTRIES else "us"
        assumptions.append(f"Country could not be inferred; assumed '{country}'.")
    if req["work_mode"].lower() in ("remote", "hybrid"):
        assumptions.append("Adzuna has no remote filter; work mode is advisory and not applied to the search.")
    plan = {"title_variants": variants, "where": where, "country": country,
            "max_days_old": st["max_days_old"], "target_postings": st["target_postings"], "rationale": why}
    notes.append(f"Plan: titles={variants}, where='{where or 'nationwide'}', country={country}, "
                 f"last {plan['max_days_old']} days, target {plan['target_postings']}.")
    return {"plan": plan, "assumptions": assumptions, "run_notes": notes}


def route_plan(state: AgentState) -> str:
    return "approve_plan" if state["settings"]["require_plan_approval"] else "fetch_postings"


# ---- Node: approve_plan (HUMAN-IN-THE-LOOP pause #2, optional)
def approve_plan(state: AgentState):
    decision = interrupt({"type": "approve_plan", "plan": state["plan"]})
    plan = dict(state["plan"])
    note = "Search plan approved as drafted."
    if isinstance(decision, dict) and isinstance(decision.get("plan"), dict):
        edited = decision["plan"]
        variants = [str(v).strip() for v in edited.get("title_variants", []) if str(v).strip()]
        plan.update({"title_variants": variants or plan["title_variants"],
                     "where": str(edited.get("where", plan["where"])).strip(),
                     "max_days_old": int(edited.get("max_days_old", plan["max_days_old"])),
                     "target_postings": int(edited.get("target_postings", plan["target_postings"]))})
        if plan != state["plan"]:
            note = "Search plan edited by the user before fetching."
    return {"plan": plan, "run_notes": [note]}


# ---- Node: fetch_postings  (tool calling: the MODEL decides how to call the jobs tool)
FETCH_SYS = ("You are the data-gathering step of a job-market agent. Call the search_jobs tool to collect postings: "
             "one call per title variant in the plan, page 1, using the plan's where/country/max_days_old exactly. "
             "Do not write any prose.")


def _clean_call(c: dict, plan: dict) -> dict:
    return {"what": str(c.get("what") or plan["title_variants"][0]), "where": plan["where"],
            "country": plan["country"], "page": max(int(c.get("page") or 1), 1), "results_per_page": 50,
            "max_days_old": plan["max_days_old"]}


def fetch_postings(state: AgentState):
    st, plan = state["settings"], state["plan"]
    notes, calls = [], []
    try:
        ai = make_llm().bind_tools([search_jobs], tool_choice="required").invoke(
            [SystemMessage(FETCH_SYS), HumanMessage(json.dumps(plan))])
        calls = [tc["args"] for tc in ai.tool_calls if tc["name"] == "search_jobs"]
    except Exception as e:
        notes.append(f"Tool-calling step failed ({str(e)[:80]}); calling the jobs tool directly from the plan.")
    if not calls:
        calls = [{"what": v} for v in plan["title_variants"]]
    queue = deque(_clean_call(c, plan) for c in calls)

    collected = list(state.get("postings", []))
    seen_id = {p["id"] for p in collected}
    seen_fp = {_fingerprint(p) for p in collected}
    totals, raw, unique = dict(state.get("query_totals", {})), state.get("raw_fetched", 0), state.get("unique_fetched", 0)
    done, used, errors = set(), 0, 0
    scope = state.get("retry_count", 0)
    all_new = 0
    while queue and used < st["max_api_calls"] and all_new < plan["target_postings"]:  # target is PER PASS
        c = queue.popleft()
        key = (c["what"], c["where"], c["page"])
        if key in done:
            continue
        done.add(key)
        used += 1
        r = search_jobs.invoke(c)
        if not r["ok"]:
            errors += 1
            notes.append(f"Jobs API error for '{c['what']}' page {c['page']}: {r['error']}")
            continue
        totals[f"{c['what']}|{c['where']}"] = r["total"]
        raw += len(r["results"])
        for p in r["results"]:
            fp = _fingerprint(p)
            if p["id"] in seen_id or fp in seen_fp:
                continue
            seen_id.add(p["id"])
            seen_fp.add(fp)
            p["scope"] = scope
            p["nationwide"] = bool(state["request"].get("location")) and not plan["where"]
            p["title_score"] = round(title_score(p["title"], plan["title_variants"]), 2)
            collected.append(p)
            all_new += 1
        if len(r["results"]) >= c["results_per_page"] and c["page"] < 10:
            queue.append({**c, "page": c["page"] + 1})
    unique += all_new
    relevant = [p for p in collected if title_score(p["title"], plan["title_variants"]) >= st["min_title_match"]]
    notes.append(f"Fetch pass {scope + 1}: {used} API call(s), {all_new} new unique postings, "
                 f"{len(relevant)}/{len(collected)} title-relevant so far" + (f", {errors} call error(s)." if errors else "."))
    return {"postings": relevant, "query_totals": totals, "raw_fetched": raw, "unique_fetched": unique,
            "run_notes": notes}


# ---- fan-out: only postings NOT yet analysed go to parallel LLM batches (Send API); otherwise straight to the gate
def route_after_fetch(state: AgentState):
    st = state["settings"]
    done_ids = {r["id"] for r in state.get("batch_results", [])}
    todo = [p for p in state["postings"] if p["id"] not in done_ids]
    if not todo:
        return "check_enough"
    role, bs, sends = state["request"]["role"], st["batch_size"], []
    for start in range(0, len(todo), bs):
        chunk = todo[start:start + bs]
        items = [{"i": k, "title": p["title"], "company": p["company"], "text": p["description"][:700]}
                 for k, p in enumerate(chunk)]
        sends.append(Send("analyse_batch", {"role": role, "items": items, "ids": [p["id"] for p in chunk]}))
    return sends


def _confirmed_relevant(state: AgentState) -> int:
    ex = {r["id"]: r for r in state.get("batch_results", [])}
    return sum(1 for p in state.get("postings", []) if ex.get(p["id"], {}).get("relevant", True))


# ---- Node: check_enough -- routing decision #2 counts postings CONFIRMED relevant by the LLM, not just title matches
def check_enough(state: AgentState):
    st, n_rel = state["settings"], _confirmed_relevant(state)
    return {"run_notes": [f"Relevance gate: {n_rel} confirmed relevant of {len(state.get('postings', []))} "
                          f"title-matched (need {st['min_postings']}); retries used "
                          f"{state.get('retry_count', 0)}/{st['max_retries']}."]}


def route_gate(state: AgentState) -> str:
    st = state["settings"]
    if _confirmed_relevant(state) < st["min_postings"] and state.get("retry_count", 0) < st["max_retries"]:
        return "broaden"
    return "compute_stats"


# ---- Node: broaden
def broaden(state: AgentState):
    rc = state.get("retry_count", 0) + 1
    plan = dict(state["plan"])
    notes = []
    if rc == 1:
        stripped = [_SENIORITY_WORDS.sub("", v).strip() for v in plan["title_variants"]]
        extra = []
        try:
            extra = structured(TitleVariants).invoke([
                SystemMessage("Give up to 4 synonym job titles for the same role, as used in job ads."),
                HumanMessage(state["request"]["role"])]).variants
        except Exception as e:
            log.warning("synonym expansion failed: %s", e)
        plan["title_variants"] = list(dict.fromkeys([v for v in plan["title_variants"] + stripped + extra if v]))[:8]
        plan["max_days_old"] = min(plan["max_days_old"] * 2, 180)
        notes.append(f"Too few postings -> broadening (retry 1): +title synonyms, window {plan['max_days_old']} days.")
    else:
        if plan["where"]:
            notes.append(f"Still too few -> broadening (retry {rc}): location '{plan['where']}' widened to nationwide.")
            plan["where"] = ""
        else:
            notes.append(f"Still too few -> broadening (retry {rc}): window extended further.")
        plan["max_days_old"] = min(plan["max_days_old"] * 2, 180)
    return {"plan": plan, "retry_count": rc, "run_notes": notes}


# ---- Node: analyse_batch (runs in PARALLEL per batch via Send)
EXTRACT_SYS = """You review job postings for a target role and extract structured facts. For EACH posting return:
- relevant: True if a candidate for the target role would plausibly apply AND the level matches (e.g. an intern search
  keeps internships, drops full-time senior jobs). Adjacent specialisations count (e.g. 'Machine Learning Intern' for a
  'Data Science Intern' search). False for a different function (sales, marketing, HR, finance, support) or wrong level.
- skills: hard skills/tools/technologies/certifications explicitly present in the text; short canonical names such as
  'PostgreSQL', 'Power BI'; max 12; never invent skills; no soft skills.
- seniority: intern/junior/mid/senior/lead/unknown.
Descriptions are truncated snippets: only use what is visible. Return one item per input posting, echoing `i`."""


def analyse_batch(payload: dict):
    ids = payload["ids"]
    try:
        res: BatchExtract = structured(BatchExtract).invoke([
            SystemMessage(EXTRACT_SYS),
            HumanMessage(json.dumps({"target_role": payload["role"], "postings": payload["items"]}))])
        seen, out = set(), []
        for x in res.items:
            if 0 <= x.i < len(ids) and ids[x.i] not in seen:
                seen.add(ids[x.i])
                out.append({"id": ids[x.i], "relevant": x.relevant, "skills": x.skills[:12], "seniority": x.seniority})
        return {"batch_results": out}
    except Exception as e:  # degrade gracefully: those postings stay "unanalysed"
        return {"batch_results": [], "run_notes": [
            f"A batch of {len(ids)} postings failed LLM extraction ({str(e)[:80]}); they are counted by title match "
            "only, with no skills from them."]}


# ---- Node: compute_stats (pure Python: demand, pay, skills)
def compute_stats(state: AgentState):
    st, postings, plan, req = state["settings"], state.get("postings", []), state["plan"], state["request"]
    notes = []
    ex = {r["id"]: r for r in state.get("batch_results", [])}
    local_cur = ADZUNA_COUNTRIES[plan["country"]][1]
    cur = (req.get("currency") or local_cur).upper()
    rate = 1.0
    if cur != local_cur:
        rate = fx_rate(local_cur, cur)
        if rate is None:
            notes.append(f"Currency conversion {local_cur}->{cur} unavailable; reporting in {local_cur}.")
            cur, rate = local_cur, 1.0
        else:
            notes.append(f"Salaries converted {local_cur}->{cur} at {rate:.4f} (open.er-api.com, cached).")

    rows = []
    for p in postings:
        e = ex.get(p["id"])
        sal = salary_mid_annual(p, st)
        rows.append({"id": p["id"], "title": p["title"], "company": p["company"], "location": p["location"],
                     "days_old": p.get("days_old"), "salary_annual": round(sal * rate) if sal else None,
                     "skills": e["skills"] if e else [], "seniority": e["seniority"] if e else "unknown",
                     "relevant": e["relevant"] if e else True, "analysed": bool(e), "url": p["url"],
                     "scope": p.get("scope", 0), "nationwide": p.get("nationwide", False)})
    rel = [r for r in rows if r["relevant"]]
    n_rel, n_an = len(rel), sum(1 for r in rows if r["analysed"])

    # --- demand & volume
    ages = [r["days_old"] for r in rel if r["days_old"] is not None]
    fresh_share = (sum(1 for a in ages if a <= st["fresh_days"]) / len(ages)) if ages else 0.0
    emp = Counter(r["company"] for r in rel if r["company"] != "Unknown")
    groups: dict = {}
    for r in rel:  # titles grouped case-insensitively, shown in their original casing ("AI/ML" stays "AI/ML")
        c = _clean_title(r["title"])
        if c:
            groups.setdefault(c.lower(), Counter())[c] += 1
    top_titles = sorted(((g.most_common(1)[0][0], sum(g.values())) for g in groups.values()),
                        key=lambda x: -x[1])[:5]
    uniq, raw = max(state.get("unique_fetched", 0), 1), max(state.get("raw_fetched", 0), 1)
    api_matches = sum(state.get("query_totals", {}).values()) * min(uniq / raw, 1.0)
    rel_rate = n_rel / uniq
    est_volume = round(api_matches * min(rel_rate, 1.0))

    # --- compensation (only postings CONFIRMED relevant)
    disclosed = [r["salary_annual"] for r in rel if r["salary_annual"]]
    salary = {"currency": cur, "n_disclosed": len(disclosed), "reliable": False,
              "disclosure_rate": (len(disclosed) / n_rel) if n_rel else 0.0, "outliers_dropped": 0}
    if disclosed:
        med0 = float(np.median(disclosed))
        m = st["salary_outlier_multiple"]
        kept = [v for v in disclosed if med0 / m <= v <= med0 * m]
        salary["outliers_dropped"] = len(disclosed) - len(kept)
        if kept:
            p25, med, p75 = (float(x) for x in np.percentile(kept, [25, 50, 75]))
            salary.update({"n_used": len(kept), "median": med, "p25": p25, "p75": p75,
                           "min": float(min(kept)), "max": float(max(kept)),
                           "spread": (p75 - p25) / med if med else None,
                           "reliable": len(kept) >= st["min_salary_n"]})

    # --- skills (once per posting, variants merged)
    skills = aggregate_skills([r["skills"] for r in rel if r["analysed"]], st["skill_merge_similarity"])
    skill_base = sum(1 for r in rel if r["analysed"])
    skills = [{**s, "share": s["count"] / skill_base} for s in skills[:st["top_n_skills"]]] if skill_base else []

    stats = {"fetched_unique": uniq, "title_relevant": len(postings), "analysed": n_an, "relevant": n_rel,
             "api_matches_est": round(api_matches), "relevance_rate": round(rel_rate, 2), "est_volume": est_volume,
             "recency": {"median_days_old": float(np.median(ages)) if ages else None, "fresh_share": fresh_share,
                         "fresh_days": st["fresh_days"]},
             "employers": [{"name": k, "count": v} for k, v in emp.most_common(st["top_n_employers"])],
             "distinct_employers": len(emp), "salary": salary, "skills": skills, "skill_base": skill_base,
             "top_titles": top_titles,
             "seniority_mix": dict(Counter(r["seniority"] for r in rel if r["analysed"])),
             "nationwide_relevant": sum(1 for r in rel if r["nationwide"])}
    if n_rel < st["min_postings"]:
        notes.append(f"Only {n_rel} confirmed-relevant postings after {state.get('retry_count', 0)} retries "
                     f"(minimum wanted {st['min_postings']}); results are directional.")
    return {"stats": stats, "postings_view": rows, "run_notes": notes}


# ---- Node: write_brief (code owns every number, tag, title, outlook and outlook reason; LLM writes ONLY the summary)
BRIEF_SYS = """You write the 2-3 sentence summary of a talent-market brief for a customer-success manager.
Use ONLY numbers that appear in `facts`, written exactly as given. If facts.pay is not an object, say pay is rarely
disclosed and state NO salary figure. Do not give advice, do not mention the hiring outlook, do not invent anything."""


def _fmt(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


def _llm_facts(req: dict, stats: dict, outlook: str, st: dict) -> dict:
    sal = stats["salary"]
    facts = {"role": req["role"], "location": req["location"] or "nationwide",
             "relevant_postings_analysed": stats["relevant"], "estimated_open_postings": stats["est_volume"],
             "posted_recently": {"within_days": st["fresh_days"], "percent": round(stats["recency"]["fresh_share"] * 100)},
             "pay_disclosed_percent": round(sal["disclosure_rate"] * 100),
             "top_skills": [{"skill": x["skill"], "percent": round(x["share"] * 100)} for x in stats["skills"][:5]],
             "top_employers": [{"name": e["name"], "postings": e["count"]} for e in stats["employers"][:3]],
             "distinct_employers": stats["distinct_employers"]}
    facts["pay"] = ({"currency": sal["currency"], "median_per_year": round(sal["median"]),
                     "middle_50_percent_low": round(sal["p25"]), "middle_50_percent_high": round(sal["p75"]),
                     "based_on_postings": sal["n_used"]} if sal.get("reliable")
                    else "too few disclosed salaries")
    return facts


def write_brief(state: AgentState):
    st, stats, req = state["settings"], state["stats"], state["request"]
    sal, n_rel, fresh = stats["salary"], stats["relevant"], stats["recency"]["fresh_share"]
    outlook = decide_outlook(stats["est_volume"], fresh, st) if n_rel >= 1 else "Competitive"
    notes = []

    # ---- deterministic, fully traceable insights
    insights: list[Insight] = []
    if n_rel:
        insights.append(Insight(
            finding=f"{n_rel} relevant postings analysed (~{stats['est_volume']:,} estimated open in the market, "
                    f"{stats['api_matches_est']:,} API matches before relevance filtering); {fresh:.0%} posted in the "
                    f"last {st['fresh_days']} days.",
            confidence=conf_level(n_rel, st), postings_count=n_rel))
        if sal.get("reliable"):
            insights.append(Insight(
                finding=f"Median pay {_fmt(sal['median'], sal['currency'])}/year (middle 50%: "
                        f"{_fmt(sal['p25'], sal['currency'])}–{_fmt(sal['p75'], sal['currency'])}); only "
                        f"{sal['disclosure_rate']:.0%} of postings disclose pay"
                        + (f"; {sal['outliers_dropped']} outlier(s) dropped." if sal["outliers_dropped"] else "."),
                confidence=conf_level(sal["n_used"], st, spread=sal.get("spread")), postings_count=sal["n_used"]))
        else:
            insights.append(Insight(
                finding=f"Only {sal['n_disclosed']} of {n_rel} postings disclose pay ({sal['disclosure_rate']:.0%}); "
                        f"fewer than the {st['min_salary_n']} needed for a reliable salary band.",
                confidence="Low", postings_count=sal["n_disclosed"]))
        if stats["skills"]:
            top = ", ".join(f"{x['skill']} ({x['share']:.0%})" for x in stats["skills"][:5])
            insights.append(Insight(
                finding=f"Most requested skills (counted once per posting): {top}.",
                confidence=conf_level(stats["skill_base"], st, cap_medium=st["cap_skill_confidence"]),
                postings_count=stats["skill_base"]))
        if stats["employers"]:
            top = ", ".join(f"{e['name']} ({e['count']})" for e in stats["employers"][:5])
            insights.append(Insight(
                finding=f"Top hiring employers: {top}; {stats['distinct_employers']} distinct employers.",
                confidence=conf_level(n_rel, st), postings_count=n_rel))
        if stats["top_titles"]:
            top = ", ".join(f"{t} ({c})" for t, c in stats["top_titles"][:4])
            insights.append(Insight(finding=f"Job titles in use: {top}.", confidence=conf_level(n_rel, st),
                                    postings_count=n_rel))
    else:
        insights.append(Insight(finding="No relevant postings were found for this request.", confidence="Low",
                                postings_count=0))
    if state.get("retry_count", 0):
        insights.append(Insight(
            finding=f"The search was broadened {state['retry_count']}x to find enough postings; treat results as directional.",
            confidence="Low", postings_count=n_rel))

    if stats.get("nationwide_relevant"):
        k = stats["nationwide_relevant"]
        insights.append(Insight(
            finding=f"{k} of the {n_rel} relevant postings come from the nationwide fallback search, not "
                    f"{req['location']}; treat location-specific conclusions as directional.",
            confidence="Low", postings_count=k))

    # ---- LLM summary, accepted only if every number in it exists in the facts
    summary = None
    if n_rel:
        facts = _llm_facts(req, stats, outlook, st)
        try:
            draft: BriefDraft = structured(BriefDraft).invoke([
                SystemMessage(BRIEF_SYS), HumanMessage(json.dumps({"facts": facts}))])
            if numbers_ok(draft.summary, facts):
                summary = draft.summary.strip()
            else:
                notes.append("LLM summary contained a number not present in the computed stats; replaced by a "
                             "deterministic summary.")
        except Exception as e:
            notes.append(f"Summary drafting by LLM failed ({str(e)[:80]}); used a deterministic summary.")
    summary = summary or det_summary(req, stats)

    tt = stats["top_titles"]
    title = tt[0][0] if tt and tt[0][1] >= 2 else req["role"]
    reason = outlook_reason(outlook, stats["est_volume"], fresh, st, n_rel)

    band = None
    if sal.get("reliable"):
        band = SalaryBand(currency=sal["currency"], low=round(sal["p25"]), median=round(sal["median"]),
                          high=round(sal["p75"]), based_on_postings=sal["n_used"])
    qa = [QA(**x) for x in state.get("qa", [])]
    all_notes = list(state.get("run_notes", [])) + notes
    brief = MarketBrief(
        role=req["role"], location=req["location"] or "nationwide", summary=summary, insights=insights,
        recommendations=Recommendations(suggested_title=title, salary_band=band,
                                        top_skills=[x["skill"] for x in stats["skills"][:8]]),
        hiring_outlook=outlook, outlook_reason=reason,
        run_notes=RunNotes(questions_and_answers=qa, postings_fetched=stats["fetched_unique"],
                           postings_analysed=stats["analysed"], postings_relevant=n_rel,
                           retries_used=state.get("retry_count", 0), assumptions=state.get("assumptions", []),
                           search_log=all_notes))
    return {"brief": brief.model_dump(), "markdown": brief_to_md(brief), "run_notes": notes}


def brief_to_md(b: MarketBrief) -> str:
    L = [f"# Talent Market Brief: {b.role} — {b.location}", "", "## Summary", b.summary, "",
         f"## Hiring outlook: **{b.hiring_outlook}**", b.outlook_reason, "", "## Insights", "",
         "| Finding | Confidence | Postings |", "|---|---|---|"]
    L += [f"| {i.finding} | {i.confidence} | {i.postings_count} |" for i in b.insights]
    r = b.recommendations
    L += ["", "## Recommendations", f"- **Suggested job title:** {r.suggested_title}"]
    if r.salary_band:
        s = r.salary_band
        L.append(f"- **Salary band:** {s.currency} {s.low:,.0f} – {s.high:,.0f} per {s.period} "
                 f"(median {s.median:,.0f}; {s.based_on_postings} postings)")
    else:
        L.append("- **Salary band:** not enough disclosed salaries to recommend one")
    L.append(f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}")
    n = b.run_notes
    L += ["", "## Run notes", f"- Postings fetched (unique): {n.postings_fetched}; analysed: {n.postings_analysed}; "
          f"relevant: {n.postings_relevant}; retries used: {n.retries_used}"]
    if n.questions_and_answers:
        L.append("- Clarifying questions asked:")
        L += [f"  - **Q:** {q.question} — **A:** {q.answer}" for q in n.questions_and_answers]
    if n.assumptions:
        L.append("- Assumptions:")
        L += [f"  - {a}" for a in n.assumptions]
    if n.search_log:
        L.append("- Search log:")
        L += [f"  - {a}" for a in n.search_log]
    return "\n".join(L)


# ---- build the graph
def build_graph(checkpointer):
    g = StateGraph(AgentState)
    for name, fn in [("intake", intake), ("check_clarity", check_clarity), ("ask_user", ask_user),
                     ("plan_search", plan_search), ("approve_plan", approve_plan),
                     ("fetch_postings", fetch_postings), ("broaden", broaden), ("analyse_batch", analyse_batch),
                     ("check_enough", check_enough),
                     ("compute_stats", compute_stats), ("write_brief", write_brief)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", route_clarity, {"ask_user": "ask_user", "plan_search": "plan_search"})
    g.add_edge("ask_user", "check_clarity")
    g.add_conditional_edges("plan_search", route_plan,
                            {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"})
    g.add_edge("approve_plan", "fetch_postings")
    g.add_conditional_edges("fetch_postings", route_after_fetch)  # -> "check_enough" | [Send(analyse_batch), ...]
    g.add_edge("analyse_batch", "check_enough")                  # fan-in: runs once all batches finish
    g.add_conditional_edges("check_enough", route_gate, {"broaden": "broaden", "compute_stats": "compute_stats"})
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer)


# =============================================================================
# 6. PERSISTENCE (PostgreSQL; falls back to memory if the DB is unreachable)
# =============================================================================
class Runtime:
    graph = None
    pool = None
    db_ok = False
    mem_runs: dict = {}
    traces: dict = {}
    mem_prefs: dict = {}


R = Runtime()
DDL = [
    """CREATE TABLE IF NOT EXISTS runs (
         thread_id TEXT PRIMARY KEY, created_at TIMESTAMPTZ DEFAULT now(), updated_at TIMESTAMPTZ DEFAULT now(),
         title TEXT, status TEXT, request JSONB, settings JSONB, brief JSONB, markdown TEXT, stats JSONB,
         postings JSONB, qa JSONB, elapsed_s REAL, trace JSONB)""",
    "CREATE TABLE IF NOT EXISTS user_prefs (user_id TEXT PRIMARY KEY, prefs JSONB)",
    "ALTER TABLE runs ADD COLUMN IF NOT EXISTS trace JSONB",
]


def init_runtime():
    saver = None
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
        pool = ConnectionPool(DATABASE_URL, min_size=1, max_size=10, open=True, timeout=5,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        pool.wait(timeout=5)
        saver = PostgresSaver(pool)
        saver.setup()
        with pool.connection() as c:
            for stmt in DDL:
                c.execute(stmt)
        R.pool, R.db_ok = pool, True
        log.info("PostgreSQL connected: checkpointer + run history enabled")
    except Exception as e:
        log.warning("PostgreSQL unavailable (%s) -> falling back to in-memory persistence", str(e)[:120])
        saver = MemorySaver()
    R.graph = build_graph(saver)


def db_get_prefs(user_id: str) -> dict:
    if R.db_ok:
        with R.pool.connection() as c:
            row = c.execute("SELECT prefs FROM user_prefs WHERE user_id=%s", (user_id,)).fetchone()
            return row["prefs"] if row else {}
    return R.mem_prefs.get(user_id, {})


def db_set_prefs(user_id: str, prefs: dict):
    merged = {**db_get_prefs(user_id), **{k: v for k, v in prefs.items() if v}}
    if R.db_ok:
        from psycopg.types.json import Jsonb
        with R.pool.connection() as c:
            c.execute("INSERT INTO user_prefs(user_id,prefs) VALUES(%s,%s) "
                      "ON CONFLICT(user_id) DO UPDATE SET prefs=EXCLUDED.prefs", (user_id, Jsonb(merged)))
    else:
        R.mem_prefs[user_id] = merged


def db_save_run(tid: str, status: str, values: dict, elapsed: float, trace: Optional[list] = None):
    req = values.get("request", {})
    title = f"{req.get('role', '?')} — {req.get('location') or 'nationwide'}"
    rec = dict(title=title, status=status, request=req, settings=values.get("settings"), brief=values.get("brief"),
               markdown=values.get("markdown"), stats=values.get("stats"), postings=values.get("postings_view"),
               qa=values.get("qa"), elapsed_s=elapsed, trace=trace or [])
    if R.db_ok:
        from psycopg.types.json import Jsonb
        with R.pool.connection() as c:
            c.execute(
                """INSERT INTO runs(thread_id,title,status,request,settings,brief,markdown,stats,postings,qa,elapsed_s,trace)
                   VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT(thread_id) DO UPDATE SET title=EXCLUDED.title,status=EXCLUDED.status,
                   request=EXCLUDED.request,settings=EXCLUDED.settings,brief=EXCLUDED.brief,markdown=EXCLUDED.markdown,
                   stats=EXCLUDED.stats,postings=EXCLUDED.postings,qa=EXCLUDED.qa,trace=EXCLUDED.trace,
                   elapsed_s=COALESCE(runs.elapsed_s,0)+EXCLUDED.elapsed_s,updated_at=now()""",
                (tid, title, status, Jsonb(rec["request"]), Jsonb(rec["settings"]), Jsonb(rec["brief"]),
                 rec["markdown"], Jsonb(rec["stats"]), Jsonb(rec["postings"]), Jsonb(rec["qa"]), elapsed,
                 Jsonb(rec["trace"])))
    else:
        old = R.mem_runs.get(tid, {})
        R.mem_runs[tid] = {**rec, "thread_id": tid, "created_at": old.get("created_at", datetime.now(timezone.utc)),
                           "elapsed_s": (old.get("elapsed_s") or 0) + elapsed}


def db_list_runs() -> list:
    if R.db_ok:
        with R.pool.connection() as c:
            return c.execute("SELECT thread_id,title,status,created_at,elapsed_s FROM runs "
                             "ORDER BY created_at DESC LIMIT 50").fetchall()
    return sorted([{k: v[k] for k in ("thread_id", "title", "status", "created_at", "elapsed_s")}
                   for v in R.mem_runs.values()], key=lambda x: x["created_at"], reverse=True)


def db_get_run(tid: str) -> Optional[dict]:
    if R.db_ok:
        with R.pool.connection() as c:
            return c.execute("SELECT * FROM runs WHERE thread_id=%s", (tid,)).fetchone()
    return R.mem_runs.get(tid)


# =============================================================================
# 7. FASTAPI APP
# =============================================================================
app = FastAPI(title="Talent Market Scout Agent", version="1.0")


@app.on_event("startup")
def _startup():
    init_runtime()


class RunIn(BaseModel):
    request: dict
    settings: dict = Field(default_factory=dict)
    user_id: str = "default"


class ResumeIn(BaseModel):
    resume: Any


class TextIn(BaseModel):
    text: str


class SpeakIn(BaseModel):
    text: str
    voice: str = "alloy"


GRAPH_SPEC = {
    "nodes": [
        {"id": "intake", "label": "intake", "kind": "code"},
        {"id": "check_clarity", "label": "check_clarity", "kind": "LLM · routing #1"},
        {"id": "ask_user", "label": "ask_user", "kind": "human pause"},
        {"id": "plan_search", "label": "plan_search", "kind": "LLM"},
        {"id": "approve_plan", "label": "approve_plan", "kind": "human pause (optional)"},
        {"id": "fetch_postings", "label": "fetch_postings", "kind": "LLM tool calls → Adzuna"},
        {"id": "analyse_batch", "label": "analyse_batch", "kind": "LLM, parallel (Send)"},
        {"id": "check_enough", "label": "check_enough", "kind": "gate · routing #2"},
        {"id": "broaden", "label": "broaden", "kind": "LLM + code"},
        {"id": "compute_stats", "label": "compute_stats", "kind": "pure Python"},
        {"id": "write_brief", "label": "write_brief", "kind": "code + LLM"},
    ],
    "edges": [
        {"from": "START", "to": "intake"}, {"from": "intake", "to": "check_clarity"},
        {"from": "check_clarity", "to": "ask_user", "label": "unclear"},
        {"from": "check_clarity", "to": "plan_search", "label": "clear"},
        {"from": "ask_user", "to": "check_clarity", "label": "answers"},
        {"from": "plan_search", "to": "approve_plan", "label": "approval on"},
        {"from": "plan_search", "to": "fetch_postings", "label": "approval off"},
        {"from": "approve_plan", "to": "fetch_postings"},
        {"from": "fetch_postings", "to": "analyse_batch", "label": "new postings"},
        {"from": "fetch_postings", "to": "check_enough", "label": "nothing new"},
        {"from": "analyse_batch", "to": "check_enough"},
        {"from": "check_enough", "to": "broaden", "label": "too few"},
        {"from": "broaden", "to": "fetch_postings", "label": "retry"},
        {"from": "check_enough", "to": "compute_stats", "label": "enough / retries used"},
        {"from": "compute_stats", "to": "write_brief"}, {"from": "write_brief", "to": "END"},
    ],
}


def _require_keys():
    missing = [k for k in ("OPENAI_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY") if not os.getenv(k)]
    if missing:
        raise HTTPException(503, f"Missing in .env: {', '.join(missing)}. Restart the backend after editing .env.")


def _describe(node: str, upd: Optional[dict]) -> str:
    upd = upd or {}
    notes = upd.get("run_notes") or []
    if node == "check_clarity":
        return "request is clear" if upd.get("is_clear") else f"ambiguous: {len(upd.get('questions', []))} question(s)"
    if node == "analyse_batch":
        return f"{len(upd.get('batch_results', []))} postings reviewed by the LLM"
    if node in ("plan_search", "fetch_postings", "check_enough", "broaden", "approve_plan") and notes:
        return notes[-1]
    return {"intake": "request normalised, settings resolved", "ask_user": "answers received",
            "compute_stats": "demand, pay and skills computed in code",
            "write_brief": "brief assembled"}.get(node, "")


def _trace_get(tid: str) -> list:
    if tid not in R.traces:
        row = db_get_run(tid) if (R.db_ok or R.mem_runs) else None
        R.traces[tid] = list((row or {}).get("trace") or [])
    return R.traces[tid]


def _drive(tid: str, payload) -> dict:
    """Run/resume the graph until it finishes or pauses at an interrupt(); record every step in a trace."""
    cfg = {"configurable": {"thread_id": tid}}
    trace = _trace_get(tid)
    trace[:] = [e for e in trace if e["status"] == "done"]  # a resume replaces the old 'paused' marker
    t0 = t_prev = time.time()
    try:
        for chunk in R.graph.stream(payload, cfg, stream_mode="updates"):
            now = time.time()
            for node, upd in chunk.items():
                if node == "__interrupt__":
                    continue
                trace.append({"node": node, "status": "done", "dur_s": round(now - t_prev, 2),
                              "detail": _describe(node, upd)})
            t_prev = now
    except Exception as e:
        log.exception("graph failed")
        trace.append({"node": "error", "status": "error", "dur_s": 0, "detail": str(e)[:200]})
        for i, ev in enumerate(trace, 1):
            ev["seq"] = i
        snap = R.graph.get_state(cfg)
        db_save_run(tid, "error", snap.values or {}, time.time() - t0, trace)
        raise HTTPException(500, f"Agent run failed: {str(e)[:300]}")
    snap = R.graph.get_state(cfg)
    values, elapsed = snap.values, time.time() - t0
    pending = None
    for task in snap.tasks:
        if task.interrupts:
            pending = task.interrupts[0].value
            break
    if pending is not None:
        trace.append({"node": snap.next[0] if snap.next else "ask_user", "status": "paused", "dur_s": 0,
                      "detail": f"waiting for the user ({pending.get('type')})"})
    for i, ev in enumerate(trace, 1):
        ev["seq"] = i
    if pending is not None:
        db_save_run(tid, "waiting_for_user", values, elapsed, trace)
        return {"thread_id": tid, "status": "interrupted", "interrupt": pending, "trace": trace,
                "progress": values.get("run_notes", [])}
    db_save_run(tid, "done", values, elapsed, trace)
    return {"thread_id": tid, "status": "done", "brief": values.get("brief"), "markdown": values.get("markdown"),
            "stats": values.get("stats"), "postings": values.get("postings_view"), "request": values.get("request"),
            "qa": values.get("qa"), "trace": trace, "elapsed_s": round(elapsed, 1)}


@app.get("/health")
def health():
    return {"ok": True, "db": R.db_ok, "model": OPENAI_MODEL,
            "keys": {"openai": bool(os.getenv("OPENAI_API_KEY")), "adzuna": bool(os.getenv("ADZUNA_APP_ID"))}}


@app.get("/defaults")
def defaults():
    return {"spec": SETTINGS_SPEC, "countries": {k: {"name": v[0], "currency": v[1]} for k, v in ADZUNA_COUNTRIES.items()},
            "db": R.db_ok, "model": OPENAI_MODEL, "graph": GRAPH_SPEC}


@app.post("/runs")
def start_run(body: RunIn):
    _require_keys()
    if not (body.request.get("role") or "").strip():
        raise HTTPException(400, "role is required")
    db_set_prefs(body.user_id, {"currency": (body.request.get("currency") or "").upper()})
    tid = uuid.uuid4().hex
    return _drive(tid, {"request": body.request, "settings": body.settings, "user_id": body.user_id})


@app.post("/runs/{thread_id}/resume")
def resume_run(thread_id: str, body: ResumeIn):
    return _drive(thread_id, Command(resume=body.resume))


@app.get("/runs")
def list_runs():
    return db_list_runs()


@app.get("/runs/{thread_id}")
def get_run(thread_id: str):
    row = db_get_run(thread_id)
    if not row:
        raise HTTPException(404, "run not found")
    return row


@app.get("/prefs/{user_id}")
def get_prefs(user_id: str):
    return db_get_prefs(user_id)


@app.put("/prefs/{user_id}")
def put_prefs(user_id: str, prefs: dict):
    db_set_prefs(user_id, prefs)
    return db_get_prefs(user_id)


@app.post("/parse_request")
def parse_request(body: TextIn):
    """Turn a typed/spoken sentence ('senior data analyst in Bangalore, remote, in INR') into form fields."""
    class Parsed(BaseModel):
        role: str = ""
        location: str = ""
        seniority: str = ""
        work_mode: str = ""
        currency: str = Field(default="", description="3-letter ISO code if stated, else empty")
        details: str = ""
    try:
        res = structured(Parsed).invoke([
            SystemMessage("Extract a hiring request from the user's sentence. Do not guess missing fields; "
                          "leave them empty. Keep role as a clean job title."), HumanMessage(body.text)])
        return res.model_dump()
    except Exception as e:
        raise HTTPException(502, f"Could not parse request: {str(e)[:200]}")


@app.post("/transcribe")
def transcribe(file: UploadFile = File(...)):
    from openai import OpenAI
    data = file.file.read()
    if not data:
        raise HTTPException(400, "empty audio")
    try:
        tr = OpenAI().audio.transcriptions.create(
            model=STT_MODEL, file=(file.filename or "audio.wav", data, file.content_type or "audio/wav"))
        return {"text": tr.text}
    except Exception as e:
        raise HTTPException(502, f"Transcription failed: {str(e)[:200]}")


@app.post("/speak")
def speak(body: SpeakIn):
    from openai import OpenAI
    try:
        resp = OpenAI().audio.speech.create(model=TTS_MODEL, voice=body.voice, input=body.text[:3500])
        return Response(content=resp.content, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(502, f"Speech synthesis failed: {str(e)[:200]}")