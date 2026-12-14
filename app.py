"""
Talent Market Scout -- Streamlit UI (talks to the FastAPI backend).
Run:  streamlit run app.py
"""
import hashlib
import json
import os
from collections import Counter

import socket
import threading
import time
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API = os.getenv("API_URL", "http://localhost:8000")
USER_ID = "default"
VOICES = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
SENIORITY = ["", "Intern", "Junior", "Mid", "Senior", "Lead"]
WORK_MODES = ["", "On-site", "Hybrid", "Remote"]

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

def _port_open(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


@st.cache_resource(show_spinner="Starting backend…")
def start_backend():
    url = urlparse(API)
    if url.hostname not in ("localhost", "127.0.0.1"):
        return  # external backend
    port = url.port or 8000
    if _port_open(port):
        return  # already running (e.g. uvicorn in another terminal)

    try:  # copy Streamlit secrets into env vars before backend.py reads them
        for k, v in st.secrets.items():
            if isinstance(v, str):
                os.environ.setdefault(k, v)
    except FileNotFoundError:
        pass  # no secrets file: rely on .env / environment

    import uvicorn
    from backend import app as backend_app

    threading.Thread(target=uvicorn.run, daemon=True,
                     kwargs={"app": backend_app, "host": "127.0.0.1", "port": port}).start()
    for _ in range(120):  # up to 60 s
        if _port_open(port):
            return
        time.sleep(0.5)
    raise RuntimeError("Backend did not start. Check the app logs.")


start_backend()

# ----------------------------------------------------------------------------- API helpers
def api(method: str, path: str, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=kw.pop("timeout", 300), **kw)
    except requests.RequestException as e:
        st.error(f"Cannot reach the backend at {API}. Start it with `uvicorn backend:app --port 8000`.\n\n{e}")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"Backend error ({r.status_code}): {detail}")
        return None
    return r


def call(method: str, path: str, **kw):
    r = api(method, path, **kw)
    return r.json() if r is not None else None


@st.cache_data(ttl=30, show_spinner=False)
def load_defaults():
    r = requests.get(f"{API}/defaults", timeout=10)
    r.raise_for_status()
    return r.json()


def transcribe(audio) -> str:
    key = hashlib.md5(audio.getvalue()).hexdigest()
    cache = st.session_state.setdefault("stt_cache", {})
    if key not in cache:
        r = api("POST", "/transcribe", files={"file": ("voice.wav", audio.getvalue(), "audio/wav")}, timeout=60)
        cache[key] = r.json()["text"] if r else ""
    return cache[key]


def speak(text: str, autoplay: bool = True):
    voice = st.session_state.get("voice", "alloy")
    key = hashlib.md5(f"{voice}|{text}".encode()).hexdigest()
    cache = st.session_state.setdefault("tts_cache", {})
    if key not in cache:
        r = api("POST", "/speak", json={"text": text, "voice": voice}, timeout=60)
        cache[key] = r.content if r else None
    if cache[key]:
        st.audio(cache[key], format="audio/mpeg", autoplay=autoplay)


# ----------------------------------------------------------------------------- session
for k, v in {"phase": "idle", "thread_id": None, "pending": None, "result": None, "spoken": set(),
             "f_role": "", "f_location": "", "f_seniority": "", "f_work_mode": "", "f_currency": "",
             "nl_text": "", "trace": []}.items():
    st.session_state.setdefault(k, v)

try:
    defaults = load_defaults()
except Exception as e:
    st.error(f"Backend not reachable at {API}. Start it with:  `uvicorn backend:app --port 8000`\n\n{e}")
    st.stop()


def handle(resp):
    """Route a backend response into UI state."""
    if resp is None:
        return
    st.session_state.thread_id = resp["thread_id"]
    st.session_state.trace = resp.get("trace", [])
    if resp["status"] == "interrupted":
        st.session_state.pending = resp["interrupt"]
        st.session_state.phase = resp["interrupt"]["type"]
        st.session_state.result = None
    else:
        st.session_state.result = resp
        st.session_state.pending = None
        st.session_state.phase = "done"



# ----------------------------------------------------------------------------- execution graph
def build_dot(spec: dict, trace: list) -> str:
    """Graphviz DOT of the agent graph: nodes/edges that ran are green, the paused node is orange, the rest grey."""
    status, counts = {}, Counter()
    for e in trace:
        status[e["node"]] = e["status"]
        if e["status"] == "done":
            counts[e["node"]] += 1
    seq = []
    for e in trace:  # collapse parallel repeats (analyse_batch x N) into one step
        if not seq or seq[-1] != e["node"]:
            seq.append(e["node"])
    edge_n, prev = Counter(), "START"
    for n in seq:
        edge_n[(prev, n)] += 1
        prev = n
    if trace and trace[-1]["node"] == "write_brief" and trace[-1]["status"] == "done":
        edge_n[("write_brief", "END")] += 1

    L = ['digraph G {', 'rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.4;',
         'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, margin="0.14,0.07"];',
         'edge [fontname="Helvetica", fontsize=9, color="#9ca3af", fontcolor="#6b7280"];',
         'START [shape=circle, label="start", width=0.5, fillcolor="#e5e7eb", color="#9ca3af", fontcolor="#374151"];',
         'END [shape=doublecircle, label="end", width=0.5, fillcolor="#e5e7eb", color="#9ca3af", fontcolor="#374151"];']
    for n in spec["nodes"]:
        stt = status.get(n["id"])
        extra = f"\\n×{counts[n['id']]}" if counts[n["id"]] > 1 else ""
        label = f"{n['label']}{extra}\\n{n['kind']}"
        if stt == "done":
            style = 'fillcolor="#d1fae5", color="#059669", fontcolor="#065f46", penwidth=2'
        elif stt == "paused":
            style = 'fillcolor="#fed7aa", color="#ea580c", fontcolor="#7c2d12", penwidth=2.5'
            label += "\\n⏸ waiting for you"
        elif stt == "error":
            style = 'fillcolor="#fecaca", color="#dc2626", fontcolor="#7f1d1d", penwidth=2.5'
        else:
            style = 'fillcolor="#f3f4f6", color="#d1d5db", fontcolor="#9ca3af", style="rounded,filled,dashed"'
        L.append(f'{n["id"]} [label="{label}", {style}];')
    for e in spec["edges"]:
        k = edge_n.get((e["from"], e["to"]), 0)
        lab = e.get("label", "")
        if k:
            lab = f"{lab} ×{k}".strip() if (k > 1 or lab) else ""
            L.append(f'{e["from"]} -> {e["to"]} [color="#059669", penwidth=2.4, fontcolor="#059669", label="{lab}"];')
        else:
            L.append(f'{e["from"]} -> {e["to"]} [style=dashed, label="{lab}"];')
    L.append("}")
    return "\n".join(L)


def show_trace(expanded: bool = True):
    trace = st.session_state.get("trace") or []
    if not trace:
        return
    with st.expander("🗺️ Agent execution graph — which steps actually ran", expanded=expanded):
        g, t = st.columns([3, 2])
        with g:
            st.graphviz_chart(build_dot(defaults["graph"], trace))
            st.caption("🟩 ran · 🟧 paused for you · ⬜ dashed = not taken this run · ×N = times the step/edge ran "
                       "(analyse_batch ×N = parallel batches).")
        with t:
            icon = {"done": "✅", "paused": "⏸️", "error": "❌"}
            st.dataframe(pd.DataFrame([{"#": e["seq"], "step": e["node"], "": icon.get(e["status"], ""),
                                        "≈ s": e["dur_s"], "what happened": e["detail"]} for e in trace]),
                         hide_index=True, height=420)
            st.caption("'≈ s' is the time since the previous step finished (parallel batches overlap).")

# ----------------------------------------------------------------------------- sidebar: settings
def reset_settings():
    for k in [k for k in st.session_state if k.startswith("set_")]:
        del st.session_state[k]


with st.sidebar:
    st.title("⚙️ Settings")
    st.caption("Hover the ⓘ on any control for what it does. Defaults are tuned for a typical role; "
               "change them and re-run to compare.")
    st.button("↺ Reset all to defaults", on_click=reset_settings)
    settings = {}
    groups: dict = {}
    for s in defaults["spec"]:
        groups.setdefault(s["group"], []).append(s)
    for gname, items in groups.items():
        with st.expander(gname, expanded=(gname == "Human-in-the-loop")):
            for s in items:
                k = f"set_{s['key']}"
                if s["type"] == "bool":
                    settings[s["key"]] = st.toggle(s["label"], value=s["default"], help=s["help"], key=k)
                elif s["type"] == "int":
                    settings[s["key"]] = st.slider(s["label"], s["min"], s["max"], s["default"], s["step"],
                                                   help=s["help"], key=k)
                else:
                    settings[s["key"]] = st.slider(s["label"], float(s["min"]), float(s["max"]),
                                                   float(s["default"]), float(s["step"]), help=s["help"], key=k)
    with st.expander("🔊 Voice"):
        st.toggle("Read questions & summary aloud", value=True, key="auto_speak",
                  help="Uses OpenAI text-to-speech to read clarifying questions and the brief summary.")
        st.selectbox("Voice", VOICES, key="voice", help="Text-to-speech voice.")
    st.divider()
    st.caption(f"Model: `{defaults['model']}` · Storage: "
               f"{'🟢 PostgreSQL' if defaults['db'] else '🟡 in-memory (Postgres not connected)'}")

tab_scout, tab_hist = st.tabs(["🧭 Scout", "🕘 History"])

# ============================================================================= SCOUT TAB
with tab_scout:
    st.header("Talent Market Scout")
    st.caption("Describe a hiring request by typing or speaking. The agent asks if it needs anything, "
               "pulls real postings, and writes an evidence-backed market brief.")

    # ---- request input (text or voice) -> parsed into the form below
    c1, c2 = st.columns([3, 2])
    with c2:
        audio = st.audio_input("🎙️ Or say it", key="req_audio")
    if audio is not None:
        akey = hashlib.md5(audio.getvalue()).hexdigest()
        if st.session_state.get("last_req_audio") != akey:
            st.session_state.last_req_audio = akey
            with st.spinner("Transcribing…"):
                st.session_state.nl_text = transcribe(audio)
            st.session_state.auto_parse = True
    with c1:
        st.text_area("Describe the request", key="nl_text", height=100,
                     placeholder="e.g. Senior data analyst in Bangalore, hybrid, show pay in INR")
        parse_clicked = st.button("✨ Fill the form from this sentence")
    if parse_clicked or st.session_state.pop("auto_parse", False):
        if st.session_state.nl_text.strip():
            with st.spinner("Understanding request…"):
                r = api("POST", "/parse_request", json={"text": st.session_state.nl_text}, timeout=60)
            if r:
                p = r.json()
                st.session_state.f_role = p.get("role", "")
                st.session_state.f_location = p.get("location", "")
                st.session_state.f_currency = (p.get("currency") or "").upper()
                sen = (p.get("seniority") or "").capitalize()
                st.session_state.f_seniority = sen if sen in SENIORITY else ""
                wm = (p.get("work_mode") or "").lower().replace("onsite", "on-site").capitalize()
                st.session_state.f_work_mode = wm if wm in WORK_MODES else ""

    if not st.session_state.f_currency:
        prefs = api("GET", f"/prefs/{USER_ID}", timeout=10)
        if prefs and prefs.json().get("currency"):
            st.session_state.f_currency = prefs.json()["currency"]

    with st.form("request_form"):
        a, b, c, d, e = st.columns([2, 2, 1.3, 1.3, 1])
        role = a.text_input("Role *", key="f_role", placeholder="Data Analyst")
        location = b.text_input("Location", key="f_location", placeholder="Bangalore (blank = nationwide)")
        seniority = c.selectbox("Seniority", SENIORITY, key="f_seniority")
        work_mode = d.selectbox("Work mode", WORK_MODES, key="f_work_mode")
        currency = e.text_input("Currency", key="f_currency", max_chars=3, placeholder="auto",
                                help="3-letter code (INR, USD…). Blank = the market's local currency. "
                                     "Converted with a live FX rate.")
        run = st.form_submit_button("🚀 Run the scout", type="primary")

    if run:
        if not role.strip():
            st.warning("Please enter a role.")
        else:
            st.session_state.update(phase="running", result=None, pending=None, spoken=set())
            body = {"request": {"role": role, "location": location, "seniority": seniority,
                                "work_mode": work_mode, "currency": currency.upper()},
                    "settings": settings, "user_id": USER_ID}
            with st.spinner("Agent running: clarifying → planning → fetching postings → analysing → writing brief…"):
                handle(call("POST", "/runs", json=body))
            st.rerun()

    phase, pending = st.session_state.phase, st.session_state.pending

    # ---- HITL pause #1: clarifying questions
    if phase == "clarify" and pending:
        st.divider()
        st.subheader("🙋 The agent needs a bit more detail")
        show_trace(expanded=True)
        qs = pending["questions"]
        if st.session_state.get("auto_speak") and ("q", st.session_state.thread_id, pending["round"]) not in st.session_state.spoken:
            st.session_state.spoken.add(("q", st.session_state.thread_id, pending["round"]))
            speak("I have a few questions. " + " ".join(qs))
        answers = {}
        for i, q in enumerate(qs):
            st.markdown(f"**{i + 1}. {q}**")
            vkey, tkey = f"ans_voice_{pending['round']}_{i}", f"ans_text_{pending['round']}_{i}"
            clip = st.audio_input("🎙️ Answer by voice", key=vkey, label_visibility="collapsed")
            if clip is not None:
                with st.spinner("Transcribing…"):
                    txt = transcribe(clip)
                if st.session_state.get(f"done_{vkey}") != hashlib.md5(clip.getvalue()).hexdigest():
                    st.session_state[tkey] = txt
                    st.session_state[f"done_{vkey}"] = hashlib.md5(clip.getvalue()).hexdigest()
            answers[q] = st.text_input("Your answer", key=tkey, label_visibility="collapsed",
                                       placeholder="Type your answer (or record it above)")
        if st.button("Continue ▶", type="primary"):
            with st.spinner("Resuming from the pause…"):
                handle(call("POST", f"/runs/{st.session_state.thread_id}/resume", json={"resume": answers}))
            st.rerun()

    # ---- HITL pause #2: approve / edit the search plan
    if phase == "approve_plan" and pending:
        st.divider()
        st.subheader("📝 Review the search plan")
        show_trace(expanded=True)
        plan = pending["plan"]
        if plan.get("rationale"):
            st.caption(plan["rationale"])
        titles = st.text_area("Title variants (one per line)", "\n".join(plan["title_variants"]), height=120)
        w1, w2, w3 = st.columns(3)
        where = w1.text_input("Location (blank = nationwide)", plan["where"])
        days = w2.number_input("Max posting age (days)", 1, 180, int(plan["max_days_old"]))
        target = w3.number_input("Target postings", 10, 500, int(plan["target_postings"]))
        st.caption(f"Country: `{plan['country']}`")
        if st.button("✅ Approve & fetch", type="primary"):
            edited = {**plan, "title_variants": [t.strip() for t in titles.splitlines() if t.strip()],
                      "where": where, "max_days_old": int(days), "target_postings": int(target)}
            with st.spinner("Fetching and analysing postings…"):
                handle(call("POST", f"/runs/{st.session_state.thread_id}/resume",
                            json={"resume": {"approved": True, "plan": edited}}))
            st.rerun()

    # ---- result
    res = st.session_state.result
    if phase == "done" and res:
        brief, stats = res["brief"], res["stats"]
        st.divider()
        outlook_icon = {"Favourable": "🟢", "Competitive": "🟠", "Hard to fill": "🔴"}[brief["hiring_outlook"]]
        st.subheader(f"{brief['role']} — {brief['location']}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Relevant postings", stats["relevant"], help="Postings confirmed relevant after title matching + LLM review.")
        sal = stats["salary"]
        m2.metric("Median pay / yr", f"{sal['currency']} {sal['median']:,.0f}" if sal.get("reliable") else "n/a",
                  help=("Based on %d disclosed salaries." % sal.get("n_used", 0)) if sal.get("reliable") else
                  f"Only {sal['n_disclosed']} relevant postings disclose pay - below the minimum needed for a reliable figure.")
        m3.metric("Pay disclosed", f"{sal['disclosure_rate']:.0%}", help="Share of relevant postings that state pay (employer-given only unless changed in settings).")
        m4.metric("Hiring outlook", f"{outlook_icon} {brief['hiring_outlook']}")

        st.markdown(f"**Summary.** {brief['summary']}")
        st.markdown(f"**Outlook reason.** {brief['outlook_reason']}")
        if st.button("🔊 Read summary aloud"):
            speak(f"{brief['summary']} Hiring outlook: {brief['hiring_outlook']}. {brief['outlook_reason']}")

        st.markdown("#### Insights")
        icon = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
        for i in brief["insights"]:
            st.markdown(f"- {icon[i['confidence']]} **{i['confidence']}** · _{i['postings_count']} postings_ — {i['finding']}")

        rec = brief["recommendations"]
        st.markdown("#### Recommendations")
        st.markdown(f"- **Suggested title:** {rec['suggested_title']}")
        sb = rec.get("salary_band")
        st.markdown(f"- **Salary band:** {sb['currency']} {sb['low']:,.0f} – {sb['high']:,.0f} / {sb['period']} "
                    f"(median {sb['median']:,.0f}, {sb['based_on_postings']} postings)" if sb
                    else "- **Salary band:** not enough disclosed pay to recommend one")
        st.markdown(f"- **Lead the JD with:** {', '.join(rec['top_skills']) or 'n/a'}")

        ch1, ch2 = st.columns(2)
        if stats["skills"]:
            ch1.markdown("**Top skills (% of postings)**")
            ch1.bar_chart(pd.DataFrame(stats["skills"]).set_index("skill")["share"] * 100)
        if stats["employers"]:
            ch2.markdown("**Top employers (postings)**")
            ch2.bar_chart(pd.DataFrame(stats["employers"]).set_index("name")["count"])
        show_trace(expanded=True)
        df_all = pd.DataFrame(res["postings"] or [])
        df = df_all[df_all["relevant"]] if not df_all.empty else df_all
        if not df.empty and df["salary_annual"].notna().any():
            st.markdown("**Disclosed pay distribution**")
            vals = df["salary_annual"].dropna()
            hist = pd.cut(vals, bins=min(12, max(len(vals) // 2, 3))).value_counts().sort_index()
            st.bar_chart(pd.Series(hist.values, index=[f"{int(i.left):,}" for i in hist.index]))

        with st.expander("🧾 Evidence: every posting behind these numbers", expanded=False):
            show_all = st.checkbox("Also show postings the LLM rejected as not relevant", value=False)
            ev = df_all if show_all else df
            if not ev.empty:
                view = ev[["title", "company", "location", "days_old", "salary_annual", "seniority", "relevant", "url"]]
                st.dataframe(view, hide_index=True,
                             column_config={"url": st.column_config.LinkColumn("link", display_text="open"),
                                            "salary_annual": st.column_config.NumberColumn("pay / yr", format="%d")})
        with st.expander("📋 Run notes"):
            n = brief["run_notes"]
            st.write(f"Fetched {n['postings_fetched']} · analysed {n['postings_analysed']} · relevant "
                     f"{n['postings_relevant']} · retries {n['retries_used']} · {res.get('elapsed_s', '?')}s")
            for qa in n["questions_and_answers"]:
                st.markdown(f"- **Q:** {qa['question']} → **A:** {qa['answer']}")
            for a in n["assumptions"]:
                st.markdown(f"- _Assumption:_ {a}")
            for l in n["search_log"]:
                st.markdown(f"- {l}")
        d1, d2, _ = st.columns([1, 1, 4])
        d1.download_button("⬇ Brief (Markdown)", res["markdown"], file_name="market_brief.md", mime="text/markdown")
        d2.download_button("⬇ Brief (JSON)", json.dumps(brief, indent=2), file_name="market_brief.json",
                           mime="application/json")
        with st.expander("📄 Rendered Markdown"):
            st.markdown(res["markdown"])

# ============================================================================= HISTORY TAB
with tab_hist:
    st.header("Past runs")
    r = api("GET", "/runs", timeout=15)
    runs = r.json() if r else []
    if not runs:
        st.info("No runs yet.")
    for run_row in runs:
        c1, c2, c3 = st.columns([4, 2, 1])
        c1.markdown(f"**{run_row['title']}**  \n`{run_row['thread_id'][:8]}` · {run_row['status']}")
        c2.caption(str(run_row["created_at"])[:19])
        if run_row["status"] == "done" and c3.button("Open", key=f"open_{run_row['thread_id']}"):
            full = call("GET", f"/runs/{run_row['thread_id']}")
            if not full:
                continue
            st.session_state.result = {"thread_id": full["thread_id"], "status": "done", "brief": full["brief"],
                                       "markdown": full["markdown"], "stats": full["stats"],
                                       "postings": full["postings"], "qa": full["qa"], "elapsed_s": full["elapsed_s"],
                                       "trace": full.get("trace") or []}
            st.session_state.trace = full.get("trace") or []
            st.session_state.phase = "done"
            st.toast("Loaded — switch to the Scout tab to view it.")
