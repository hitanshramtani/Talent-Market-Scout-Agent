"""Generate the two required sample runs into samples/ using the running backend.
Usage:  (backend running)  python make_samples.py
Run 1: clear request     -> goes straight through.
Run 2: ambiguous request -> pauses, asks, resumes with the answer below.
"""
import json
import os
import pathlib

import requests
from dotenv import load_dotenv

load_dotenv()
API = os.getenv("API_URL", "http://localhost:8000")
OUT = pathlib.Path("samples")
OUT.mkdir(exist_ok=True)
ANSWER_FOR_AMBIGUOUS = "Software engineer"  # edit to taste


def save(name, resp, asked):
    d = OUT / name
    d.mkdir(exist_ok=True)
    (d / "brief.json").write_text(json.dumps(resp["brief"], indent=2))
    (d / "brief.md").write_text(resp["markdown"])
    (d / "questions_asked.json").write_text(json.dumps(asked, indent=2))
    print(f"saved samples/{name}")


def run(request, name, answer=None):
    r = requests.post(f"{API}/runs", json={"request": request, "settings": {}}, timeout=600)
    r.raise_for_status()
    resp, asked = r.json(), []
    while resp["status"] == "interrupted":
        intr = resp["interrupt"]
        if intr["type"] != "clarify":
            raise SystemExit("unexpected pause type " + intr["type"])
        resume = {q: answer for q in intr["questions"]}
        asked.append({"questions": intr["questions"], "answers": resume})
        r = requests.post(f"{API}/runs/{resp['thread_id']}/resume", json={"resume": resume}, timeout=600)
        r.raise_for_status()
        resp = r.json()
    save(name, resp, asked)


run({"role": "Data Analyst", "location": "Bangalore"}, "01_clear_data_analyst_bangalore")
run({"role": "Engineer", "location": "Texas"}, "02_ambiguous_engineer_texas", ANSWER_FOR_AMBIGUOUS)
