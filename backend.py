"""
backend.py  --  FastAPI service wrapping the research agent
============================================================
Exposes the agent over HTTP so the UI (or anyone) can call it.

Endpoints:
  POST /research   {question, depth}  -> {answer, sources, rounds, ...}
  GET  /history                       -> list of past runs
  GET  /health                        -> quick liveness check

Run:  uvicorn backend:app --host 0.0.0.0 --port 8000
"""
import os, json
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

from agent.graph import research

app = FastAPI(title="Research Assistant API")

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


class ResearchRequest(BaseModel):
    question: str
    depth: Optional[str] = "mid"    # low | mid | high


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/research")
def do_research(req: ResearchRequest):
    result = research(req.question, depth=req.depth)
    return result


@app.get("/history")
def history(limit: int = 20):
    """Return the most recent saved runs (compact)."""
    path = os.path.join(RESULTS_DIR, "history.jsonl")
    if not os.path.exists(path):
        return {"runs": []}
    runs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return {"runs": runs[-limit:][::-1]}   # newest first
