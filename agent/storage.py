"""
storage.py  --  save each research run to a file
=================================================
Two outputs, written under results/:
  1. results/run_<timestamp>.json  -- full structured record (question,
     depth, answer, sources, queries, timing) for later use.
  2. results/history.jsonl         -- one line per run, easy to scan/append.

Why save: keeps a permanent record of every run so you can show real
outputs (in a demo, a report, or a resume portfolio) instead of
re-running live.
"""
import os, json, time
from datetime import datetime

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def save_run(record: dict) -> str:
    """Save one research run. Returns the path of the detailed file."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1) full detailed record
    detail_path = os.path.join(RESULTS_DIR, f"run_{ts}.json")
    with open(detail_path, "w") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    # 2) append a compact line to the running history
    hist_path = os.path.join(RESULTS_DIR, "history.jsonl")
    compact = {
        "timestamp": ts,
        "question": record.get("question"),
        "depth": record.get("depth"),
        "rounds": record.get("rounds"),
        "num_sources": len(record.get("sources", [])),
        "seconds": record.get("seconds"),
        "answer_preview": (record.get("answer") or "")[:200],
        "detail_file": os.path.basename(detail_path),
    }
    with open(hist_path, "a") as f:
        f.write(json.dumps(compact, ensure_ascii=False) + "\n")

    return detail_path
