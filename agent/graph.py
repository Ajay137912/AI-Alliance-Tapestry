r"""
graph.py  --  the research agent (LangGraph)
=============================================
The loop:  plan -> search -> read -> critic --(need more)--> plan
                                          \--(enough/limit)--> write

State carries the question, the depth limits, everything gathered so far
(with source URLs for citations), and the round counter.

Depth modes (from config.py) control how many rounds run and how many
pages are read -- the same graph, different limits.
"""

from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END

from tools import web_search, read_page
from llm import ask
from config import get_depth
from storage import save_run
import time as _time


# ---- the shared "notebook" that flows through the graph ----
class ResearchState(TypedDict):
    question: str
    depth: dict                     # {max_rounds, pages_per_round, decompose}
    model: Optional[str]
    round: int
    queries_done: List[str]         # searches already run (avoid repeats)
    sources: List[dict]             # [{url, title, text}] gathered so far
    next_query: Optional[str]       # what the planner decided to search next
    last_results: List[dict]        # search hits handed from searcher -> reader
    enough: bool
    answer: Optional[str]


# ---- NODE 1: PLANNER ----
def planner_node(state: ResearchState) -> dict:
    """Decide the next search query based on the question and what's missing."""
    already = "\n".join(f"- {q}" for q in state["queries_done"]) or "(none yet)"
    gathered = "\n".join(f"- {s['title']}" for s in state["sources"]) or "(nothing yet)"

    system = ("You are a research planner. Given a question and what has "
              "already been searched and gathered, output ONE focused web "
              "search query that would fill the biggest remaining gap. "
              "Reply with ONLY the query text, nothing else.")
    user = (f"QUESTION: {state['question']}\n\n"
            f"ALREADY SEARCHED:\n{already}\n\n"
            f"ALREADY GATHERED (titles):\n{gathered}\n\n"
            f"Give the next single search query.")
    query = ask(system, user, model=state.get("model")).strip().strip('"')
    # first round: if decompose is on, the planner naturally focuses;
    # keep it simple and robust here.
    return {"next_query": query}


# ---- NODE 2: SEARCHER ----
def searcher_node(state: ResearchState) -> dict:
    q = state["next_query"] or state["question"]
    k = state["depth"]["pages_per_round"]
    results = web_search(q, k=k)
    return {
        "queries_done": state["queries_done"] + [q],
        "last_results": results,
    }


# ---- NODE 3: READER ----
def reader_node(state: ResearchState) -> dict:
    """Fetch the pages from the last search and extract text (with source URL)."""
    results = state.get("last_results", [])
    new_sources = []
    for r in results:
        text = read_page(r["url"])
        if text:   # skip pages that failed to load
            new_sources.append({
                "url": r["url"], "title": r["title"], "text": text,
            })
    return {
        "sources": state["sources"] + new_sources,
        "round": state["round"] + 1,
    }


# ---- NODE 4: CRITIC (the star -- decides loop vs finish) ----
def critic_node(state: ResearchState) -> dict:
    """Decide if we have enough, respecting the depth round-limit."""
    # hard stop: hit the round limit for this depth
    if state["round"] >= state["depth"]["max_rounds"]:
        return {"enough": True}
    # also stop if we somehow gathered nothing to avoid infinite empty loops
    if not state["sources"]:
        # let it try again until the round limit; not "enough" yet
        return {"enough": False}

    # ask the model: is what we have sufficient to answer well?
    joined = "\n\n".join(f"[{s['title']}] {s['text'][:400]}"
                         for s in state["sources"][:8])
    system = ("You are a research critic. Given the question and the notes "
              "gathered so far, answer ONLY 'ENOUGH' if there is sufficient "
              "information to write a solid, well-rounded answer, or "
              "'MORE' if an important angle is still missing.")
    user = f"QUESTION: {state['question']}\n\nNOTES:\n{joined}\n\nENOUGH or MORE?"
    verdict = ask(system, user, model=state.get("model")).upper()
    return {"enough": "ENOUGH" in verdict}


def route_after_critic(state: ResearchState) -> str:
    return "write" if state["enough"] else "plan"


# ---- NODE 5: WRITER (synthesize + cite) ----
def writer_node(state: ResearchState) -> dict:
    # number the sources so the model can cite them [1], [2], ...
    numbered = ""
    for i, s in enumerate(state["sources"][:12], 1):
        numbered += f"[{i}] {s['title']} ({s['url']})\n{s['text'][:800]}\n\n"

    system = ("You are a research writer. Using ONLY the numbered sources, "
              "write a clear, well-organized answer to the question IN YOUR "
              "OWN WORDS (do not copy sentences). Attach citations like [1], "
              "[2] to the claims they support. Do not invent facts not in the "
              "sources. End with a 'Sources:' list of the numbers and URLs you used.")
    user = f"QUESTION: {state['question']}\n\nSOURCES:\n{numbered}\n\nWrite the cited answer."
    answer = ask(system, user, model=state.get("model"), temperature=0.3)
    return {"answer": answer}


# ---- build the graph ----
def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("plan", planner_node)
    g.add_node("search", searcher_node)
    g.add_node("read", reader_node)
    g.add_node("critic", critic_node)
    g.add_node("write", writer_node)

    g.set_entry_point("plan")
    g.add_edge("plan", "search")
    g.add_edge("search", "read")
    g.add_edge("read", "critic")
    g.add_conditional_edges("critic", route_after_critic,
                            {"plan": "plan", "write": "write"})
    g.add_edge("write", END)
    return g.compile()


APP = build_graph()


def research(question: str, depth: str = "mid", model: str = None, save: bool = True) -> dict:
    """Main entry point. Runs the agent, times it, optionally saves the run."""
    start = _time.time()
    final = APP.invoke({
        "question": question,
        "depth": get_depth(depth),
        "model": model,
        "round": 0,
        "queries_done": [],
        "sources": [],
        "next_query": None,
        "last_results": [],
        "enough": False,
        "answer": None,
    })
    elapsed = round(_time.time() - start, 1)
    result = {
        "question": question,
        "depth": depth,
        "answer": final["answer"],
        "sources": [{"url": s["url"], "title": s["title"]} for s in final["sources"]],
        "rounds": final["round"],
        "queries": final["queries_done"],
        "seconds": elapsed,
    }
    if save:
        try:
            path = save_run(result)
            result["saved_to"] = path
        except Exception as e:
            print(f"[save] warning: could not save run: {e}")
    return result


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "What are the benefits and risks of intermittent fasting?"
    depth = sys.argv[2] if len(sys.argv) > 2 else "low"
    print(f"Researching: {q}  (depth={depth})\n")
    out = research(q, depth=depth)
    print("=== ANSWER ===")
    print(out["answer"])
    print(f"\n=== META ===  rounds={out['rounds']}  queries={out['queries']}")
    print(f"sources read: {len(out['sources'])}")
