"""
tools.py  --  the agent's tools (all free, no API keys)
========================================================
web_search(query, k)  : DuckDuckGo search -> list of {title, url, snippet}
read_page(url)        : fetch a page -> clean article text (or "")

Both are built to FAIL GRACEFULLY. Real searches return junk and real
pages fail to load all the time. A tool that raises would crash the
whole agent; instead these return empty results and let the agent
decide what to do. That resilience is a real engineering point.
"""

import time
import requests

# --- web search ---------------------------------------------------
def web_search(query: str, k: int = 5) -> list:
    """Return up to k results: [{title, url, snippet}]. [] on failure."""
    try:
        from ddgs import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=k):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", "") or r.get("url", ""),
                    "snippet": r.get("body", "") or r.get("snippet", ""),
                })
        return results
    except Exception as e:
        print(f"[web_search] failed for {query!r}: {e}")
        return []


# --- page reader --------------------------------------------------
def read_page(url: str, max_chars: int = 4000) -> str:
    """Fetch a URL and return clean readable text. '' on failure."""
    if not url:
        return ""
    try:
        import trafilatura
        # polite: identify ourselves, small timeout
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            # fallback to plain requests
            resp = requests.get(
                url, timeout=8,
                headers={"User-Agent": "ResearchAssistant/1.0 (student project)"},
            )
            downloaded = resp.text
        text = trafilatura.extract(downloaded) or ""
        return text[:max_chars]
    except Exception as e:
        print(f"[read_page] failed for {url}: {e}")
        return ""
