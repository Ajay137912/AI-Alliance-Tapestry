"""
app.py  --  Streamlit UI for the research assistant
====================================================
Calls the FastAPI backend. Question box + depth selector (low/mid/high)
+ shows the cited answer, the sources, and past runs.

Run (with backend already running on port 8000):
    streamlit run app.py

If you prefer no backend, this can also call the agent directly --
see USE_BACKEND below.
"""
import streamlit as st
import requests

BACKEND_URL = "http://localhost:8000"
USE_BACKEND = True   # False = call the agent directly (no FastAPI needed)

st.set_page_config(page_title="Research Assistant", page_icon="🔎", layout="wide")
st.title("🔎 Agentic Research Assistant")
st.caption("Searches the web, reads sources, and writes a cited answer. "
           "Pick how deep it should research.")

col1, col2 = st.columns([4, 1])
with col1:
    question = st.text_input("Your research question:",
                             placeholder="e.g. What are the benefits and risks of intermittent fasting?")
with col2:
    depth = st.selectbox("Research depth", ["low", "mid", "high"], index=1,
                         help="low = quick (1 round), mid = balanced (3), high = thorough (up to 6)")

if st.button("Research", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner(f"Researching ({depth} depth)... higher depth takes longer."):
            try:
                if USE_BACKEND:
                    resp = requests.post(f"{BACKEND_URL}/research",
                                         json={"question": question, "depth": depth},
                                         timeout=600)
                    result = resp.json()
                else:
                    from agent.graph import research
                    result = research(question, depth=depth)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                result = None

        if result and result.get("answer"):
            st.subheader("Answer")
            st.markdown(result["answer"])

            meta = (f"**{result.get('rounds', '?')}** search rounds · "
                    f"**{len(result.get('sources', []))}** sources · "
                    f"**{result.get('seconds', '?')}s**")
            st.caption(meta)

            with st.expander("Sources"):
                for i, s in enumerate(result.get("sources", []), 1):
                    st.markdown(f"{i}. [{s['title'] or s['url']}]({s['url']})")

            with st.expander("Search queries the agent used"):
                for q in result.get("queries", []):
                    st.markdown(f"- {q}")

            if result.get("saved_to"):
                st.success(f"Saved this run to: {result['saved_to']}")
        elif result:
            st.warning("The agent couldn't produce an answer (search may have "
                       "returned nothing). Try rephrasing or a different question.")

# --- history sidebar ---
st.sidebar.header("Past runs")
try:
    if USE_BACKEND:
        h = requests.get(f"{BACKEND_URL}/history", timeout=10).json().get("runs", [])
    else:
        h = []
    for run in h[:15]:
        st.sidebar.markdown(f"**{run['question'][:50]}**")
        st.sidebar.caption(f"{run['depth']} · {run['num_sources']} sources · {run['timestamp']}")
except Exception:
    st.sidebar.caption("(history unavailable)")
