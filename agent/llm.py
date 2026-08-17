"""
llm.py  --  local model via Ollama (OpenAI-compatible)
=======================================================
Change MODEL to whatever you serve. For the research assistant a
mid-size instruct model works well (it needs to reason + write prose).
"""
from openai import OpenAI

BASE_URL = "http://localhost:11434/v1"
API_KEY  = "ollama"
MODEL    = "qwen3:32b"   # change to your served model

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

def ask(system: str, user: str, model: str = None, temperature: float = 0.3) -> str:
    resp = client.chat.completions.create(
        model=model or MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()
