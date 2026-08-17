"""
config.py  --  research depth modes
====================================
The three modes are just LIMITS the agent loop obeys. Higher depth =
more search rounds + more pages read + (in high) breaking the question
into sub-questions. Same loop, different knobs.

HONEST NOTE: higher depth means MORE THOROUGH RESEARCH (more sources),
not automatically a BETTER answer. For a simple question, low mode may
be perfect and high mode just slower.
"""

DEPTH_SETTINGS = {
    "low":  {"max_rounds": 1, "pages_per_round": 3, "decompose": False},
    "mid":  {"max_rounds": 3, "pages_per_round": 5, "decompose": False},
    "high": {"max_rounds": 6, "pages_per_round": 8, "decompose": True},
}

def get_depth(depth: str) -> dict:
    return DEPTH_SETTINGS.get(depth, DEPTH_SETTINGS["mid"])
