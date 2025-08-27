# agents/disambiguator_agent.py
from typing import Dict
from core.llm import LocalLLM
from spellchecker import SpellChecker

spell = SpellChecker()

_INTENT_PREFIXES = (
    "explain", "define", "what is", "who is", "about", "describe",
    "tell me about", "give me", "details on", "details about", "importance of"
)

def _preclean(topic: str) -> str:
    s = (topic or "").strip()
    low = s.lower()
    for p in _INTENT_PREFIXES:
        if low.startswith(p):
            s = s[len(p):].strip(" :,-")
            break
    words = s.split()
    corrected = [spell.correction(w) or w for w in words]
    s = " ".join(corrected)
    return " ".join(s.split()) or (topic or "").strip()

class DisambiguatorAgent:
    def __init__(self, llm: LocalLLM):
        self.llm = llm

    def run(self, topic: str) -> Dict[str, str]:
        base = _preclean(topic)
        out = self.llm.chat(
            "You normalize user topics to canonical English names/titles. Output one short name only.",
            f"Normalize to canonical subject: {base}\nRules:\n- One short name only.\n- No extra text.\n- No questions.\n- No punctuation at end.",
            max_tokens=16, temperature=0.0, top_p=0.8, top_k=20
        )
        title = (out or "").strip().split("\n")[0].strip().strip('"').strip()
        if "?" in title or len(title.split()) > 8 or len(title) < 2:
            title = base
        lowers = title.lower()
        if lowers in {"farmer","teacher","doctor","engineer","lawyer","nurse","driver"} and " (" not in title:
            title = f"{title.title()} (occupation)"
        return {"canonical": title}
