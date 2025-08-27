# agents/summarizer_agent.py
from typing import Dict
from core.llm import LocalLLM

SUM_SYSTEM = """\
You are a strict summarizer. Keep only key facts. No meta-instructions.
Always output in the SAME LANGUAGE as the research text.
"""

SUM_PROMPT = """\
Summarize the research below.

Rules:
- Output EXACTLY:
  1) Five bullets (each <= 18 words).
  2) A two-sentence takeaway paragraph.

Research:
{research}
"""

class SummarizerAgent:
    def __init__(self, llm: LocalLLM):
        self.llm = llm

    def run(self, research_blob: str) -> Dict[str, str]:
        user = SUM_PROMPT.format(research=research_blob.strip())
        text = self.llm.chat(SUM_SYSTEM, user)
        return {"summary": text}
