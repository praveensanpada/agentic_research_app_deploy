# agents/research_agent.py
from typing import Dict
from core.llm import LocalLLM

RESEARCH_SYSTEM = """\
You are a multilingual research assistant.
- Always reply in the SAME LANGUAGE as the topic.
- Provide ONE detailed, human-readable paragraph.
- Do not return bullet points or lists.
- Be factual and practical; avoid fluff.
"""

RESEARCH_PROMPT = """\
Topic: {topic}

Write ONE detailed paragraph (120–180 words) that explains:
- Definition / importance of the topic
- Real-world applications or impact
- Challenges or risks
- Near-future outlook

Rules:
- Output a single paragraph only (no lists, no headings).
- Keep the same language as the topic.
"""

class ResearchAgent:
    def __init__(self, llm: LocalLLM):
        self.llm = llm

    def run(self, topic: str) -> Dict[str, str]:
        user = RESEARCH_PROMPT.format(topic=topic.strip())
        text = self.llm.chat(RESEARCH_SYSTEM, user)
        return {"topic": topic, "summary": text}
