# agents/presenter_agent.py
import streamlit as st

class PresenterAgent:
    def run(self, topic: str, summary: str):
        st.markdown(f"### 📊 Final Summary — **{topic}**")
        st.markdown(summary)
