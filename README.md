# Agentic Research Assistant — Local LLaMA (GGUF)

Multilingual, offline Streamlit app with a small local LLM (GGUF via llama.cpp).
- UI shows only **Topic** (all generation settings from `.env`)
- Disambiguates & fixes spelling locally
- Produces structured bullets + summary in the **same language as input**

## 1) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt
