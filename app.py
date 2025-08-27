# app.py
import os
import streamlit as st
from dotenv import load_dotenv

from core.llm import LocalLLM
from agents.disambiguator_agent import DisambiguatorAgent
from agents.research_agent import ResearchAgent
from agents.presenter_agent import PresenterAgent

load_dotenv(override=True)

# ---------- Page Setup: fullscreen & sidebar hidden ----------
st.set_page_config(
    page_title="Smart Research Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------- CSS: fullscreen, hide Streamlit chrome, keep your palette ----------
CUSTOM_CSS = """
<style>
:root{
  --bg1:#0f1226; --text:#eef3ff; --muted:#c9d7ff;
  --chip-bg:rgba(124,58,237,.25); --chip-border:rgba(124,58,237,.75);
  --card-bg1:rgba(255,255,255,.10); --card-bg2:rgba(255,255,255,.05);
}
html, body, [class*="block-container"]{
  background: radial-gradient(1200px 700px at 40% -80px,#1e2a48 0%, var(--bg1) 60%) !important;
  color: var(--text) !important;
}
.main .block-container{ max-width:1320px !important; padding-top:1rem !important; }

/* Hide Streamlit chrome */
#MainMenu{visibility:hidden;}
header{visibility:hidden;}
footer{visibility:hidden;}
[data-testid="stToolbar"]{display:none !important;}
[data-testid="stDecoration"]{display:none !important;}
section[data-testid="stSidebar"]{display:none !important;}
button[kind="header"]{display:none !important;}
[data-testid="collapsedControl"]{display:none !important;}

/* Header */
.sra-header{
  background:linear-gradient(90deg,#7c3aed,#22d3ee);
  border-radius:18px; padding:20px 22px; margin-bottom:18px;
  box-shadow:0 14px 36px rgba(34,211,238,.18);
  display:flex; gap:14px; align-items:center;
}
.sra-logo{
  width:52px; height:52px; border-radius:12px; background:rgba(255,255,255,.2);
  display:flex; align-items:center; justify-content:center;
  font-size:24px; font-weight:900; color:#0f1226;
  box-shadow:inset 0 0 0 2px rgba(255,255,255,.35);
}
.sra-title .name{font-size:1.4rem; font-weight:900; color:#0e1220;}
.sra-title .sub{font-size:.95rem; color:#0e1220cc; font-weight:600;}

/* Cards */
.card{
  backdrop-filter:blur(14px);
  background:linear-gradient(180deg,var(--card-bg1),var(--card-bg2));
  border:1px solid rgba(255,255,255,.18); border-radius:18px;
  padding:20px; margin:12px 0 20px; box-shadow:0 18px 45px rgba(0,0,0,.35);
}
.card h3{margin:0 0 8px; color:#d7e6ff; letter-spacing:.2px;}

/* Canonical chip */
.tag{
  display:inline-flex; align-items:center; gap:10px;
  background:var(--chip-bg); border:1px solid var(--chip-border);
  color:#f0e9ff; padding:10px 14px; border-radius:999px;
  font-weight:700; font-size:.95rem;
}
.tag .small{font-weight:600; color:#f7f5ff; opacity:.97;}

/* Inputs */
div[data-baseweb="input"] > div{
  background:#111827 !important; border:1px solid rgba(255,255,255,.22) !important;
  color:var(--text) !important;
}
input, textarea{color:var(--text) !important;}
::placeholder{color:#d6e3ff !important; opacity:1 !important;}

/* Buttons */
.stButton>button[kind="primary"]{
  background:linear-gradient(90deg,#ff5d5d,#ff7d5e);
  color:#111; border:0; border-radius:12px; padding:10px 18px;
  font-weight:800; box-shadow:0 8px 20px rgba(255,125,94,.35);
}
.stButton>button[kind="primary"]:hover{
  transform:translateY(-1px);
  box-shadow:0 10px 24px rgba(255,125,94,.45);
}

/* Markdown readability */
.block-container p, .stMarkdown p{
  font-size:1.03rem; line-height:1.7; color:var(--text);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------- Header ----------
st.markdown(
    """
    <div class="sra-header">
      <div class="sra-logo">🧠</div>
      <div class="sra-title">
        <div class="name">Smart Research Assistant</div>
        <div class="sub">Local • Private • Fast</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Main: Input + Summary ----------
topic = st.text_input("Enter a topic", "What is Artificial Intelligence (AI)?", help="Type any topic in any language.")
run = st.button("Search", type="primary")

if run:
    try:
        with st.spinner("Loading local LLM…"):
            llm = LocalLLM()

        researcher = ResearchAgent(llm)
        presenter = PresenterAgent()

        canon = topic.strip()
        if os.getenv("DISAMBIGUATE","true").lower() in ("1","true","yes","y"):
            with st.spinner("Normalizing topic…"):
                disamb = DisambiguatorAgent(llm)
                canon = disamb.run(topic)["canonical"]

        # Canonical chip (no extra empty bars)
        st.markdown(
            f'''
            <div class="card" style="padding:14px 16px;">
              <span class="tag">📌 Canonical:&nbsp;<span class="small">{canon}</span></span>
            </div>
            ''',
            unsafe_allow_html=True
        )

        with st.spinner("Generating summary…"):
            res = researcher.run(canon)
            summary_text = res["summary"]

            # Tiny-model drift guard — retry once with stricter instructions
            drift_terms = ("poetry","rhyme","stanza","cheese","goat","wine","lamb","buffalo","cow")
            if any(dt in summary_text.lower() for dt in drift_terms):
                strict_user = (
                    f"Topic: {canon}\n"
                    "Write ONE detailed paragraph (120–180 words). "
                    "Focus on definition, importance, real applications, challenges, near-future outlook. "
                    "Do NOT mention poetry, cuisine, music, or animals. No lists."
                )
                summary_text = llm.chat(
                    "You are a multilingual, precise research assistant. Reply in the same language as the topic.",
                    strict_user
                )

        st.markdown('<div class="card">', unsafe_allow_html=True)
        presenter.run(canon, summary_text)
        st.markdown('</div>', unsafe_allow_html=True)
        st.success("Done ✅")

    except FileNotFoundError as e:
        st.error(str(e))
        st.info("➡️ Set the correct path in .env → LLM_GGUF_PATH")
    except Exception as e:
        st.exception(e)
