# core/llm.py
import os, re
from typing import Optional, Dict, Any
from dotenv import load_dotenv
load_dotenv(override=True)

def _env_str(name: str, default: str = "") -> str:
    v = os.getenv(name, default)
    return "" if v is None else str(v).strip()

def _env_int(name: str, default: int) -> int:
    try: return int(_env_str(name, str(default)))
    except: return default

def _env_float(name: str, default: float) -> float:
    try: return float(_env_str(name, str(default)))
    except: return default

def _get_model_path() -> str:
    path = _env_str("LLM_GGUF_PATH")
    if not path:
        raise FileNotFoundError("LLM_GGUF_PATH is empty in .env")
    if not os.path.exists(path):
        raise FileNotFoundError(f"LLM GGUF not found at: {path}")
    return path

_SPECIAL = re.compile(r"(<<SYS>>|<</SYS>>|<\|.*?\|>|<\||\|>)")

def _clean(text: str) -> str:
    txt = text or ""
    txt = _SPECIAL.sub("", txt)
    return " ".join(txt.split()).strip()

class LocalLLM:
    def __init__(self, model_path: Optional[str] = None, chat_format: Optional[str] = None):
        self.model_path = model_path or _get_model_path()
        self.chat_format = chat_format or _env_str("LLM_CHAT_FORMAT", "chatml")
        from llama_cpp import Llama
        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=_env_int("LLM_CTX", 2048),
            n_threads=_env_int("LLM_THREADS", 4),
            n_gpu_layers=_env_int("LLM_GPU_LAYERS", 0),
            chat_format=self.chat_format,
            verbose=False,
        )

    def _gen_defaults(self) -> Dict[str, Any]:
        stop_tok = _env_str("LLM_STOP_TOKEN", "")
        stop_list = [stop_tok] if stop_tok else None
        return dict(
            max_tokens=_env_int("LLM_MAX_TOKENS", 512),
            temperature=_env_float("LLM_TEMPERATURE", 0.3),
            top_p=_env_float("LLM_TOP_P", 0.9),
            top_k=_env_int("LLM_TOP_K", 40),
            repeat_penalty=_env_float("LLM_REPEAT_PENALTY", 1.1),
            seed=_env_int("LLM_SEED", 42),
            stop=stop_list
        )

    def chat(self, system: str, user: str, **overrides) -> str:
        params = self._gen_defaults()
        params.update({k: v for k, v in overrides.items() if v is not None})
        out = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": (system or "").strip()},
                {"role": "user", "content": (user or "").strip()},
            ],
            **params
        )
        try:
            return _clean(out["choices"][0]["message"]["content"])
        except Exception:
            return _clean(str(out))
