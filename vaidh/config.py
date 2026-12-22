"""Configuration, paths and small helpers."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "VAIDH_Agentic_AI_Data_230"
RESULTS = ROOT / "results"

# ---- LLM configuration (optional; offline deterministic engine is the fallback) ----
PROVIDER = os.environ.get("VAIDH_LLM_PROVIDER", "auto").lower()
MODELS = {
    "openai": os.environ.get("VAIDH_MODEL", "gpt-4o-mini"),
    "groq": os.environ.get("VAIDH_MODEL", "llama-3.1-8b-instant"),
    "openrouter": os.environ.get("VAIDH_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
    "gemini": os.environ.get("VAIDH_MODEL", "gemini-1.5-flash"),
    "ollama": os.environ.get("VAIDH_MODEL", "llama3.2"),
}
KEYS = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "ollama": None,
}


def resolve_provider():
    p = PROVIDER
    if p != "auto" and p != "offline":
        return p
    if p == "offline":
        return "offline"
    for name in ("openai", "groq", "openrouter", "gemini"):
        if os.environ.get(KEYS[name]):
            return name
    if os.environ.get("OLLAMA_HOST"):
        return "ollama"
    return "offline"


def model_label(config_name="standard"):
    p = resolve_provider()
    if p == "offline":
        return f"offline-rules-v1/{config_name} (no LLM key configured)"
    return f"{p}:{MODELS.get(p, 'unknown')}/{config_name}"


def offline():
    return resolve_provider() == "offline"


def ensure_dir(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
