"""Lab 6: read llm/.env (written by python -m llm.choose_model) so every script uses the model chosen for your laptop.
A variable you set yourself in the shell always wins over the file."""

import os
from pathlib import Path

DEFAULT_MODEL = "qwen2.5:3b"
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}  # vLLM and Ollama


def load_env() -> None:
    env = Path(__file__).resolve().parent / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def model() -> str:
    load_env()
    return os.getenv("LLM_MODEL", DEFAULT_MODEL)
