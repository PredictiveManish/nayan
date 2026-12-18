"""nayan.config -- one small JSON file, and environment variables that win.

API keys are never stored here. A provider entry names the *environment
variable* that holds its key, so a config file can be committed or shared
without leaking anything.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(os.environ.get("NAYAN_HOME", "~/.nayan")).expanduser()
CONFIG_PATH = CONFIG_DIR / "config.json"

# base_url + the env var that holds the key. Anything OpenAI-compatible works.
DEFAULT_PROVIDERS: list[dict[str, Any]] = [
    {
        "name": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "label": "OpenAI",
    },
    {
        "name": "groq",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "label": "Groq",
    },
    {
        "name": "together",
        "base_url": "https://api.together.xyz/v1",
        "api_key_env": "TOGETHER_API_KEY",
        "label": "Together AI",
    },
    {
        "name": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "label": "OpenRouter",
    },
    {
        "name": "deepseek",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "label": "DeepSeek",
    },
    {
        "name": "mistral",
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "label": "Mistral",
    },
    {
        "name": "fireworks",
        "base_url": "https://api.fireworks.ai/inference/v1",
        "api_key_env": "FIREWORKS_API_KEY",
        "label": "Fireworks",
    },
    {
        "name": "lmstudio",
        "base_url": "http://localhost:1234/v1",
        "api_key_env": "",
        "label": "LM Studio (local)",
    },
    {
        "name": "vllm",
        "base_url": "http://localhost:8000/v1",
        "api_key_env": "",
        "label": "vLLM (local)",
    },
    {
        "name": "llamacpp",
        "base_url": "http://localhost:8080/v1",
        "api_key_env": "",
        "label": "llama.cpp server (local)",
    },
]


def load() -> dict:
    data: dict[str, Any] = {"providers": [], "scan_dirs": [], "theme": "dark"}
    if CONFIG_PATH.is_file():
        try:
            data.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    known = {p["name"] for p in data.get("providers", [])}
    for p in DEFAULT_PROVIDERS:
        if p["name"] not in known:
            data["providers"].append(p)
    return data


def save(data: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def provider(name: str) -> dict | None:
    for p in load()["providers"]:
        if p["name"] == name:
            return p
    return None


def api_key(provider_entry: dict) -> str:
    """Env var first, then an explicit value in the config file."""
    env_name = provider_entry.get("api_key_env") or ""
    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    return str(provider_entry.get("api_key") or "")


def add_provider(name: str, base_url: str, api_key_env: str = "", label: str = "") -> dict:
    data = load()
    entry = {
        "name": name,
        "base_url": base_url.rstrip("/"),
        "api_key_env": api_key_env or f"{name.upper()}_API_KEY",
        "label": label or name,
    }
    data["providers"] = [p for p in data["providers"] if p["name"] != name] + [entry]
    save(data)
    return entry


def masked_providers() -> list[dict]:
    """Provider list safe to send to a browser: never the key itself."""
    out = []
    for p in load()["providers"]:
        key = api_key(p)
        out.append(
            {
                "name": p["name"],
                "label": p.get("label", p["name"]),
                "base_url": p.get("base_url", ""),
                "api_key_env": p.get("api_key_env", ""),
                "configured": bool(key),
                "key_hint": (key[:3] + "..." + key[-2:])
                if len(key) > 8
                else ("set" if key else ""),
                "local": any(h in p.get("base_url", "") for h in ("localhost", "127.0.0.1")),
            }
        )
    return out
