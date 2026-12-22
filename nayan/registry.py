"""nayan.registry -- the models this gateway is allowed to call.

An entry is not "a model on disk". It is an *endpoint* the gateway can forward
to: an Ollama server, a vLLM instance, a hosted OpenAI-compatible API, or a
local transformers model that nayan runs itself.

Nothing here holds a credential. An entry names the environment variable that
does, exactly like `nayan.config` does for cloud providers.
"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(os.environ.get("NAYAN_HOME", "~/.nayan")).expanduser()
REGISTRY_PATH = CONFIG_DIR / "gateway.json"


#: addresses that answer with something other than a model
BLOCKED_HOSTS = {
    "metadata", "metadata.google.internal", "instance-data",
    "169.254.169.254", "0.0.0.0", "255.255.255.255",
}

#: schemes the gateway will speak
ALLOWED_SCHEMES = ("http", "https")


def validate_base_url(url: str, *, allow_private: bool = True) -> str:
    """Refuse endpoints that are not a model server.

    The gateway makes outbound requests to whatever is registered, so a base URL
    is an SSRF surface. Loopback and private ranges stay allowed -- that is where
    Ollama, vLLM and llama.cpp live, and blocking them would break the main use
    case. What is refused: non-http schemes, credentials in the URL, the cloud
    metadata addresses, and link-local space.

    This is a check on the URL as written. A hostname that resolves somewhere
    else later (DNS rebinding) is not covered; the documented trust model is that
    you register endpoints you control.
    """
    if not url or not isinstance(url, str):
        raise ValueError("base_url is required")
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme not in ALLOWED_SCHEMES:
        raise ValueError("base_url must be http:// or https://")
    if parts.username or parts.password:
        raise ValueError("base_url must not contain credentials")
    host = (parts.hostname or "").strip().lower()
    if not host:
        raise ValueError("base_url has no host")
    if host in BLOCKED_HOSTS:
        raise ValueError(f"{host} is not a model endpoint")

    def check_ip(ip: ipaddress._BaseAddress) -> None:
        if str(ip) in BLOCKED_HOSTS:
            raise ValueError(f"{ip} is a cloud metadata address")
        if ip.is_loopback:                       # ::1 and 127.0.0.0/8: the point
            return
        if ip.is_link_local or ip.is_multicast or ip.is_reserved:
            raise ValueError(f"{ip} is not a reachable model endpoint")
        if not allow_private and ip.is_private:
            raise ValueError(f"{ip} is private; set allow_private to permit it")

    try:
        check_ip(ipaddress.ip_address(host))
        return url
    except ValueError as exc:
        if "is not" in str(exc) or "private" in str(exc):
            raise
    # a hostname: resolve it now and check what it points at
    try:
        infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return url            # unresolvable is fine here; the probe will report it
    for info in infos:
        check_ip(ipaddress.ip_address(info[4][0]))
    return url


@dataclass
class ModelEntry:
    """One callable endpoint."""

    alias: str                       # what routing rules refer to: "qwen"
    model: str                       # what the upstream calls it: "qwen3:4b"
    base_url: str                    # http://localhost:11434/v1
    provider: str = "openai"         # ollama | vllm | openai | transformers
    api_key_env: str = ""            # env var holding the key, never the key
    context: int = 0                 # tokens, 0 = unknown
    notes: str = ""

    def __post_init__(self) -> None:
        # every entry is checked, wherever it was constructed
        validate_base_url(self.base_url)

    @property
    def chat_url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    @property
    def models_url(self) -> str:
        return self.base_url.rstrip("/") + "/models"

    def headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if key:
            h["Authorization"] = f"Bearer {key}"
        return h

    def public(self) -> dict[str, Any]:
        """What is safe to show or store: never the key, only its variable."""
        d = asdict(self)
        d["key_configured"] = bool(self.api_key_env and os.environ.get(self.api_key_env))
        return d


@dataclass
class Registry:
    models: list[ModelEntry] = field(default_factory=list)
    gateway_key: str = ""            # what agents send as their API key

    # -- persistence --------------------------------------------------------
    @classmethod
    def load(cls, path: Path | None = None) -> "Registry":
        p = path or REGISTRY_PATH
        if not p.is_file():
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        models = [ModelEntry(**m) for m in raw.get("models", []) if isinstance(m, dict)]
        return cls(models=models, gateway_key=raw.get("gateway_key", ""))

    def save(self, path: Path | None = None) -> None:
        p = path or REGISTRY_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"models": [asdict(m) for m in self.models], "gateway_key": self.gateway_key}
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # -- lookup -------------------------------------------------------------
    def get(self, alias: str) -> ModelEntry | None:
        for m in self.models:
            if m.alias == alias:
                return m
        return None

    def aliases(self) -> list[str]:
        return [m.alias for m in self.models]

    def add(self, entry: ModelEntry) -> ModelEntry:
        existing = self.get(entry.alias)
        if existing:
            self.models[self.models.index(existing)] = entry
        else:
            self.models.append(entry)
        return entry

    def remove(self, alias: str) -> bool:
        m = self.get(alias)
        if not m:
            return False
        self.models.remove(m)
        return True

    # -- health -------------------------------------------------------------
    def probe(self, alias: str, timeout: float = 3.0) -> dict[str, Any]:
        """Is this endpoint answering, and does it list the model we expect?

        Deliberately shallow: one GET to /models. Anything more costs money on a
        hosted provider and tells us little.
        """
        m = self.get(alias)
        if not m:
            return {"alias": alias, "ok": False, "error": "not registered"}
        started = time.perf_counter()
        try:
            req = urllib.request.Request(m.models_url, headers=m.headers())
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = json.loads(r.read().decode("utf-8", "replace"))
            ids = [d.get("id", "") for d in body.get("data", [])]
            return {
                "alias": alias,
                "ok": True,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "models_listed": len(ids),
                "has_expected_model": m.model in ids if ids else None,
                "key_configured": bool(m.api_key_env and os.environ.get(m.api_key_env)),
            }
        except urllib.error.HTTPError as exc:
            return {"alias": alias, "ok": False, "error": f"HTTP {exc.code}",
                    "hint": "check the key and the base_url"}
        except Exception as exc:                      # noqa: BLE001 - report, never raise
            return {"alias": alias, "ok": False, "error": f"{type(exc).__name__}: {exc}",
                    "hint": "is the server running, and is base_url right?"}
