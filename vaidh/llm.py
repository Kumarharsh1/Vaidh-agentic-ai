"""LLM interface with call accounting and an offline deterministic fallback.

Every reasoning step goes through LLMClient.reason(). If a provider key (or a
local Ollama host) is configured, the step is sent to a real chat model and the
JSON answer is parsed. Otherwise a registered deterministic handler computes
the same structured answer locally. Counts are measured at this interface.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request

from . import config, schema

OFFLINE = {}


def register_offline(task):
    def deco(fn):
        OFFLINE[task] = fn
        return fn
    return deco


def est_tokens(text):
    if not text:
        return 0
    return max(1, int(len(str(text)) / 4))


def _fetch_json(req, waits=(2, 6)):
    """Send one model request. A busy server (500, 502, 503, 504) is retried; other errors are not."""
    for wait in (*waits, None):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            if wait is None or exc.code not in (500, 502, 503, 504):
                raise
            time.sleep(wait)


class Usage:
    def __init__(self, config_name="standard"):
        self.lock = threading.Lock()
        self.model_calls = 0
        self.tool_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.elapsed_seconds = 0.0
        self.cache_hits = 0
        self.fallbacks = 0
        self.invalid_replies = 0
        self.last_error = ""
        self.config_name = config_name
        self.model = config.model_label(config_name)
        self.cost = None
        self.cost_note = ("No monetary rate configured or free/offline inference; "
                          "report time and tokens as resource proxies.") if config.offline() else "Rate not configured"

    def snapshot(self):
        with self.lock:
            cost = self.cost
            rin = os.environ.get("VAIDH_COST_INPUT_PER_M")
            rout = os.environ.get("VAIDH_COST_OUTPUT_PER_M")
            if rin and rout:
                cost = round(self.input_tokens / 1e6 * float(rin) + self.output_tokens / 1e6 * float(rout), 6)
            return {
                "model_calls": int(self.model_calls),
                "tool_calls": int(self.tool_calls),
                "input_tokens": int(self.input_tokens),
                "output_tokens": int(self.output_tokens),
                "model": self.model,
                "elapsed_seconds": round(self.elapsed_seconds, 4),
                "cost": cost,
                "cost_currency": "USD" if cost is not None else None,
                "cost_note": self.cost_note if cost is None else "estimated from configured per-token rate",
                "cache_hits": int(self.cache_hits),
                "offline_fallbacks": int(self.fallbacks),
                "invalid_replies": int(self.invalid_replies),
                "config": self.config_name,
            }


class LLMClient:
    """Provider adapter. config_name 'standard' or 'compact' changes inference settings."""

    def __init__(self, config_name="standard", usage=None, provider=None):
        self.usage = usage or Usage(config_name)
        self.config_name = config_name
        self.provider = provider or config.resolve_provider()
        self.model = config.MODELS.get(self.provider, "offline")
        self.temperature = 0.1 if config_name == "standard" else 0.0
        self.max_tokens = 4000 if config_name == "standard" else 1500
        self.context_budget_tokens = 6000 if config_name == "standard" else 1500
        self.cache = {}

    # ---- public API ----
    def complete(self, task, payload, system=None, user=None):
        """Return a JSON-serialisable answer for one reasoning step."""
        start = time.monotonic()
        prompt_text = json.dumps(payload, ensure_ascii=False, default=str)
        with self.usage.lock:
            self.usage.model_calls += 1
            self.usage.input_tokens += est_tokens(prompt_text) + est_tokens(system or "") + 40
        cache_key = (task, prompt_text)
        if cache_key in self.cache:
            with self.usage.lock:
                self.usage.cache_hits += 1
            out = self.cache[cache_key]
        else:
            handler = OFFLINE.get(task)
            if handler is None:
                raise RuntimeError(f"No offline handler registered for task {task}")
            # The rule-based answer is the safe fallback and also defines the reply format.
            out = handler(payload, self.context_budget_tokens)
            if self.provider != "offline":
                if not system:
                    system = ("You are a careful legal-work assistant. " + schema.INSTRUCTIONS.get(task, "")
                              + "\nReply JSON must have exactly this shape: " + json.dumps(schema.describe(out, named=schema.NAMED_DICTS.get(task, ()))))
                    choices = {k: v for (t, k), v in schema.CHOICES.items() if t == task and v}
                    if choices:
                        system += "\nAllowed values: " + json.dumps(choices)
                reply = self._remote(task, payload, system, user)
                if reply is not None and schema.valid(task, out, reply):
                    out = reply
                else:
                    with self.usage.lock:
                        self.usage.fallbacks += 1
                        self.usage.invalid_replies += reply is not None
            self.cache[cache_key] = out
        with self.usage.lock:
            self.usage.output_tokens += est_tokens(json.dumps(out, ensure_ascii=False, default=str))
            self.usage.elapsed_seconds += time.monotonic() - start
        return out

    def ask(self, task, payload, instruction):
        """A model-only step with no rule-based answer. Returns None offline or on failure."""
        if self.provider == "offline":
            return None
        start = time.monotonic()
        with self.usage.lock:
            self.usage.model_calls += 1
            self.usage.input_tokens += est_tokens(json.dumps(payload, default=str)) + est_tokens(instruction) + 40
        reply = self._remote(task, payload, instruction, None)
        with self.usage.lock:
            self.usage.output_tokens += est_tokens(json.dumps(reply, default=str)) if reply else 0
            self.usage.elapsed_seconds += time.monotonic() - start
        return reply if isinstance(reply, dict) else None

    # ---- providers ----
    def _remote(self, task, payload, system, user):
        instruction = (system or "You are a careful legal-work assistant. ") + (
            "\nReturn ONLY a JSON object. Follow the requested shape and never invent source facts.")
        content = (user or "") + "\nTASK: " + task + "\nINPUT JSON:\n" + json.dumps(payload, ensure_ascii=False, default=str)
        try:
            if self.provider == "gemini":
                text = self._call_gemini(instruction, content)
            else:
                text = self._call_openai_compatible(instruction, content)
            if not text:
                return self._failed(task, "empty reply")
            text = text.strip()
            if text.startswith("```"):
                text = text.strip("`")
                if text.startswith("json"):
                    text = text[4:]
            start, end = text.find("{"), text.rfind("}")
            if start < 0 or end < 0:
                return self._failed(task, "reply was not JSON")
            return json.loads(text[start:end + 1])
        except Exception as exc:  # never crash a case on provider errors; fall back and record
            with self.usage.lock:
                self.usage.cost_note = f"provider error: {type(exc).__name__} {getattr(exc, 'code', '')}; deterministic fallback used"
            # Type and status code only: the request URL contains the API key.
            return self._failed(task, f"{type(exc).__name__} {getattr(exc, 'code', '')}".strip())

    def _failed(self, task, reason):
        with self.usage.lock:
            self.usage.last_error = reason
        print(f"[llm] {task} failed: {reason}", flush=True)
        return None

    def _call_openai_compatible(self, system, user):
        if self.provider == "ollama":
            base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            url = base + "/v1/chat/completions"
            key = "ollama"
        elif self.provider == "openai":
            url = os.environ.get("VAIDH_BASE_URL", "https://api.openai.com/v1/chat/completions")
            key = os.environ.get(config.KEYS["openai"], "")
        elif self.provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            key = os.environ.get("GROQ_API_KEY", "")
        else:
            url = "https://openrouter.ai/api/v1/chat/completions"
            key = os.environ.get("OPENROUTER_API_KEY", "")
        body = json.dumps({
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + key})
        data = _fetch_json(req)
        return data["choices"][0]["message"]["content"]

    def _call_gemini(self, system, user):
        key = os.environ.get("GEMINI_API_KEY", "")
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={key}")
        body = json.dumps({
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"parts": [{"text": user}]}],
            "generationConfig": {"temperature": self.temperature, "maxOutputTokens": self.max_tokens,
                                 "responseMimeType": "application/json"},
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        data = _fetch_json(req)
        return data["candidates"][0]["content"]["parts"][0]["text"]


def reason(client, task, payload, system=None, user=None):
    return client.complete(task, payload, system=system, user=user)
