"""One small client for any OpenAI-compatible chat API (OpenAI, Gemini, Groq, Ollama).

Every call asks for a JSON object, validates it against a Pydantic model, and
gives the model one chance to fix invalid JSON. Calls are counted against an
optional budget and spaced out for free-tier rate limits.
"""
from __future__ import annotations

import base64
import json
import logging
import mimetypes
import re
import time
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LlmError(RuntimeError):
    pass


class QuotaExhausted(LlmError):
    """The provider's daily request limit is used up. Retrying cannot help until it resets."""


def _wait_text(seconds: int) -> str:
    hours, minutes = divmod(max(1, round(seconds / 60)), 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes} min"


def daily_quota_message(text: str, model: str = "") -> str | None:
    """A short message when a 429 reply is a per-day quota (free-tier Gemini), else None.
    Per-minute limits return None: those clear up after a short wait."""
    if not re.search(r"PerDay|per day", text, flags=re.IGNORECASE):
        return None
    limit = re.search(r"limit: (\d+)", text)
    name = re.search(r"model: ([\w.\-]+)", text)
    delay = re.search(r"retryDelay\W+(\d+)s", text)
    msg = f"Gemini daily request limit used up for {name.group(1) if name else model or 'this model'}"
    if limit:
        msg += f" ({limit.group(1)} requests a day)"
    if delay:
        msg += f"; it resets in about {_wait_text(int(delay.group(1)))}"
    return msg + ". Try again then, or set another LLM_MODEL in .env."


# Bangla য় ড় ঢ় have single code points (U+09DF, U+09DC, U+09DD) that the app uses after normalising, but
# small local models (Qwen3 on Ollama) mostly saw the two-code-point form (letter + nukta) in training and
# garble the single ones ("ডা<tool_call>বিডেক্স", "সহাfoundland"). Send the two-point form, turn replies back.
_NUKTA_SPLIT = {"\u09df": "\u09af\u09bc", "\u09dc": "\u09a1\u09bc", "\u09dd": "\u09a2\u09bc"}


def split_nukta(text: str) -> str:
    for one, two in _NUKTA_SPLIT.items():
        text = text.replace(one, two)
    return text


def join_nukta(text: str) -> str:
    for one, two in _NUKTA_SPLIT.items():
        text = text.replace(two, one)
    return text


def json_shape(schema: dict) -> str:
    """A short JSON example of the schema's shape, for small models that get lost in a full JSON schema."""
    defs = schema.get("$defs", {})

    def walk(node: dict, depth: int = 0):
        if "$ref" in node:
            return walk(defs[node["$ref"].split("/")[-1]], depth)
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            return walk(options[0], depth) if options else None
        if "enum" in node:
            return "|".join(map(str, node["enum"]))
        kind = node.get("type")
        if kind == "object" and depth < 6:
            return {k: walk(v, depth + 1) for k, v in node.get("properties", {}).items()}
        if kind == "array":
            return [walk(node.get("items", {}), depth + 1)]
        if kind in ("integer", "number"):
            return 0
        if kind == "boolean":
            return False
        return "..."

    return json.dumps(walk(schema), ensure_ascii=False)


class CallCounter(Protocol):
    def charge_llm(self) -> None: ...


class JsonLlm(Protocol):
    model: str

    def parse(self, system: str, user: str, schema: type[T], *, counter: CallCounter | None = None) -> T: ...


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").strip()
        text = text.removesuffix("```").strip()
    return text


# A backslash that is not a JSON escape (e.g. a backslash before a Bangla letter). Gemini sometimes writes these.
_BAD_ESCAPE = re.compile(r'\\(?![\\"/bfnrtu])')


def _validate(schema: type[T], content: str) -> T:
    """Validate JSON; if it fails only because of stray backslashes, drop them and try once more."""
    try:
        return schema.model_validate_json(content)
    except (ValidationError, ValueError):
        fixed = _BAD_ESCAPE.sub("", content)
        if fixed == content:
            raise
        return schema.model_validate_json(fixed)


def image_part(path: Path) -> dict:
    """An OpenAI-style image content part with the image inlined as a data URL."""
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    if path.suffix.lower() == ".webp":
        mime = "image/webp"
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def _gemini_parts(content) -> list[dict]:
    if isinstance(content, str):
        return [{"text": content}]
    parts = []
    for item in content:
        if item.get("type") == "image_url":
            head, data = item["image_url"]["url"].split(",", 1)
            parts.append({"inline_data": {"mime_type": head.removeprefix("data:").split(";")[0], "data": data}})
        else:
            parts.append({"text": item.get("text", "")})
    return parts


class _Msg:
    def __init__(self, content: str) -> None:
        self.content = content


class _Choice:
    def __init__(self, content: str) -> None:
        self.message = _Msg(content)


class _Reply:
    def __init__(self, content: str) -> None:
        self.choices = [_Choice(content)]


class GeminiNativeClient:
    """Calls Gemini's own generateContent endpoint with an x-goog-api-key header.

    Newer "AQ." Gemini keys are not always accepted by the OpenAI-compatible
    endpoint (Bearer auth), but they work on the native one. This class looks
    like ``openai.OpenAI`` from the outside (``client.chat.completions.create``)
    so OpenAICompatibleLlm can use it unchanged. Enable with LLM_PROVIDER=gemini.
    """

    BASE = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, *, api_key: str, timeout: float = 120.0, max_retries: int = 2, http=None) -> None:
        import httpx

        self.api_key = api_key
        self.max_retries = max_retries
        self.http = http or httpx.Client(timeout=timeout)
        self.chat = self
        self.completions = self

    def create(self, *, model: str, messages: list[dict], temperature: float = 0, response_format=None, **_) -> _Reply:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": _gemini_parts(m["content"])}
            for m in messages if m["role"] != "system"
        ]
        body: dict = {"contents": contents, "generationConfig": {"temperature": temperature}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if response_format and response_format.get("type") == "json_object":
            body["generationConfig"]["responseMimeType"] = "application/json"
        name = model.removeprefix("models/")
        url = f"{self.BASE}/models/{name}:generateContent"
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        for attempt in range(self.max_retries + 1):
            r = self.http.post(url, json=body, headers=headers)
            if r.status_code == 429 and (quota := daily_quota_message(r.text, name)):
                raise QuotaExhausted(quota)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            if r.status_code >= 400:
                raise LlmError(f"Gemini API error {r.status_code}: {r.text[:500]}")
            data = r.json()
            try:
                parts = data["candidates"][0]["content"]["parts"]
            except (KeyError, IndexError) as exc:
                raise LlmError(f"Gemini returned no text: {json.dumps(data)[:500]}") from exc
            return _Reply("".join(p.get("text", "") for p in parts))
        raise LlmError("Gemini API kept failing")


class OllamaChatClient:
    """Calls Ollama's own /api/chat (no API key, runs on this computer).

    Better than Ollama's OpenAI-compatible /v1 for small local models: thinking is switched off
    (think=false), the reply is held to the Pydantic JSON schema (format=<schema>, Ollama's structured
    output), and the context window is set per call (num_ctx; /v1 is stuck at Ollama's small default and
    silently cuts long prompts). Looks like ``openai.OpenAI`` from the outside, like GeminiNativeClient.
    Enable with LLM_PROVIDER=ollama, or just point LLM_BASE_URL at port 11434.
    """

    def __init__(self, *, base_url: str, timeout: float = 300.0, num_ctx: int = 8192, max_tokens: int = 4096,
                 json_format: str = "none", http=None) -> None:
        import httpx

        self.root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
        self.num_ctx, self.max_tokens = num_ctx, max_tokens
        # none (default): no constrained decoding. Ollama's JSON grammar (format=json or a schema) made
        # Qwen3 garble Bangla letters and often return an all-empty object; a plain reply plus validation and
        # one correction round works better. json | schema turn the grammar back on.
        self.json_format = json_format
        self.http = http or httpx.Client(timeout=timeout)
        self.chat = self
        self.completions = self
        self.schema_ok = True  # set False if Ollama cannot turn a schema into a grammar; then plain JSON mode

    @staticmethod
    def _message(m: dict) -> dict:
        content = m["content"]
        if isinstance(content, str):
            return {"role": m["role"], "content": split_nukta(content)}
        text, images = [], []
        for item in content:
            if item.get("type") == "image_url":
                images.append(item["image_url"]["url"].split(",", 1)[1])
            else:
                text.append(item.get("text", ""))
        out = {"role": m["role"], "content": split_nukta("\n".join(text))}
        if images:
            out["images"] = images
        return out

    def _post(self, body: dict):
        try:
            return self.http.post(self.root + "/api/chat", json=body)
        except Exception as exc:
            if type(exc).__name__ in ("ConnectError", "ConnectTimeout"):
                raise LlmError(f"No Ollama server answers at {self.root}. Start Ollama (open the Ollama app).") from exc
            raise

    def create(self, *, model: str, messages: list[dict], temperature: float = 0, response_format=None,
               json_schema: dict | None = None, **_) -> _Reply:
        body: dict = {
            "model": model, "stream": False, "think": False,
            "messages": [self._message(m) for m in messages],
            "options": {"temperature": temperature, "num_ctx": self.num_ctx, "num_predict": self.max_tokens},
        }
        if self.json_format == "schema" and json_schema is not None and self.schema_ok:
            body["format"] = json_schema
        elif self.json_format in ("json", "schema"):
            body["format"] = "json"
        r = self._post(body)
        if r.status_code == 400 and "think" in r.text.lower():  # a model without a thinking switch
            body.pop("think")
            r = self._post(body)
        if r.status_code >= 400 and isinstance(body.get("format"), dict):  # schema Ollama cannot handle
            logger.warning("Ollama refused the JSON schema (%s); using plain JSON mode", r.text[:200])
            self.schema_ok = False
            body["format"] = "json"
            r = self._post(body)
        if r.status_code == 404:
            raise LlmError(f"Ollama does not have model {model!r}. Run: ollama pull {model}")
        if r.status_code >= 400:
            raise LlmError(f"Ollama error {r.status_code}: {r.text[:500]}")
        data = r.json()
        used = data.get("prompt_eval_count") or 0
        if used >= self.num_ctx - 64:
            logger.warning("prompt filled the %s-token context; Ollama cut it. Raise LLM_NUM_CTX.", self.num_ctx)
            print(f"   warning: prompt filled the {self.num_ctx}-token window and was cut; raise LLM_NUM_CTX", flush=True)
        if data.get("done_reason") == "length":
            print(f"   warning: reply hit the {self.max_tokens}-token limit (LLM_MAX_TOKENS) and was cut", flush=True)
        return _Reply(join_nukta((data.get("message") or {}).get("content") or ""))


class OpenAICompatibleLlm:
    def __init__(self, *, api_key: str, base_url: str, model: str, timeout: float = 120.0,
                 min_interval: float = 0.0, max_retries: int = 2, client=None) -> None:
        self.model = model
        self.min_interval = min_interval
        self._last = 0.0
        if client is None:
            import openai

            client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries)
        self.client = client

    @property
    def local(self) -> bool:
        """True for a small model on this computer (Ollama); callers may add worked examples to prompts."""
        return isinstance(self.client, OllamaChatClient)

    def _wait(self) -> None:
        gap = time.monotonic() - self._last
        if self._last and gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last = time.monotonic()

    # Free-tier Gemini often answers 503 "high demand" or 429 "quota" for a while.
    # Wait and try again (15s, 30s, 60s, 120s) instead of failing the whole run.
    # A used-up daily quota is the exception: it fails at once with a short QuotaExhausted.
    BUSY_STATUS = (429, 500, 502, 503, 504)
    BUSY_WAITS = (15, 30, 60, 120)

    def _create(self, messages: list[dict], schema: dict | None = None):
        extra = {"json_schema": schema} if schema is not None and isinstance(self.client, OllamaChatClient) else {}
        for wait in (*self.BUSY_WAITS, None):
            try:
                return self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0, response_format={"type": "json_object"},
                    **extra,
                )
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status == 429 and (quota := daily_quota_message(str(exc), self.model)):
                    raise QuotaExhausted(quota) from None
                if status not in self.BUSY_STATUS or wait is None:
                    raise
                logger.warning("LLM busy (HTTP %s); waiting %ss and retrying", status, wait)
                print(f"   LLM busy (HTTP {status}), waiting {wait}s and trying again...", flush=True)
                time.sleep(wait)
                self._last = time.monotonic()
        raise LlmError("unreachable")

    def parse(self, system: str, user: str, schema: type[T], *, counter: CallCounter | None = None) -> T:
        return self._parse(system, user, schema, counter=counter)

    def parse_image(self, system: str, user: str, image: Path, schema: type[T], *,
                    counter: CallCounter | None = None) -> T:
        """Like parse, with one image sent along (the model must accept images, as Gemini Flash does)."""
        return self._parse(system, user, schema, counter=counter, image=image)

    def _parse(self, system: str, user: str, schema: type[T], *, counter: CallCounter | None = None,
               image: Path | None = None) -> T:
        schema_dict = schema.model_json_schema()
        if isinstance(self.client, OllamaChatClient):  # small local model: a short example shape, not the schema
            text = (f"{user}\n\nReply with ONE JSON object only, in exactly this shape (fill in the values; use "
                    f"null or [] when the text has nothing for a field; repeat list items as needed):\n"
                    f"{json_shape(schema_dict)}")
        else:
            text = (f"{user}\n\nReply with ONE JSON object only, matching this JSON schema:\n"
                    f"{json.dumps(schema_dict, ensure_ascii=False)}")
        first = [{"type": "text", "text": text}, image_part(image)] if image is not None else text
        messages = [{"role": "system", "content": system}, {"role": "user", "content": first}]
        for attempt in range(2):
            if counter is not None:
                counter.charge_llm()
            self._wait()
            response = self._create(messages, schema_dict)
            content = _strip_fences(response.choices[0].message.content or "")
            try:
                return _validate(schema, content)
            except (ValidationError, ValueError) as exc:
                if attempt:
                    raise LlmError(f"LLM reply does not fit {schema.__name__}: {exc}") from exc
                messages += [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"That JSON is invalid: {exc}. Return the corrected JSON object only."},
                ]
        raise LlmError("unreachable")


def uses_ollama(provider: str, base_url: str) -> bool:
    """LLM_PROVIDER=ollama, or the default provider with an Ollama address (port 11434)."""
    provider = (provider or "").lower()
    return provider == "ollama" or (provider in ("", "openai", "auto") and ":11434" in (base_url or ""))


def llm_from_settings() -> OpenAICompatibleLlm | None:
    s = get_settings()
    local = uses_ollama(s.llm_provider, s.llm_base_url)
    if not s.effective_llm_key and not local:
        return None
    if local:
        client = OllamaChatClient(base_url=s.llm_base_url, timeout=s.llm_timeout_seconds, num_ctx=s.llm_num_ctx,
                                  max_tokens=s.llm_max_tokens, json_format=s.llm_json_format)
    elif s.llm_provider.lower() == "gemini":
        client = GeminiNativeClient(api_key=s.effective_llm_key, timeout=s.llm_timeout_seconds,
                                    max_retries=s.research_max_retries_per_call)
    else:
        client = None
    return OpenAICompatibleLlm(
        api_key=s.effective_llm_key or "ollama",
        base_url=s.llm_base_url,
        client=client,
        model=s.llm_model,
        timeout=s.llm_timeout_seconds,
        min_interval=s.llm_min_seconds_between_calls,
        max_retries=s.research_max_retries_per_call,
    )
