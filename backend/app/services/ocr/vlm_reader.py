"""Read the printed text of an ad picture with a self-hosted vision-language model (VLM).

The VLM runs on our own machine instead of a cloud API: Ollama on the laptop, or vLLM on a free
Colab/Kaggle GPU. Both serve the OpenAI chat API, so one client covers every model:

  VLM_PROMPT=transcribe       general VLMs (Qwen3-VL, Gemma 4, MiniCPM-V): copy every printed line
  VLM_PROMPT=paddleocr_vl     PaddleOCR-VL served by vLLM: the model's own "OCR:" task prompt
  VLM_PROMPT=nemotron_parse   NVIDIA Nemotron Parse served by vLLM: its task tokens; tags are stripped

The reply is plain text, not JSON: small local models break JSON on Bangla (stray backslashes), and the
claim extractor only needs the text. The extractor still accepts only words found in this text.
"""
from __future__ import annotations

import base64
import io
import re
import time
from pathlib import Path

from app.config import get_settings
from app.services.ocr.base import OcrOutput, OcrProvider

TRANSCRIBE_PROMPT = """Copy all the text printed in this health-product advertisement image, exactly as printed.
Rules:
- Copy every readable piece of text: headlines, claim lines, icon labels, badges, readable pack or label text,
  prices, offers, phone numbers, websites.
- Keep the language and spelling as printed: Bangla stays Bangla, English stays English. Do not translate,
  correct, shorten, summarise or explain.
- Write one printed line per output line, top to bottom, then left to right.
- Never add words that are not printed. Skip text that is too small or blurred to read; do not guess it.
- Leave out watermarks of websites the image was posted on (for example "POSTED ON BIKROY").
Reply with the copied lines only: no title, no notes, no Markdown."""

# Task prompts from the model cards (PaddleOCR-VL-1.5, NVIDIA-Nemotron-Parse-2.0).
PADDLE_PROMPT = "OCR:"
NEMOTRON_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"

STYLES = ("transcribe", "paddleocr_vl", "nemotron_parse")

_TAG = re.compile(r"<[^<>\n]{1,80}>")  # <x_0.12>, <class_Text>, </s>, <predict_bbox> ...
_MD = re.compile(r"^\s*(?:#{1,6}\s+|[-*•]\s+|\d+[.)]\s+)")  # markdown heading / bullet markers
_PREAMBLE = re.compile(r"^(here is|here are|the text|text in the image|transcription)\b.*:\s*$", re.IGNORECASE)


def image_b64(path: Path, max_side: int = 1600) -> str:
    """The picture as base64 PNG, at most max_side pixels on its long side.
    Re-encoding means every server can read it (Ollama does not take every .webp), and the size cap keeps
    a 2048 px ad from filling a 6 GB GPU with image tokens."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if max_side and max(im.size) > max_side:
            k = max_side / max(im.size)
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def is_ollama(base_url: str) -> bool:
    return ":11434" in base_url or "ollama" in base_url.lower()


def clean_reply(text: str, style: str) -> str:
    """Plain lines from a model reply: drop code fences, layout tags, markdown markers, chatty first lines."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"```[a-zA-Z]*", "", text)
    if style == "nemotron_parse":
        text = _TAG.sub("\n", text)
    lines = []
    for line in text.split("\n"):
        line = _MD.sub("", line).replace("**", "").replace("|", " ").strip()
        if not line or set(line) <= set("-:= "):  # empty or a markdown table rule
            continue
        if not lines and _PREAMBLE.match(line):
            continue
        lines.append(re.sub(r"\s{2,}", " ", line))
    return "\n".join(collapse_loops(lines))


MAX_LINES = 150  # far more than any ad prints; a longer reply is a generation loop
_REPEAT_IN_LINE = re.compile(r"(\S.{1,60}?)(?:\s*\1){3,}")


def collapse_loops(lines: list[str], max_same: int = 3) -> list[str]:
    """Cut the runaway repetition small VLMs fall into: a phrase repeated 4+ times inside a line is kept once,
    a line seen more than max_same times is dropped after that, and the reply stops at MAX_LINES lines.
    Real ads repeat a name a few times (box, bottle, footer), so up to max_same copies are kept."""
    seen: dict[str, int] = {}
    out = []
    for line in lines:
        line = _REPEAT_IN_LINE.sub(r"\1", line)
        seen[line] = seen.get(line, 0) + 1
        if seen[line] > max_same:
            continue
        out.append(line)
        if len(out) >= MAX_LINES:
            break
    return out


class VlmReader:
    """One chat call per picture to a VLM server.

    api="ollama" uses Ollama's own /api/chat, where thinking is switched off with think=false and the
    picture goes in "images" (the most reliable route for Qwen3-VL). api="openai" uses the OpenAI chat API
    (vLLM, LM Studio, or Ollama's /v1). api="auto" picks ollama for an Ollama address (port 11434).
    """

    def __init__(self, *, base_url: str, api_key: str, model: str, style: str = "transcribe",
                 timeout: float = 600.0, max_tokens: int = 4096, reasoning_effort: str = "none",
                 api: str = "auto", max_image_side: int = 1600, repeat_penalty: float = 1.15,
                 num_ctx: int = 8192, client=None, http=None) -> None:
        if style not in STYLES:
            raise ValueError(f"VLM_PROMPT must be one of {', '.join(STYLES)}, not {style!r}")
        self.model, self.style, self.max_tokens = model, style, max_tokens
        self.reasoning_effort = reasoning_effort.strip()
        self.base_url, self.max_image_side, self.repeat_penalty = base_url, max_image_side, repeat_penalty
        self.num_ctx = num_ctx
        self.api = ("ollama" if is_ollama(base_url) else "openai") if api == "auto" else api
        if self.api not in ("ollama", "openai"):
            raise ValueError(f"VLM_API must be auto, ollama or openai, not {api!r}")
        if self.api == "ollama":
            import httpx

            self.http = http or httpx.Client(timeout=timeout)
            self.client = None
            return
        if client is None:
            import openai

            client = openai.OpenAI(api_key=api_key or "none", base_url=base_url, timeout=timeout, max_retries=1)
        self.client = client

    @property
    def prompt(self) -> str:
        return {"transcribe": TRANSCRIBE_PROMPT, "paddleocr_vl": PADDLE_PROMPT}.get(self.style, NEMOTRON_PROMPT)

    def messages(self, path: Path) -> list[dict]:
        url = "data:image/png;base64," + image_b64(Path(path), self.max_image_side)
        return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": self.prompt}]}]

    def _ollama_root(self) -> str:
        return re.sub(r"/v1/?$", "", self.base_url.rstrip("/"))

    def _read_ollama(self, path: Path) -> tuple[str, str, str]:
        """(answer, thinking, done_reason) from Ollama's /api/chat with thinking off."""
        body = {
            "model": self.model, "stream": False, "think": False,
            "messages": [{"role": "user", "content": self.prompt,
                          "images": [image_b64(Path(path), self.max_image_side)]}],
            "options": {"temperature": 0, "num_predict": self.max_tokens, "repeat_penalty": self.repeat_penalty,
                        "repeat_last_n": 256, "num_ctx": self.num_ctx},
        }
        url = self._ollama_root() + "/api/chat"
        try:
            r = self.http.post(url, json=body)
        except Exception as exc:
            if type(exc).__name__ in ("ConnectError", "ConnectTimeout"):
                raise RuntimeError(f"No Ollama server answers at {self._ollama_root()}. Start Ollama.") from exc
            raise
        if r.status_code == 404:
            raise RuntimeError(f"Ollama does not have model {self.model!r}. Run: ollama pull {self.model}")
        if r.status_code == 400 and "think" in r.text.lower():  # a model without a thinking switch
            body.pop("think")
            r = self.http.post(url, json=body)
        if r.status_code >= 400:
            raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:300]}")
        data = r.json()
        msg = data.get("message") or {}
        return msg.get("content") or "", msg.get("thinking") or "", str(data.get("done_reason", ""))

    def read(self, path: Path) -> OcrOutput:
        t0 = time.time()
        if self.api == "ollama":
            raw, thought, reason = self._read_ollama(path)
            return self._output(raw, thought, reason, t0)
        kw = dict(model=self.model, messages=self.messages(path), temperature=0, max_tokens=self.max_tokens)
        if self.reasoning_effort:
            kw["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        try:
            try:
                reply = self.client.chat.completions.create(**kw)
            except Exception as exc:  # a server that does not know reasoning_effort: ask once more without it
                if "extra_body" not in kw or getattr(exc, "status_code", None) != 400:
                    raise
                kw.pop("extra_body")
                self.reasoning_effort = ""
                reply = self.client.chat.completions.create(**kw)
        except Exception as exc:
            if type(exc).__name__ == "APIConnectionError":
                raise RuntimeError(f"No VLM server answers at {getattr(self.client, 'base_url', 'VLM_BASE_URL')}. "
                                   "Start Ollama (or the vLLM server) and check VLM_BASE_URL.") from exc
            if getattr(exc, "status_code", None) == 404:
                raise RuntimeError(f"The VLM server does not have model {self.model!r}. "
                                   f"With Ollama run: ollama pull {self.model}") from exc
            raise
        choice = reply.choices[0]
        extra = getattr(choice.message, "model_extra", None) or {}
        thought = extra.get("reasoning") or extra.get("reasoning_content") or ""
        return self._output(choice.message.content or "", thought, getattr(choice, "finish_reason", None), t0)

    def _output(self, raw: str, thought: str, reason, t0: float) -> OcrOutput:
        text = clean_reply(raw, self.style)
        if not text:
            why = f"finish_reason={reason}"
            if thought:
                why += f", {len(thought)} characters of hidden thinking and no answer"
            raise RuntimeError(f"{self.model} returned no text ({why}). If it is a thinking model, keep "
                               "VLM_REASONING_EFFORT=none, raise VLM_MAX_TOKENS, or use an instruct model.")
        return OcrOutput(provider="vlm", raw_text=raw, cleaned_text=text, average_confidence=None,
                         extra={"model": self.model, "prompt": self.style, "seconds": round(time.time() - t0, 1)})


def vlm_from_settings() -> VlmReader:
    s = get_settings()
    return VlmReader(base_url=s.vlm_base_url, api_key=s.vlm_api_key, model=s.vlm_model, style=s.vlm_prompt,
                     timeout=s.vlm_timeout_seconds, max_tokens=s.vlm_max_tokens,
                     reasoning_effort=s.vlm_reasoning_effort, api=s.vlm_api, max_image_side=s.vlm_max_image_side,
                     repeat_penalty=s.vlm_repeat_penalty,
                     num_ctx=s.llm_num_ctx)  # same window as the text model, so one loaded copy serves both


class VlmOcrProvider(OcrProvider):
    """The VLM as a website OCR engine: OCR_PRIMARY_PROVIDER=vlm."""

    name = "vlm"

    def available(self) -> bool:
        s = get_settings()
        return bool(s.vlm_base_url and s.vlm_model)

    def unavailable_reason(self) -> str | None:
        return None if self.available() else "set VLM_BASE_URL and VLM_MODEL in .env"

    def recognize(self, image_path: Path) -> OcrOutput:
        return vlm_from_settings().read(image_path)
