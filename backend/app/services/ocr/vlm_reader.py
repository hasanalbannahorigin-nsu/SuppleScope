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

import re
import time
from pathlib import Path

from app.config import get_settings
from app.services.llm.client import image_part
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
    return "\n".join(lines)


class VlmReader:
    """One chat call per picture to an OpenAI-compatible VLM server."""

    def __init__(self, *, base_url: str, api_key: str, model: str, style: str = "transcribe",
                 timeout: float = 600.0, max_tokens: int = 4096, client=None) -> None:
        if style not in STYLES:
            raise ValueError(f"VLM_PROMPT must be one of {', '.join(STYLES)}, not {style!r}")
        self.model, self.style, self.max_tokens = model, style, max_tokens
        if client is None:
            import openai

            client = openai.OpenAI(api_key=api_key or "none", base_url=base_url, timeout=timeout, max_retries=1)
        self.client = client

    def messages(self, path: Path) -> list[dict]:
        if self.style == "transcribe":
            return [{"role": "user", "content": [image_part(Path(path)), {"type": "text", "text": TRANSCRIBE_PROMPT}]}]
        prompt = PADDLE_PROMPT if self.style == "paddleocr_vl" else NEMOTRON_PROMPT
        return [{"role": "user", "content": [image_part(Path(path)), {"type": "text", "text": prompt}]}]

    def read(self, path: Path) -> OcrOutput:
        t0 = time.time()
        try:
            reply = self.client.chat.completions.create(
                model=self.model, messages=self.messages(path), temperature=0, max_tokens=self.max_tokens,
            )
        except Exception as exc:
            if type(exc).__name__ == "APIConnectionError":
                raise RuntimeError(f"No VLM server answers at {getattr(self.client, 'base_url', 'VLM_BASE_URL')}. "
                                   "Start Ollama (or the vLLM server) and check VLM_BASE_URL.") from exc
            if getattr(exc, "status_code", None) == 404:
                raise RuntimeError(f"The VLM server does not have model {self.model!r}. "
                                   f"With Ollama run: ollama pull {self.model}") from exc
            raise
        raw = reply.choices[0].message.content or ""
        text = clean_reply(raw, self.style)
        return OcrOutput(provider="vlm", raw_text=raw, cleaned_text=text, average_confidence=None,
                         extra={"model": self.model, "prompt": self.style, "seconds": round(time.time() - t0, 1)})


def vlm_from_settings() -> VlmReader:
    s = get_settings()
    return VlmReader(base_url=s.vlm_base_url, api_key=s.vlm_api_key, model=s.vlm_model, style=s.vlm_prompt,
                     timeout=s.vlm_timeout_seconds, max_tokens=s.vlm_max_tokens)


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
