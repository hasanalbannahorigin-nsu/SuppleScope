"""Read the printed text of an ad image with a vision LLM (free Gemini Flash works).

Designed ads put styled Bangla on coloured backgrounds and in icon boxes, where Tesseract misses many
lines. The model is asked to copy what is printed, line by line, and nothing else. The claim extractor
still accepts only words found in this text, so a claim cannot appear unless its words were read here.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from app.services.ocr.base import OcrOutput

READ_SYSTEM = """You copy the text printed in a health-product advertisement image, exactly as printed.
Rules:
- Copy every piece of readable text: headlines, claim lines, icon labels, badges, readable pack or label text,
  prices, offers, phone numbers, websites.
- Keep the language and spelling as printed: Bangla stays Bangla, English stays English. Do not translate,
  correct, shorten, summarise or explain.
- One printed line per entry, top to bottom, then left to right.
- Never add words that are not printed. Skip text that is too small or blurred to read; do not guess it.
- Leave out watermarks of websites the image was posted on (for example "POSTED ON BIKROY")."""


class _Transcript(BaseModel):
    lines: list[str] = Field(description="The printed lines, top to bottom, exactly as printed")


def read_image_text(llm, path: Path) -> OcrOutput:
    """One LLM call. Raises QuotaExhausted on the daily limit, like any other call."""
    t = llm.parse_image(READ_SYSTEM, "Copy the text printed in this advertisement image.", Path(path), _Transcript)
    text = "\n".join(line.strip() for line in t.lines if line.strip())
    return OcrOutput(provider="llm_vision", raw_text=text, cleaned_text=text, average_confidence=None,
                     extra={"model": getattr(llm, "model", None)})
