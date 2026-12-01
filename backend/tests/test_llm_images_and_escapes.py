"""LLM client: an image can be sent with a call (Gemini reads ad pictures), and a reply with a stray
backslash before a Bangla letter (laptop, 2026-12-01: "invalid escape" on two ads) is still accepted."""
import json

import httpx
from pydantic import BaseModel

from app.services.llm.client import GeminiNativeClient, OpenAICompatibleLlm, _Reply


class Lines(BaseModel):
    lines: list[str]


class Recorder:
    def __init__(self, reply: str) -> None:
        self.reply, self.sent = reply, []
        self.chat = self.completions = self

    def create(self, *, messages, **_):
        self.sent.append(messages)
        return _Reply(self.reply)


def test_stray_backslash_before_a_bangla_letter_is_dropped():
    rec = Recorder('{"lines": ["ডায়\\া-টেব", "line \\"two\\""]}')
    out = OpenAICompatibleLlm(api_key="k", base_url="u", model="m", client=rec).parse("s", "u", Lines)
    assert out.lines == ["ডায়া-টেব", 'line "two"'] and len(rec.sent) == 1  # no second call needed


def test_parse_image_sends_the_picture_as_a_data_url(tmp_path):
    img = tmp_path / "g001.webp"
    img.write_bytes(b"RIFF....WEBP")
    rec = Recorder('{"lines": ["রক্তে শর্করার মাত্রা কমাবে"]}')
    out = OpenAICompatibleLlm(api_key="k", base_url="u", model="m", client=rec).parse_image("s", "copy", img, Lines)
    assert out.lines == ["রক্তে শর্করার মাত্রা কমাবে"]
    text, picture = rec.sent[0][1]["content"]
    assert text["type"] == "text" and text["text"].startswith("copy")
    assert picture["image_url"]["url"].startswith("data:image/webp;base64,")


def test_native_gemini_client_sends_the_picture_as_inline_data(tmp_path):
    img = tmp_path / "g002.png"
    img.write_bytes(b"\x89PNG....")
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"lines": ["ok"]}'}]}}]})

    native = GeminiNativeClient(api_key="AQ.test", http=httpx.Client(transport=httpx.MockTransport(handler)))
    out = OpenAICompatibleLlm(api_key="k", base_url="u", model="m", client=native).parse_image("s", "copy", img, Lines)
    assert out.lines == ["ok"]
    parts = bodies[0]["contents"][0]["parts"]
    assert parts[0]["text"].startswith("copy") and parts[1]["inline_data"]["mime_type"] == "image/png"
