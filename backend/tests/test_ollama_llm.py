"""Local Ollama text model: native /api/chat with think off, JSON schema as format, num_ctx."""
import json

from pydantic import BaseModel

from app.services.llm.client import OllamaChatClient, OpenAICompatibleLlm, uses_ollama


class Item(BaseModel):
    name: str
    count: int


class FakeResp:
    def __init__(self, status: int, data: dict | None = None, text: str = "") -> None:
        self.status_code, self._data, self.text = status, data or {}, text or json.dumps(data or {})

    def json(self):
        return self._data


class FakeHttp:
    def __init__(self, replies):
        self.replies, self.bodies, self.urls = list(replies), [], []

    def post(self, url, json=None):
        self.urls.append(url)
        self.bodies.append(json)
        return self.replies.pop(0)


def ok(content: str, used: int = 100) -> FakeResp:
    return FakeResp(200, {"message": {"content": content}, "prompt_eval_count": used})


def test_uses_ollama():
    assert uses_ollama("ollama", "http://x")
    assert uses_ollama("openai", "http://localhost:11434/v1")
    assert not uses_ollama("openai", "https://api.openai.com/v1")
    assert not uses_ollama("gemini", "http://localhost:11434")


def test_schema_sent_as_format_and_think_off():
    http = FakeHttp([ok('{"name": "জিংক", "count": 2}')])
    client = OllamaChatClient(base_url="http://localhost:11434/v1", num_ctx=8192, http=http)
    llm = OpenAICompatibleLlm(api_key="ollama", base_url="", model="qwen3-vl:4b-instruct", client=client)
    out = llm.parse("sys", "user", Item)
    assert out.name == "জিংক" and out.count == 2
    body = http.bodies[0]
    assert http.urls[0] == "http://localhost:11434/api/chat"
    assert body["think"] is False and body["stream"] is False
    assert body["format"]["properties"]["count"]["type"] == "integer"
    assert body["options"]["num_ctx"] == 8192


def test_schema_refused_falls_back_to_json_mode():
    http = FakeHttp([FakeResp(500, text="failed to load grammar"), ok('{"name": "a", "count": 1}')])
    llm = OpenAICompatibleLlm(api_key="x", base_url="", model="m",
                              client=OllamaChatClient(base_url="http://localhost:11434", http=http))
    assert llm.parse("s", "u", Item).count == 1
    assert http.bodies[1]["format"] == "json"


def test_model_without_think_switch():
    http = FakeHttp([FakeResp(400, text='"gemma" does not support thinking'), ok('{"name": "a", "count": 1}')])
    llm = OpenAICompatibleLlm(api_key="x", base_url="", model="m",
                              client=OllamaChatClient(base_url="http://localhost:11434", http=http))
    llm.parse("s", "u", Item)
    assert "think" not in http.bodies[1]


def test_image_parts_become_images(tmp_path):
    from PIL import Image

    pic = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(pic)
    http = FakeHttp([ok('{"name": "a", "count": 1}')])
    llm = OpenAICompatibleLlm(api_key="x", base_url="", model="m",
                              client=OllamaChatClient(base_url="http://localhost:11434", http=http))
    llm.parse_image("s", "u", pic, Item)
    user = http.bodies[0]["messages"][1]
    assert isinstance(user["content"], str) and len(user["images"]) == 1


def test_full_context_warns(capsys):
    http = FakeHttp([ok('{"name": "a", "count": 1}', used=8190)])
    llm = OpenAICompatibleLlm(api_key="x", base_url="", model="m",
                              client=OllamaChatClient(base_url="http://localhost:11434", num_ctx=8192, http=http))
    llm.parse("s", "u", Item)
    assert "LLM_NUM_CTX" in capsys.readouterr().out


def test_clean_up_call_only_for_character_ocr():
    from app.services.extraction.grounded import GroundedExtractor
    from app.services.ocr.document import ocr_document_from_text

    ex = GroundedExtractor(llm=None)
    assert not ex._wants_clean(ocr_document_from_text("a", "লেখা", provider="gold_transcript"))
    assert not ex._wants_clean(ocr_document_from_text("a", "লেখা", provider="vlm"))
    assert ex._wants_clean(ocr_document_from_text("a", "লেখা", provider="tesseract"))
    assert not GroundedExtractor(llm=None, clean=False)._wants_clean(ocr_document_from_text("a", "x", provider="tesseract"))
