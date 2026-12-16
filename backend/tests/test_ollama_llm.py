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


def test_default_no_grammar_shape_in_prompt_nukta_split():
    http = FakeHttp([ok('{"name": "সিজিয়াম", "count": 2}')])
    client = OllamaChatClient(base_url="http://localhost:11434/v1", num_ctx=8192, http=http)
    llm = OpenAICompatibleLlm(api_key="ollama", base_url="", model="qwen3:4b-instruct-2507", client=client)
    assert llm.local
    out = llm.parse("sys", "ডায়বিডেক্স", Item)
    assert out.name == "সিজি\u09dfাম" and out.count == 2  # reply joined back to the single code point
    body = http.bodies[0]
    assert http.urls[0] == "http://localhost:11434/api/chat"
    assert body["think"] is False and "format" not in body
    assert body["options"]["num_ctx"] == 8192 and body["options"]["num_predict"] == 4096
    user = body["messages"][1]["content"]
    assert "\u09df" not in user and "\u09af\u09bc" in user
    assert '{"name": "...", "count": 0}' in user and "JSON schema" not in user


def test_schema_format_when_asked():
    http = FakeHttp([ok('{"name": "a", "count": 1}')])
    llm = OpenAICompatibleLlm(api_key="x", base_url="", model="m", client=OllamaChatClient(
        base_url="http://localhost:11434", json_format="schema", http=http))
    llm.parse("s", "u", Item)
    assert http.bodies[0]["format"]["properties"]["count"]["type"] == "integer"


def test_schema_refused_falls_back_to_json_mode():
    http = FakeHttp([FakeResp(500, text="failed to load grammar"), ok('{"name": "a", "count": 1}')])
    llm = OpenAICompatibleLlm(api_key="x", base_url="", model="m",
                              client=OllamaChatClient(base_url="http://localhost:11434", json_format="schema", http=http))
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


def test_extract_prompt_example_only_for_local():
    from app.services.extraction.grounded import EXAMPLE_AD, extract_prompt

    assert EXAMPLE_AD not in extract_prompt("লেখা", local=False)
    local = extract_prompt("লেখা", local=True)
    assert EXAMPLE_AD in local and local.rstrip().endswith("লেখা\n</ad_text>")


def test_effect_word_filter_and_empty_fields():
    from app.services.extraction.grounded import _Extraction, has_effect_word

    assert not has_effect_word("ক্লান্ত লাগে") and not has_effect_word("দুর্বল হাড়") and not has_effect_word("একটি কাঠের চিরুনি")
    assert has_effect_word("হাড় মজবুত করে") and has_effect_word("কোন পার্শ্বপ্রতিক্রিয়া নেই") and has_effect_word("Supports heart health")
    ex = _Extraction.model_validate({"product_name": {"value": "", "evidence": ""},
                                     "manufacturer": {"name": None, "phone": {"value": "", "evidence": ""}},
                                     "usage": [{"evidence": ""}], "claims": [{"text": "", "claim_type": "OTHER", "evidence": ""}]})
    assert ex.product_name is None and ex.manufacturer.phone is None and not ex.usage and not ex.claims
