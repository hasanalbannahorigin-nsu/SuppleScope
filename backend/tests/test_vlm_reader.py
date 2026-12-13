"""Self-hosted VLM reader: prompts per model, reply clean-up, ads_to_text --reader vlm, compare_readers scores."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.services.ocr.vlm_reader import NEMOTRON_PROMPT, VlmReader, clean_reply, image_b64


class FakeClient:
    def __init__(self, reply):
        self.reply, self.sent = reply, []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.sent.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


@pytest.fixture
def img(tmp_path):
    from PIL import Image

    p = tmp_path / "g001.webp"
    Image.new("RGB", (3000, 1000), "white").save(p)
    return p


def test_transcribe_sends_image_and_cleans_reply(img):
    client = FakeClient("Here is the text:\n```\n## ডায়াবেটিস নিয়ন্ত্রণ করে\n- **১০০% প্রাকৃতিক**\n\n```")
    out = VlmReader(base_url="x", api_key="", model="qwen3-vl:8b", client=client).read(img)
    assert out.cleaned_text == "ডায়াবেটিস নিয়ন্ত্রণ করে\n১০০% প্রাকৃতিক"
    content = client.sent[0]["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert client.sent[0]["temperature"] == 0
    assert out.provider == "vlm" and out.extra["model"] == "qwen3-vl:8b"


def test_nemotron_prompt_and_tags_removed(img):
    reply = "<x_0.1><y_0.2>ওজন কমায়<x_0.5><y_0.3><class_Text><x_0.1><y_0.4>চুল পড়া কমায়<x_0.9><y_0.5><class_Title>"
    client = FakeClient(reply)
    out = VlmReader(base_url="x", api_key="", model="nvidia/NVIDIA-Nemotron-Parse-2.0", style="nemotron_parse",
                    client=client).read(img)
    assert out.cleaned_text == "ওজন কমায়\nচুল পড়া কমায়"
    assert client.sent[0]["messages"][0]["content"][1]["text"] == NEMOTRON_PROMPT


def test_paddle_prompt(img):
    client = FakeClient("ওজন কমায়")
    VlmReader(base_url="x", api_key="", model="PaddleOCR-VL-1.5", style="paddleocr_vl", client=client).read(img)
    assert client.sent[0]["messages"][0]["content"][1]["text"] == "OCR:"


def test_unknown_prompt_style():
    with pytest.raises(ValueError):
        VlmReader(base_url="x", api_key="", model="m", style="json", client=FakeClient(""))


def test_markdown_table_rows_become_text():
    assert clean_reply("| উপাদান | পরিমাণ |\n|---|---|\n| যষ্টিমধু | ৫ গ্রাম |", "transcribe") == \
        "উপাদান পরিমাণ\nযষ্টিমধু ৫ গ্রাম"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ads_to_text_reads_with_vlm(tmp_path, monkeypatch):
    mod = _load("ads_to_text")
    (tmp_path / "g001.png").write_text("x", encoding="utf-8")

    class Vlm:
        model = "qwen3-vl:4b"

        def read(self, p):
            from app.services.ocr.base import OcrOutput
            return OcrOutput(provider="vlm", raw_text="ওজন কমায়", cleaned_text="ওজন কমায়", average_confidence=None)

    class Llm:
        model = "fake"

        def parse(self, system, user, schema, *, counter=None):
            assert schema.__name__ != "_Cleaned"  # no OCR clean-up call for a vision model's copy
            return schema.model_validate({"claims": [{"text": "ওজন কমায়", "claim_type": "TREATMENT", "evidence": "ওজন কমায়"}]})

    monkeypatch.setattr(mod, "ocr_ad", lambda *a, **k: SimpleNamespace(full_text="tess"))
    out = tmp_path / "out"
    out.mkdir()
    row = mod.process("g001", [tmp_path / "g001.png"], out, llm=Llm(), research=False, reader="vlm", vlm=Vlm())
    assert row["status"] == "done" and row["claims"] == 1
    assert (out / "g001_ocr.txt").read_text(encoding="utf-8") == "ওজন কমায়"
    assert (out / "g001_tesseract.txt").read_text(encoding="utf-8") == "tess"


def test_compare_readers_scores_gold_text_and_texts_folder(tmp_path):
    mod = _load("compare_readers")
    gold = mod.load_gold()
    g = gold["r01_saduri"]
    perfect = mod.score(g, "\n".join(g["transcript_lines"]))
    assert perfect["cer"] == 0 and perfect["word_recall"] == 1 and perfect["claim_recall"] == 1
    half = mod.score(g, "\n".join(g["transcript_lines"][:6]))
    assert half["word_precision"] == 1 and half["word_recall"] < 0.6 and half["claim_recall"] < 1
    assert mod.score(g, "")["claim_recall"] == 0

    texts = tmp_path / "texts" / "paddleocr-vl-1.5"
    texts.mkdir(parents=True)
    (texts / "r01_saduri.txt").write_text("\n".join(g["transcript_lines"]), encoding="utf-8")
    (texts / "seconds.json").write_text('{"r01_saduri": 2.5}', encoding="utf-8")
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    mod.main([str(imgs), "--readers", "none", "--texts", str(tmp_path / "texts")])
    summary = (imgs / "reader_compare" / "summary.md").read_text(encoding="utf-8")
    assert "| paddleocr-vl-1.5 | 1/1 | 0.000 | 0.000 |" in summary and "| 2.5 |" in summary


def test_compare_readers_typed_gold_dir_with_cards(tmp_path):
    mod = _load("compare_readers")
    gold_dir = tmp_path / "gold_text"
    gold_dir.mkdir()
    (gold_dir / "g001.txt").write_text("﻿ডায়াবেটিস নিয়ন্ত্রণ করে\n\nঅর্ডার করতে কল করুন\n", encoding="utf-8")
    (gold_dir / "g002.txt").write_text("ওজন [?] কমায়\n[?]\n", encoding="utf-8")
    gold = mod.load_gold_dir(gold_dir)
    assert gold["g001"]["transcript_lines"] == ["ডায়াবেটিস নিয়ন্ত্রণ করে", "অর্ডার করতে কল করুন"]
    assert gold["g002"]["transcript_lines"] == ["ওজন কমায়"]

    pics = tmp_path / "ads_raw"
    pics.mkdir()
    for name in ("g001_2.png", "g001_1.png", "g002.png", "g003.png", "r01_saduri__real.jpeg"):
        (pics / name).write_bytes(b"x")
    all_gold = {**mod.load_gold(), **gold}
    found = mod.find_images([pics], all_gold)
    assert [p.name for p in found["g001"]] == ["g001_1.png", "g001_2.png"]
    assert "g003" not in found and "r01_saduri" in found

    s = mod.score(gold["g001"], "ডায়াবেটিস নিয়ন্ত্রণ করে\nঅর্ডার করতে কল করুন")
    assert s["cer"] == 0 and s["claim_recall"] == "" and s["gold"] == "gold_dir"

    texts = tmp_path / "texts" / "qwen3-vl-8b"
    texts.mkdir(parents=True)
    (texts / "g001_1.txt").write_text("ডায়াবেটিস নিয়ন্ত্রণ করে", encoding="utf-8")
    (texts / "g001_2.txt").write_text("অর্ডার করতে কল করুন", encoding="utf-8")
    (texts / "seconds.json").write_text('{"g001_1": 2.0, "g001_2": 3.0}', encoding="utf-8")
    g = mod.load_gold()["r01_saduri"]
    (texts / "r01_saduri.txt").write_text("\n".join(g["transcript_lines"]), encoding="utf-8")
    mod.main([str(pics), "--readers", "none", "--gold-dir", str(gold_dir), "--texts", str(tmp_path / "texts")])
    out = pics / "reader_compare"
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "### Typed gold ads (text only)" in summary
    assert "| qwen3-vl-8b | 1/1 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | - | 5.0 |" in summary
    assert "| qwen3-vl-8b | 2/2 | 0.000 |" in summary


def test_thinking_off_is_requested_and_empty_reply_is_an_error(img):
    class Msg(SimpleNamespace):
        pass

    class Client(FakeClient):
        def create(self, **kw):
            self.sent.append(kw)
            msg = Msg(content="", model_extra={"reasoning": "x" * 500})
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="length")])

    client = Client("")
    with pytest.raises(RuntimeError, match="hidden thinking"):
        VlmReader(base_url="x", api_key="", model="qwen3-vl:4b", client=client).read(img)
    assert client.sent[0]["extra_body"] == {"reasoning_effort": "none"}


def test_server_without_reasoning_effort_is_asked_again(img):
    class Bad(Exception):
        status_code = 400

    class Client(FakeClient):
        def create(self, **kw):
            self.sent.append(kw)
            if "extra_body" in kw:
                raise Bad("unknown field")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ওজন কমায়"))])

    client = Client("")
    out = VlmReader(base_url="x", api_key="", model="m", client=client).read(img)
    assert out.cleaned_text == "ওজন কমায়" and len(client.sent) == 2 and "extra_body" not in client.sent[1]


def test_readme_in_gold_dir_is_skipped(tmp_path):
    mod = _load("compare_readers")
    (tmp_path / "README.txt").write_text("drafts", encoding="utf-8")
    (tmp_path / "g001.txt").write_text("ওজন কমায়", encoding="utf-8")
    assert list(mod.load_gold_dir(tmp_path)) == ["g001"]


class FakeHttp:
    def __init__(self, replies):
        self.replies, self.sent = list(replies), []

    def post(self, url, json):
        self.sent.append((url, json))
        status, data = self.replies.pop(0)
        return SimpleNamespace(status_code=status, text=str(data), json=lambda: data)


def test_ollama_native_api_turns_thinking_off_and_sends_png(img):
    http = FakeHttp([(200, {"message": {"content": "ওজন কমায়", "thinking": ""}, "done_reason": "stop"})])
    reader = VlmReader(base_url="http://localhost:11434/v1", api_key="ollama", model="qwen3-vl:4b", http=http)
    assert reader.api == "ollama"
    out = reader.read(img)
    url, body = http.sent[0]
    assert url == "http://localhost:11434/api/chat" and body["think"] is False and body["stream"] is False
    import base64
    png = base64.b64decode(body["messages"][0]["images"][0])
    assert png.startswith(b"\x89PNG")
    assert out.cleaned_text == "ওজন কমায়"


def test_ollama_only_thinking_is_an_error(img):
    http = FakeHttp([(200, {"message": {"content": "", "thinking": "x" * 900}, "done_reason": "length"})])
    with pytest.raises(RuntimeError, match="hidden thinking"):
        VlmReader(base_url="http://localhost:11434/v1", api_key="", model="qwen3-vl:4b", http=http).read(img)


def test_ollama_model_without_think_switch(img):
    http = FakeHttp([(400, "model does not support thinking"), (200, {"message": {"content": "ওজন কমায়"}})])
    VlmReader(base_url="http://localhost:11434", api_key="", model="gemma3:4b", http=http).read(img)
    assert "think" not in http.sent[1][1]


def test_image_is_shrunk_to_max_side(img):
    import base64, io
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(image_b64(img, 1600))))
    assert im.size == (1600, 533)


def test_runaway_repetition_is_cut():
    from app.services.ocr.vlm_reader import MAX_LINES, collapse_loops

    looping = ["Dibedex"] * 2 + ["ওজন কমায় ওজন কমায় ওজন কমায় ওজন কমায় ওজন কমায়"] + ["ZS DISTRIBUTION"] * 40
    out = collapse_loops(looping)
    assert out.count("Dibedex") == 2 and out.count("ZS DISTRIBUTION") == 3
    assert "ওজন কমায়" in out
    assert len(collapse_loops([f"line {i}" for i in range(500)])) == MAX_LINES


def test_ollama_sends_repeat_penalty(img):
    http = FakeHttp([(200, {"message": {"content": "ওজন কমায়"}})])
    VlmReader(base_url="http://localhost:11434", api_key="", model="m", http=http).read(img)
    assert http.sent[0][1]["options"]["repeat_penalty"] == 1.15


def test_median_and_drop(tmp_path):
    mod = _load("compare_readers")
    rows = [{"reader": "a", "ad_id": f"g{i}", "error": "", "cer": c, "wer": c, "word_recall": 1, "word_precision": 1,
             "claim_recall": "", "seconds": 1} for i, c in enumerate([0.1, 0.2, 54.0])]
    table = mod.summarise(rows)
    assert "| a | 3/3 | 0.200 | 18.100 |" in table
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    (gold_dir / "g001.txt").write_text("ওজন কমায়", encoding="utf-8")
    texts = tmp_path / "texts"
    for name in ("keep", "old"):
        (texts / name).mkdir(parents=True)
        (texts / name / "g001.txt").write_text("ওজন কমায়", encoding="utf-8")
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    mod.main([str(imgs), "--readers", "none", "--gold-dir", str(gold_dir), "--texts", str(texts)])
    mod.main([str(imgs), "--readers", "none", "--gold-dir", str(gold_dir), "--drop", "old"])
    summary = (imgs / "reader_compare" / "summary.md").read_text(encoding="utf-8")
    assert "| keep |" in summary and "| old |" not in summary
