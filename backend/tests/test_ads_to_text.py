"""scripts/ads_to_text.py: group card images, resume after a stop, stop at once on the Gemini daily limit."""
import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.services.llm.client import QuotaExhausted
from app.services.ocr.base import OcrOutput

spec = importlib.util.spec_from_file_location("ads_to_text", Path(__file__).resolve().parents[1] / "scripts" / "ads_to_text.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

TEXT = {"111": "ডায়াবেটিস নিয়ন্ত্রণ করে", "222": "ওজন কমায়", "333": "চুল পড়া কমায়"}


class FakeLlm:
    model = "fake"

    def __init__(self, quota_on=None):
        self.quota_on, self.calls = quota_on, []

    def parse(self, system, user, schema, *, counter=None):
        text = user.split(">\n", 1)[1].split("\n</", 1)[0]
        self.calls.append(schema.__name__)
        if schema.__name__ == "_Cleaned":
            return schema(text=text, edits=[])
        if self.quota_on and self.quota_on in text:
            raise QuotaExhausted("Gemini daily request limit used up")
        return schema.model_validate({"claims": [{"text": text, "claim_type": "TREATMENT", "evidence": text}]})


def fake_ocr(path: Path) -> OcrOutput:
    return OcrOutput(provider="tesseract", raw_text=TEXT[path.stem.split("_")[0]], cleaned_text=TEXT[path.stem.split("_")[0]],
                     average_confidence=0.9)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for name in ("111.png", "222_2.jpg", "222_1.jpg", "333.PNG", "ads_list.csv"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    real = mod.ocr_ad
    monkeypatch.setattr(mod, "ocr_ad", lambda ad_id, images, ocr=None: real(ad_id, images, fake_ocr))
    return tmp_path


def _summary(folder):
    with (folder / "out" / "summary.csv").open(encoding="utf-8-sig") as fh:
        return {r["ad_id"]: r for r in csv.DictReader(fh)}


def test_cards_of_one_ad_are_grouped_in_order(folder):
    ads = mod.group_images(folder)
    assert list(ads) == ["111", "222", "333"]
    assert [p.name for p in ads["222"]] == ["222_1.jpg", "222_2.jpg"]


def test_quota_stops_at_once_and_the_next_run_resumes(folder, monkeypatch):
    monkeypatch.setattr(mod, "llm_from_settings", lambda: FakeLlm(quota_on="ওজন"))
    mod.main([str(folder)])
    out = folder / "out"
    assert (out / "111_ad_extraction.json").exists()
    assert not (out / "222_ad_extraction.json").exists() and not (out / "333_ad_extraction.json").exists()  # stopped at 222
    assert set(_summary(folder)) == {"111"}

    llm = FakeLlm()
    monkeypatch.setattr(mod, "llm_from_settings", lambda: llm)
    mod.main([str(folder)])
    rows = _summary(folder)
    assert set(rows) == {"111", "222", "333"} and all(r["status"] == "done" for r in rows.values())
    assert rows["222"]["images"] == "2" and rows["222"]["claims"] == "1"
    assert llm.calls.count("_Extraction") == 2  # 111 was not done again


def test_research_cut_by_the_daily_limit_is_not_saved(folder):
    out = folder / "out"
    out.mkdir()

    def research(ad, llm):
        return SimpleNamespace(budget=SimpleNamespace(exhausted_reason="llm_daily_quota"))

    with pytest.raises(QuotaExhausted):
        mod.process("111", [folder / "111.png"], out, llm=FakeLlm(), research=True, ocr=fake_ocr, research_fn=research)
    assert (out / "111_ad_extraction.json").exists() and not (out / "111_dossier.json").exists()
    assert not mod.is_done(out, "111", research=True) and mod.is_done(out, "111", research=False)
