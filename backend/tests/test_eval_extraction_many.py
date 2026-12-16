import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_score_existing_extractions(tmp_path):
    gold = {"g001": {"product": "ডায়া-টেব", "ingredients": ["মেথি"], "claims": ["রক্তে শর্করার মাত্রা কমাবে", "দুর্বলতা দূর করে"]},
            "g002": {"product": "", "ingredients": [], "claims": ["১০০% প্রাকৃতিক"]}}
    gp = tmp_path / "claim_gold.json"
    gp.write_text(json.dumps(gold, ensure_ascii=False), encoding="utf-8")
    ext = tmp_path / "out"
    ext.mkdir()
    (ext / "g001_ad_extraction.json").write_text(json.dumps({
        "product_name": {"value": "ডায়া-টেব"}, "ingredients": [{"name_original": "মেথি"}],
        "claims": [{"text_original": "রক্তে শর্করার মাত্রা কমাবে"}, {"text_original": "ঘুম ভালো হয়"}], "rejected": []},
        ensure_ascii=False), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_extraction_many.py"), "--gold", str(gp),
                        "--score", str(ext), "--label", "test"], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    summary = (tmp_path / "extraction_eval" / "summary.md").read_text(encoding="utf-8")
    assert "| test | 1 | 1 | 1/1 | 1.00 | 0.50 | 0.50 | 0.50 |" in summary
