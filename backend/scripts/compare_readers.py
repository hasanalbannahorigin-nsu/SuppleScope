"""Compare ad readers (Tesseract, EasyOCR, Gemini API, self-hosted VLMs, PaddleOCR-VL, Nemotron Parse)
on the 7 hand-typed gold ads.

    cd backend
    # run readers here (each one that is set up; the rest are skipped with a note)
    python scripts/compare_readers.py D:\\CSE499\\gold_images --readers tesseract,easyocr,gemini,vlm --vlm-label qwen3-vl-8b
    # also score text files made elsewhere (the Colab notebook writes texts/<reader>/<ad_id>.txt)
    python scripts/compare_readers.py D:\\CSE499\\gold_images --texts D:\\CSE499\\vlm_texts
    # score only (no reader is run)
    python scripts/compare_readers.py D:\\CSE499\\gold_images --readers none --texts D:\\CSE499\\vlm_texts

Images are matched to gold ads by name: r01_saduri__real.jpeg or r01_saduri.png -> r01_saduri.
Writes to <images>/reader_compare (or --out):
  <reader>/<ad_id>.txt   the text each reader produced
  results.csv            one row per reader and ad; readers from earlier runs are kept, so run once per model
  summary.md             mean per reader, best first (paste into the thesis)

Measures (gold = the transcript_lines in eval/real_ads_gold.json):
  CER, WER          character / word error rate against the gold text, in gold line order (lower is better)
  word recall       share of gold words the reader found, in any order (did it read everything?)
  word precision    share of the reader's words that are in the gold text (low = misread or invented words)
  claim recall      share of gold claims found in the text (all its words, or fuzzy match >= 85), what the
                    extractor needs
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.ocr.metrics import character_error_rate, word_error_rate  # noqa: E402
from app.services.ocr.normalize import normalize_unicode  # noqa: E402

GOLD = ROOT / "eval" / "real_ads_gold.json"
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}
FIELDS = ["reader", "ad_id", "cer", "wer", "word_recall", "word_precision", "claim_recall", "chars", "seconds", "error"]
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def load_gold(path: Path = GOLD) -> dict[str, dict]:
    return {g["id"]: g for g in json.loads(path.read_text(encoding="utf-8"))}


def find_images(folder: Path, gold_ids) -> dict[str, Path]:
    found = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_TYPES:
            key = p.stem.split("__")[0]
            if key in gold_ids:
                found[key] = p
    return found


def _words(text: str) -> list[str]:
    return _PUNCT.sub(" ", normalize_unicode(text)).split()


def claim_found(claim: str, text: str, threshold: float = 85.0) -> bool:
    cw, tw = _words(claim), _words(text)
    c, t = " ".join(cw), " ".join(tw)
    if not c or c in t:
        return True
    # gold claims can be rebuilt from a list ("X, Y and Z dur kore" -> "Y dur kore"): all words present counts
    if set(cw) <= set(tw):
        return True
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return False
    return fuzz.partial_ratio(c, t) >= threshold


def score(gold: dict, text: str) -> dict:
    ref = "\n".join(gold["transcript_lines"])
    ref_words, hyp_words = Counter(_words(ref)), Counter(_words(text))
    overlap = sum((ref_words & hyp_words).values())
    claims = gold["ad_gold"].get("claims", [])
    return {
        "cer": round(character_error_rate(ref, text), 3),
        "wer": round(word_error_rate(" ".join(_words(ref)), " ".join(_words(text))), 3),
        "word_recall": round(overlap / max(1, sum(ref_words.values())), 3),
        "word_precision": round(overlap / sum(hyp_words.values()), 3) if hyp_words else 0.0,
        "claim_recall": round(sum(claim_found(c, text) for c in claims) / len(claims), 3) if claims else "",
        "chars": len(text),
    }


def make_readers(names: list[str], vlm_label: str):
    """name -> callable(path) -> text. Readers that are not set up are reported and skipped."""
    readers = {}
    for name in names:
        try:
            if name in ("tesseract", "easyocr"):
                from app.services.ocr.pipeline import get_provider

                provider = get_provider(name)
                if reason := provider.unavailable_reason():
                    raise RuntimeError(reason)
                readers[name] = lambda p, pr=provider: pr.recognize(p).cleaned_text
            elif name == "gemini":
                from app.services.llm.client import llm_from_settings
                from app.services.ocr.llm_reader import read_image_text

                llm = llm_from_settings()
                if llm is None:
                    raise RuntimeError("LLM_API_KEY is not set")
                readers[f"gemini-api ({llm.model})"] = lambda p, m=llm: read_image_text(m, p).cleaned_text
            elif name == "vlm":
                from app.services.ocr.vlm_reader import vlm_from_settings

                vlm = vlm_from_settings()
                readers[vlm_label or f"vlm ({vlm.model})"] = lambda p, v=vlm: v.read(p).cleaned_text
            else:
                raise RuntimeError("unknown reader (use tesseract, easyocr, gemini, vlm)")
        except Exception as exc:
            print(f"  skipping {name}: {exc}", flush=True)
    return readers


def safe(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name).strip("_")


def summarise(rows: list[dict]) -> str:
    by = {}
    for r in rows:
        by.setdefault(r["reader"], []).append(r)
    keys = ["cer", "wer", "word_recall", "word_precision", "claim_recall"]
    table = []
    for reader, rs in by.items():
        ok = [r for r in rs if not r.get("error")]
        means = {k: statistics.mean(float(r[k]) for r in ok if r[k] != "") if ok else float("nan") for k in keys}
        secs = [float(r["seconds"]) for r in ok if r.get("seconds") not in ("", None)]
        table.append((reader, len(ok), len(rs), means, statistics.mean(secs) if secs else None))
    table.sort(key=lambda t: (-t[3]["claim_recall"] if t[3]["claim_recall"] == t[3]["claim_recall"] else 1, t[3]["cer"]))
    lines = ["| Reader | Ads | CER | WER | Word recall | Word precision | Claim recall | Sec/ad |",
             "|---|---|---|---|---|---|---|---|"]
    for reader, n_ok, n, m, sec in table:
        lines.append(f"| {reader} | {n_ok}/{n} | {m['cer']:.3f} | {m['wer']:.3f} | {m['word_recall']:.3f} | "
                     f"{m['word_precision']:.3f} | {m['claim_recall']:.3f} | {'' if sec is None else f'{sec:.1f}'} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", type=Path, help="Folder with the gold ad pictures (r01_saduri__real.jpeg ...)")
    ap.add_argument("--readers", default="tesseract,gemini,vlm",
                    help="Comma list to run here: tesseract, easyocr, gemini, vlm; 'none' to only score --texts")
    ap.add_argument("--vlm-label", default="", help="Name for the vlm reader in the table, e.g. qwen3-vl-8b-ollama")
    ap.add_argument("--texts", type=Path, help="Folder of <reader>/<ad_id>.txt made elsewhere (Colab notebook)")
    ap.add_argument("--out", type=Path, help="Output folder (default: <images>/reader_compare)")
    args = ap.parse_args(argv)

    gold = load_gold()
    images = find_images(args.images, gold) if args.images.is_dir() else {}
    out = args.out or args.images / "reader_compare"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    names = [] if args.readers.strip().lower() == "none" else [n.strip() for n in args.readers.split(",") if n.strip()]
    if names and not images:
        sys.exit(f"No gold ad pictures found in {args.images} (expected names like r01_saduri__real.jpeg)")
    print(f"{len(images)} gold ad picture(s) found", flush=True)
    for reader, fn in make_readers(names, args.vlm_label).items():
        (out / safe(reader)).mkdir(exist_ok=True)
        for ad_id, path in images.items():
            t0 = time.time()
            row = {"reader": reader, "ad_id": ad_id, "error": ""}
            try:
                text = fn(path)
                row["seconds"] = round(time.time() - t0, 1)
                (out / safe(reader) / f"{ad_id}.txt").write_text(text, encoding="utf-8")
                row.update(score(gold[ad_id], text))
            except Exception as exc:  # one failure must not stop the comparison
                row.update(error=str(exc)[:300], seconds="")
            print(f"  {reader:28s} {ad_id:16s} " + (row["error"] or f"CER {row['cer']:.3f}  claims {row['claim_recall']}"),
                  flush=True)
            rows.append(row)

    if args.texts:
        for sub in sorted(p for p in args.texts.iterdir() if p.is_dir()):
            timing = {}
            if (sub / "seconds.json").exists():
                timing = json.loads((sub / "seconds.json").read_text(encoding="utf-8"))
            for f in sorted(sub.glob("*.txt")):
                ad_id = f.stem.split("__")[0]
                if ad_id not in gold:
                    continue
                text = f.read_text(encoding="utf-8")
                rows.append({"reader": sub.name, "ad_id": ad_id, "error": "", "seconds": timing.get(ad_id, ""),
                             **score(gold[ad_id], text)})

    if not rows:
        sys.exit("Nothing to score.")
    # keep earlier runs' readers (e.g. another Ollama model), replacing only the readers scored now
    results = out / "results.csv"
    if results.exists():
        now = {r["reader"] for r in rows}
        with results.open(encoding="utf-8-sig", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r["reader"] not in now] + rows
    with results.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    table = summarise(rows)
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table + f"\n\nResults in {out}")


if __name__ == "__main__":
    main()
