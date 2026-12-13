"""Compare ad readers (Tesseract, EasyOCR, Gemini API, self-hosted VLMs, PaddleOCR-VL, Nemotron Parse)
on the 7 hand-typed gold ads, plus any ads you typed out yourself (--gold-dir).

    cd backend
    # run readers here (each one that is set up; the rest are skipped with a note)
    python scripts/compare_readers.py D:\\CSE499\\gold_images --readers tesseract,easyocr,gemini,vlm --vlm-label qwen3-vl-8b
    # also score text files made elsewhere (the Colab notebook writes texts/<reader>/<ad_id>.txt)
    python scripts/compare_readers.py D:\\CSE499\\gold_images --texts D:\\CSE499\\vlm_texts
    # score only (no reader is run)
    python scripts/compare_readers.py D:\\CSE499\\gold_images --readers none --texts D:\\CSE499\\vlm_texts
    # more gold: your own typed text for collected ads (g001.txt ...), pictures in a second folder
    python scripts/compare_readers.py D:\\CSE499\\gold_images D:\\CSE499\\ads_raw --gold-dir D:\\CSE499\\ads_raw\\gold_text

Images are matched to gold ads by name: r01_saduri__real.jpeg or r01_saduri.png -> r01_saduri; g001.png -> g001.
Cards of one ad (g001_1.png, g001_2.png) are read one by one and their text joined in card order.
--gold-dir: one UTF-8 .txt per ad (g001.txt), every visible word, one printed line per line, no labels;
[?] marks an unreadable word and is ignored.
Those ads have no claim gold, so they get the text measures only (claim recall is left empty).
Writes to <images>/reader_compare (or --out):
  <reader>/<ad_id>.txt   the text each reader produced
  results.csv            one row per reader and ad; readers from earlier runs are kept, so run once per model
  summary.md             mean per reader, best first (paste into the thesis); with --gold-dir also one
                         table for the 7 claim-labelled ads and one for your typed ads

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
FIELDS = ["reader", "ad_id", "gold", "cer", "wer", "word_recall", "word_precision", "claim_recall", "chars", "seconds", "error"]
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def load_gold(path: Path = GOLD) -> dict[str, dict]:
    return {g["id"]: g for g in json.loads(path.read_text(encoding="utf-8"))}


def load_gold_dir(folder: Path) -> dict[str, dict]:
    """g001.txt -> {"g001": {"transcript_lines": [...], "ad_gold": {"claims": []}}} (text gold only)."""
    gold = {}
    for f in sorted(folder.glob("*.txt")):
        if f.stem.strip().upper().startswith(("README", "UNSURE")):
            continue
        # "[?]" marks a word the typist could not read: it is not gold text, so it is dropped
        lines = [re.sub(r"\s{2,}", " ", ln.replace("[?]", " ")).strip()
                 for ln in f.read_text(encoding="utf-8-sig").splitlines()]
        lines = [ln for ln in lines if ln]
        if lines:
            gold[f.stem.strip()] = {"id": f.stem.strip(), "transcript_lines": lines, "ad_gold": {"claims": []},
                                    "source": "gold_dir"}
    return gold


def gold_key(stem: str, gold_ids) -> tuple[str, int] | None:
    """File stem -> (gold ad id, card number). r01_saduri__real -> (r01_saduri, 0); g001_2 -> (g001, 2)."""
    key = stem.split("__")[0].strip()
    if key in gold_ids:
        return key, 0
    m = re.fullmatch(r"(.+?)_(\d+)", key)
    if m and m.group(1) in gold_ids:
        return m.group(1), int(m.group(2))
    return None


def find_images(folders, gold_ids) -> dict[str, list[Path]]:
    """Gold ad id -> its pictures in card order, from one or more folders."""
    if isinstance(folders, Path):
        folders = [folders]
    found: dict[str, list[tuple[int, Path]]] = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_TYPES and (k := gold_key(p.stem, gold_ids)):
                found.setdefault(k[0], []).append((k[1], p))
    return {k: [p for _, p in sorted(v)] for k, v in found.items()}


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
    text = "\n".join(ln.strip() for ln in text.strip().splitlines() if ln.strip())
    ref_words, hyp_words = Counter(_words(ref)), Counter(_words(text))
    overlap = sum((ref_words & hyp_words).values())
    claims = gold["ad_gold"].get("claims", [])
    return {
        "cer": round(character_error_rate(ref, text), 3),
        "wer": round(word_error_rate(" ".join(_words(ref)), " ".join(_words(text))), 3),
        "word_recall": round(overlap / max(1, sum(ref_words.values())), 3),
        "word_precision": round(overlap / sum(hyp_words.values()), 3) if hyp_words else 0.0,
        "claim_recall": round(sum(claim_found(c, text) for c in claims) / len(claims), 3) if claims else "",
        "gold": gold.get("source", "json"),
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
        means = {}
        for k in keys:
            vals = [float(r[k]) for r in ok if r.get(k) not in ("", None)]
            means[k] = statistics.mean(vals) if vals else float("nan")
        cers = [float(r["cer"]) for r in ok if r.get("cer") not in ("", None)]
        means["cer_median"] = statistics.median(cers) if cers else float("nan")
        secs = [float(r["seconds"]) for r in ok if r.get("seconds") not in ("", None)]
        table.append((reader, len(ok), len(rs), means, statistics.mean(secs) if secs else None))
    def nan_last(x, sign=1):
        return sign * x if x == x else float("inf")

    # best first: claim recall where there is claim gold, then median CER (one looping ad can wreck a mean)
    table.sort(key=lambda t: (nan_last(t[3]["claim_recall"], -1), nan_last(t[3]["cer_median"])))

    def f(x):
        return f"{x:.3f}" if x == x else "-"

    lines = ["| Reader | Ads | CER median | CER mean | WER | Word recall | Word precision | Claim recall | Sec/ad |",
             "|---|---|---|---|---|---|---|---|---|"]
    for reader, n_ok, n, m, sec in table:
        lines.append(f"| {reader} | {n_ok}/{n} | {f(m['cer_median'])} | {f(m['cer'])} | {f(m['wer'])} | "
                     f"{f(m['word_recall'])} | "
                     f"{f(m['word_precision'])} | {f(m['claim_recall'])} | {'' if sec is None else f'{sec:.1f}'} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", type=Path, nargs="+",
                    help="Folder(s) with the gold ad pictures (r01_saduri__real.jpeg ..., g001.png ...)")
    ap.add_argument("--gold-dir", type=Path, action="append", default=[],
                    help="Folder of your own typed gold text, one <ad_id>.txt per ad (text measures only)")
    ap.add_argument("--readers", default="tesseract,gemini,vlm",
                    help="Comma list to run here: tesseract, easyocr, gemini, vlm; 'none' to only score --texts")
    ap.add_argument("--vlm-label", default="", help="Name for the vlm reader in the table, e.g. qwen3-vl-8b-ollama")
    ap.add_argument("--texts", type=Path, help="Folder of <reader>/<ad_id>.txt made elsewhere (Colab notebook)")
    ap.add_argument("--out", type=Path, help="Output folder (default: <images>/reader_compare)")
    ap.add_argument("--drop", action="append", default=[], help="Remove this reader's rows from results.csv")
    args = ap.parse_args(argv)

    gold = load_gold()
    for d in args.gold_dir:
        if not d.is_dir():
            sys.exit(f"Gold text folder not found: {d}")
        extra = load_gold_dir(d)
        print(f"{len(extra)} typed gold ad(s) in {d}", flush=True)
        gold.update(extra)
    images = find_images(args.images, gold)
    out = args.out or args.images[0] / "reader_compare"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    names = [] if args.readers.strip().lower() == "none" else [n.strip() for n in args.readers.split(",") if n.strip()]
    if names and not images:
        sys.exit(f"No gold ad pictures found in {', '.join(map(str, args.images))} "
                 "(expected names like r01_saduri__real.jpeg or g001.png)")
    missing = sorted(k for k, g in gold.items() if g.get("source") == "gold_dir" and k not in images)
    print(f"{len(images)} gold ad(s) with pictures found" + (f"; no picture for {', '.join(missing)}" if missing else ""),
          flush=True)
    for reader, fn in make_readers(names, args.vlm_label).items():
        (out / safe(reader)).mkdir(exist_ok=True)
        for ad_id, paths in images.items():
            t0 = time.time()
            row = {"reader": reader, "ad_id": ad_id, "error": "", "gold": gold[ad_id].get("source", "json")}
            try:
                text = "\n".join(fn(p) for p in paths)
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
            cards: dict[str, list[tuple[int, str, str]]] = {}
            for f in sorted(sub.glob("*.txt")):
                if k := gold_key(f.stem, gold):
                    cards.setdefault(k[0], []).append((k[1], f.stem, f.read_text(encoding="utf-8")))
            for ad_id, parts in sorted(cards.items()):
                parts.sort()
                text = "\n".join(t for _, _, t in parts)
                secs = [timing.get(stem) for _, stem, _ in parts]
                secs = round(sum(secs), 1) if all(isinstance(x, (int, float)) for x in secs) else ""
                rows.append({"reader": sub.name, "ad_id": ad_id, "error": "", "seconds": secs,
                             **score(gold[ad_id], text)})

    if not rows and not args.drop:
        sys.exit("Nothing to score.")
    # keep earlier runs' readers (e.g. another Ollama model), replacing only the readers scored now
    results = out / "results.csv"
    if results.exists():
        now = {r["reader"] for r in rows}
        with results.open(encoding="utf-8-sig", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r["reader"] not in now] + rows
    rows = [r for r in rows if r["reader"] not in set(args.drop)]
    with results.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    table = summarise(rows)
    sets = sorted({r.get("gold") or "json" for r in rows})
    if len(sets) > 1:  # also one table per gold set: the 7 claim-labelled ads, and your typed ads
        names = {"json": "7 gold ads with claim labels", "gold_dir": "Typed gold ads (text only)"}
        table = "### All gold ads\n\n" + table + "".join(
            f"\n\n### {names.get(g, g)}\n\n" + summarise([r for r in rows if (r.get("gold") or "json") == g])
            for g in sets)
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table + f"\n\nResults in {out}")


if __name__ == "__main__":
    main()
