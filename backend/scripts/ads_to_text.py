"""Turn a folder of collected ad screenshots into text, claims and (optionally) research dossiers.

    cd backend
    python scripts/ads_to_text.py D:\\CSE499\\ads_raw              # read the text + extract claims for every new ad
    python scripts/ads_to_text.py D:\\CSE499\\ads_raw --research   # also the research agent (about 20 Gemini calls an ad)
    python scripts/ads_to_text.py D:\\CSE499\\ads_raw --limit 20   # stop after 20 new ads
    python scripts/ads_to_text.py D:\\CSE499\\ads_raw --reader ocr # read with Tesseract/EasyOCR instead of Gemini
    python scripts/ads_to_text.py D:\\CSE499\\ads_raw --reader vlm # read with our own VLM (VLM_* in .env, e.g. Ollama)

By default Gemini reads the text of each picture (one call a picture): Tesseract misses many lines of designed
ads. The Tesseract text is still saved next to it (<id>_tesseract.txt) so the two can be compared.

Files are named by ad ID (a Meta Ad Library ID, or your own such as g001; no "_" inside the ID): 1234567890123456.png,
or 1234567890123456_1.png, _2.png ... for the cards of one ad (read as one ad, in card order). Results go to <folder>\\out (or --out), one set of files per ad:
  <id>_ocr.txt              the text that was read (the extractor uses this)
  <id>_tesseract.txt        the Tesseract text, for comparison (with the default Gemini reader)
  <id>_ad_extraction.json   product, ingredients and claims (each quoted from the ad)
  <id>_dossier.json         research dossier (with --research); export_verifier_inputs.py --dossiers <out> reads these
  summary.csv               one row per ad, rewritten after every ad
Ads already done are skipped, so the script can simply be run again. When the Gemini daily limit is reached it
stops at once and keeps what is done; run it again after the reset (about 2 PM Dhaka time).
The output holds advertisement text: keep it outside the repository and do not commit it.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.schemas.research.ad_extraction import AdExtraction  # noqa: E402
from app.services.extraction.grounded import GroundedExtractor  # noqa: E402
from app.services.llm.client import QuotaExhausted, llm_from_settings  # noqa: E402
from app.services.ocr.document import build_ocr_document  # noqa: E402

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}
FIELDS = ["ad_id", "images", "reader", "ocr_chars", "product", "claims", "ingredients", "rejected", "research", "status", "seconds", "error"]


def group_images(folder: Path) -> dict[str, list[Path]]:
    """'123_2.png', '123_1.png', '123.png' -> {'123': [123.png, 123_1.png, 123_2.png]} (card order)."""
    ads: dict[str, list[Path]] = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_TYPES:
            ads.setdefault(p.stem.split("_")[0].strip(), []).append(p)

    def card(p: Path) -> int:
        m = re.search(r"_(\d+)$", p.stem)
        return int(m.group(1)) if m else 0

    return {k: sorted(v, key=card) for k, v in ads.items() if k}


def ocr_ad(ad_id: str, images: list[Path], ocr=None):
    """One OCR segment per card, with the website's first available OCR engine."""
    if ocr is None:
        from app.services.ocr.pipeline import run_ocr_on_image

        def ocr(p):
            return run_ocr_on_image(p, compare=False)[0]
    rows = [ocr(p) for p in images]
    return build_ocr_document(ad_id=ad_id, media_type="image", ocr_rows=rows)


def read_ad(ad_id: str, images: list[Path], llm, ocr=None, vlm=None):
    """Gemini (or our own VLM, when given) copies the printed text, one segment per card.
    Tesseract text is kept for comparison."""
    if vlm is not None:
        rows = [vlm.read(p) for p in images]
    else:
        from app.services.ocr.llm_reader import read_image_text

        rows = [read_image_text(llm, p) for p in images]
    try:
        check = ocr_ad(ad_id, images, ocr).full_text
    except Exception as exc:  # Tesseract missing or failing must not stop the run
        check = f"[Tesseract failed: {exc}]"
    return build_ocr_document(ad_id=ad_id, media_type="image", ocr_rows=rows), check


def read_summary(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {r["ad_id"]: r for r in csv.DictReader(fh)}


def write_summary(path: Path, rows: dict[str, dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))


def is_done(out: Path, ad_id: str, research: bool) -> bool:
    if not (out / f"{ad_id}_ad_extraction.json").exists():
        return False
    return not research or (out / f"{ad_id}_dossier.json").exists()


def process(ad_id: str, images: list[Path], out: Path, *, llm, research: bool, ocr=None, research_fn=None,
            reader: str = "gemini", vlm=None) -> dict:
    """Returns the summary row. Raises QuotaExhausted when the Gemini daily limit stops the work."""
    t0 = time.time()
    row = {"ad_id": ad_id, "images": len(images), "reader": reader, "research": "", "error": ""}
    ext_path = out / f"{ad_id}_ad_extraction.json"
    if ext_path.exists():
        ad = AdExtraction.model_validate_json(ext_path.read_text(encoding="utf-8"))
        row["ocr_chars"] = len((out / f"{ad_id}_ocr.txt").read_text(encoding="utf-8")) if (out / f"{ad_id}_ocr.txt").exists() else ""
    else:
        if reader in ("gemini", "vlm"):
            if reader == "vlm" and vlm is None:
                from app.services.ocr.vlm_reader import vlm_from_settings
                vlm = vlm_from_settings()
            doc, check = read_ad(ad_id, images, llm, ocr, vlm if reader == "vlm" else None)  # QuotaExhausted goes to the caller
            (out / f"{ad_id}_tesseract.txt").write_text(check, encoding="utf-8")
        else:
            doc = ocr_ad(ad_id, images, ocr)
        (out / f"{ad_id}_ocr.txt").write_text(doc.full_text, encoding="utf-8")
        row["ocr_chars"] = len(doc.full_text)
        if not doc.full_text.strip():
            row.update(status="no text read", seconds=round(time.time() - t0, 1))
            return row
        # A vision model's copy needs no OCR clean-up call; Tesseract text does.
        ad = GroundedExtractor(llm, clean=reader == "ocr").run(doc).extraction  # QuotaExhausted goes to the caller
        ext_path.write_text(ad.model_dump_json(indent=2), encoding="utf-8")
    row.update(product=ad.product_name.value if ad.product_name else "", claims=len(ad.claims),
               ingredients=len(ad.ingredients), rejected=len(ad.rejected))
    if research:
        if research_fn is None:
            from app.services.research_agent.runner import run_research as research_fn
        d = research_fn(ad, llm=llm)
        if d.budget.exhausted_reason == "llm_daily_quota":  # incomplete: not saved, redone after the reset
            raise QuotaExhausted("Gemini daily request limit reached during research of " + ad_id)
        (out / f"{ad_id}_dossier.json").write_text(d.model_dump_json(indent=2), encoding="utf-8")
        row["research"] = d.product.identity.status.value
    row.update(status="done", seconds=round(time.time() - t0, 1))
    return row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path, help=r"Folder with the ad screenshots, e.g. D:\CSE499\ads_raw")
    ap.add_argument("--out", type=Path, help="Output folder (default: <folder>/out)")
    ap.add_argument("--research", action="store_true", help="Also run the research agent (about 20 Gemini calls an ad)")
    ap.add_argument("--limit", type=int, default=0, help="Stop after this many new ads (0 = all)")
    ap.add_argument("--reader", choices=["gemini", "vlm", "ocr"], default="gemini",
                    help="gemini (default): Gemini copies the printed text; vlm: our own vision-language model "
                         "(VLM_BASE_URL / VLM_MODEL / VLM_PROMPT in .env); ocr: Tesseract/EasyOCR")
    args = ap.parse_args(argv)

    if not args.folder.is_dir():
        sys.exit(f"Folder not found: {args.folder}")
    ads = group_images(args.folder)
    if not ads:
        sys.exit(f"No .png/.jpg/.webp images in {args.folder}")
    llm = llm_from_settings()
    if llm is None:
        sys.exit("Set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL in .env first (free Gemini works; see .env.example).")
    vlm = None
    if args.reader == "vlm":
        from app.services.ocr.vlm_reader import vlm_from_settings
        vlm = vlm_from_settings()
        print(f"Reading pictures with {vlm.model} at {get_settings().vlm_base_url} (prompt: {vlm.style})", flush=True)
    out = args.out or args.folder / "out"
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.csv"
    summary = read_summary(summary_path)

    todo = [k for k in ads if not is_done(out, k, args.research)]
    print(f"{len(ads)} ads found, {len(ads) - len(todo)} already done, {len(todo)} to do", flush=True)
    if args.limit:
        todo = todo[: args.limit]
    done = 0
    for n, ad_id in enumerate(todo, start=1):
        print(f"[{n}/{len(todo)}] {ad_id} ({len(ads[ad_id])} image(s))", flush=True)
        try:
            row = process(ad_id, ads[ad_id], out, llm=llm, research=args.research, reader=args.reader, vlm=vlm)
        except QuotaExhausted as exc:
            print(f"\nStopped: {exc}\nEverything done so far is saved. Run the same command again after the reset.")
            break
        except Exception as exc:  # one bad ad must not stop the batch
            row = {"ad_id": ad_id, "images": len(ads[ad_id]), "status": "failed", "error": str(exc)[:300]}
            print(f"   failed: {str(exc)[:300]}", flush=True)
        summary[ad_id] = row
        write_summary(summary_path, summary)
        if row.get("status") == "done":
            done += 1
            print(f"   {row.get('claims', 0)} claims, product: {row.get('product') or '-'}", flush=True)
    print(f"\n{done} ad(s) processed this run. Results in {out}")


if __name__ == "__main__":
    main()
