"""Extraction test on many ads: product, ingredient and claim P/R/F1 against a claim-gold JSON.

Two uses, both scored the same way as eval_real_ads.py (fuzzy match, threshold 80):

  # run the configured extractor (LLM_* in .env, e.g. local Ollama) on typed ad texts gNNN.txt
  python scripts/eval_extraction_many.py --gold D:\\CSE499\\ads_google\\claim_gold.json ^
      --texts D:\\CSE499\\ads_google\\gold_text --label local-qwen3-4b

  # score extractions that already exist (<id>_ad_extraction.json), e.g. the Gemini run of ads_to_text.py
  python scripts/eval_extraction_many.py --gold D:\\CSE499\\ads_google\\claim_gold.json ^
      --score D:\\CSE499\\ads_raw\\out --label gemini-on-gemini-text

Claim gold format: {"g001": {"product": "...", "ingredients": [...], "claims": [...], "notes": "..."}, ...}.
An ad with an empty "product" is left out of the product score. Results are added to <gold folder>/extraction_eval/
(results.csv keeps every label; summary.md compares them). A run resumes: ads already extracted are skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.text.bangla import span_score  # noqa: E402

THRESHOLD = 80
FIELDS = ["label", "ad", "product_found", "ing_p", "ing_r", "ing_f1", "claim_p", "claim_r", "claim_f1",
          "n_claims_gold", "n_claims_pred", "rejected", "seconds", "error"]


def prf(pred: list[str], gold: list[str], thresh: float = THRESHOLD) -> tuple[float, float, float]:
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    used, tp = set(), 0
    for p in pred:
        for j, g in enumerate(gold):
            if j not in used and max(span_score(p, g), span_score(g, p)) >= thresh:
                used.add(j)
                tp += 1
                break
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(gold) if gold else 0.0
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def score(label: str, ad: str, ext: dict, gold: dict, seconds: float | None = None) -> dict:
    product = (ext.get("product_name") or {}).get("value") or ""
    found = None
    if gold.get("product"):
        found = bool(product) and max(span_score(product, gold["product"]), span_score(gold["product"], product)) >= 70
    ing = prf([i["name_original"] for i in ext.get("ingredients", [])], gold.get("ingredients", []))
    cl = prf([c["text_original"] for c in ext.get("claims", [])], gold.get("claims", []))
    return {"label": label, "ad": ad, "product_found": found, "ing_p": ing[0], "ing_r": ing[1], "ing_f1": ing[2],
            "claim_p": cl[0], "claim_r": cl[1], "claim_f1": cl[2], "n_claims_gold": len(gold.get("claims", [])),
            "n_claims_pred": len(ext.get("claims", [])), "rejected": len(ext.get("rejected", [])),
            "seconds": seconds, "error": ""}


def mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) not in (None, "")]
    return sum(float(v) for v in vals) / len(vals) if vals else None


def fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def write_summary(out: Path, rows: list[dict]) -> str:
    labels = list(dict.fromkeys(r["label"] for r in rows))
    lines = ["# Extraction test on many ads", "",
             "| Extractor | Ads scored | Failed | Product found | Ingredient F1 | Claim P | Claim R | Claim F1 | Sec/ad |",
             "|---|---|---|---|---|---|---|---|---|"]
    for lab in labels:
        ok = [r for r in rows if r["label"] == lab and not r["error"]]
        bad = [r for r in rows if r["label"] == lab and r["error"]]
        prod = [r for r in ok if r["product_found"] not in (None, "")]
        found = sum(1 for r in prod if str(r["product_found"]) == "True")
        lines.append(f"| {lab} | {len(ok)} | {len(bad)} | {found}/{len(prod)} | {fmt(mean(ok, 'ing_f1'))} | "
                     f"{fmt(mean(ok, 'claim_p'))} | {fmt(mean(ok, 'claim_r'))} | {fmt(mean(ok, 'claim_f1'))} | "
                     f"{fmt(mean(ok, 'seconds'))} |")
    lines += ["", "Means are over the ads each extractor finished. Failed ads count as missing, not as zero.",
              "Ingredient F1 is 1.00 for an ad where neither gold nor extractor lists an ingredient."]
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    return text


def load_rows(path: Path, drop_label: str) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["label"] != drop_label]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, required=True, help="claim_gold.json")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--texts", type=Path, help="Folder of typed ad texts gNNN.txt: run the extractor on them")
    src.add_argument("--score", type=Path, help="Folder of existing <id>_ad_extraction.json files: only score")
    ap.add_argument("--label", required=True, help="Name for this extractor in the results, e.g. local-qwen3-4b")
    ap.add_argument("--only", nargs="*", help="Ad ids, e.g. g001 g004")
    ap.add_argument("--limit", type=int, help="Stop after this many ads (for a quick try)")
    args = ap.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    ads = [a for a in sorted(gold) if not args.only or a in args.only][: args.limit]
    out = args.gold.parent / "extraction_eval"
    ext_dir = out / args.label
    ext_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    if args.score:
        for ad in ads:
            hits = sorted(args.score.glob(f"{ad}_ad_extraction.json")) or sorted(args.score.glob(f"{ad}_*ad_extraction.json"))
            if not hits:
                rows.append({**{k: "" for k in FIELDS}, "label": args.label, "ad": ad, "error": "no extraction file"})
                continue
            rows.append(score(args.label, ad, json.loads(hits[0].read_text(encoding="utf-8")), gold[ad]))
    else:
        from app.services.extraction.grounded import GroundedExtractor
        from app.services.llm.client import QuotaExhausted, llm_from_settings
        from app.services.ocr.document import ocr_document_from_text

        llm = llm_from_settings()
        if llm is None:
            sys.exit("No LLM configured: set LLM_PROVIDER / LLM_BASE_URL / LLM_MODEL in .env")
        times_path = ext_dir / "seconds.json"
        times = json.loads(times_path.read_text(encoding="utf-8")) if times_path.exists() else {}
        for n, ad in enumerate(ads, 1):
            path = ext_dir / f"{ad}_ad_extraction.json"
            if not path.exists():
                txt = args.texts / f"{ad}.txt"
                if not txt.exists():
                    rows.append({**{k: "" for k in FIELDS}, "label": args.label, "ad": ad, "error": "no text file"})
                    continue
                text = "\n".join(l for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()).replace("[?]", "")
                print(f"[{n}/{len(ads)}] {ad} ...", flush=True)
                t0 = time.time()
                try:
                    ext = GroundedExtractor(llm).run(ocr_document_from_text(ad, text, provider="gold_transcript")).extraction
                except QuotaExhausted as exc:
                    print(f"   {exc}")
                    break
                except Exception as exc:  # keep going; the ad is listed as failed
                    print(f"   failed: {str(exc)[:200]}", flush=True)
                    rows.append({**{k: "" for k in FIELDS}, "label": args.label, "ad": ad, "error": str(exc)[:200]})
                    continue
                path.write_text(ext.model_dump_json(indent=2), encoding="utf-8")
                times[ad] = round(time.time() - t0, 1)
                times_path.write_text(json.dumps(times), encoding="utf-8")
            row = score(args.label, ad, json.loads(path.read_text(encoding="utf-8")), gold[ad], times.get(ad))
            print(f"   {ad}: product {row['product_found']}, claim F1 {row['claim_f1']:.2f}, "
                  f"ingredient F1 {row['ing_f1']:.2f}, {row['seconds']} s", flush=True)
            rows.append(row)

    results = out / "results.csv"
    all_rows = load_rows(results, args.label) + rows
    with results.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    print()
    print(write_summary(out, all_rows))
    print("Saved to", out)


if __name__ == "__main__":
    main()
