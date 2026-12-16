# Reading ad pictures with a self-hosted VLM

SuppleScope used to send each ad picture to the Gemini API, which copied the printed text. Advice from
the supervisor (Dec 2026): run the vision-language model ourselves. A self-hosted VLM has no daily
limit, no ad pictures leave the machine, and every result can be reproduced with a fixed model version.

Only the **reader** (picture to text) changes. The claim extractor still keeps only words found in the
text that was read. PubMed, Europe PMC, openFDA, ClinicalTrials.gov and web search stay as they are:
they are data sources, not AI services. To drop Gemini entirely, the extractor and the research agent
can also point at the local model (see "Fully local" below).

## Candidates

| Reader | Kind | Size | Bangla | Where it runs |
|---|---|---|---|---|
| Tesseract (tessdata_best) | classic OCR | small | yes | laptop (baseline) |
| EasyOCR | classic OCR | small | yes | laptop |
| Gemini Flash-Lite | cloud VLM API | - | yes | Google API (reference, not self-hosted) |
| Qwen3-VL 4B / 8B | general VLM | 3.3 / 6.1 GB (Ollama) | not stated by Qwen; to be measured | laptop (4B fits the 6 GB GPU; 8B partly on CPU), Colab |
| Gemma 4 E4B | general VLM | ~7-10 GB | 140+ languages, multilingual OCR | Colab; laptop with CPU offload |
| PaddleOCR-VL-1.5 | OCR-specialised VLM | 0.9B | Bengali added in 1.5 | Colab; laptop (PaddlePaddle GPU on Windows) |
| NVIDIA Nemotron Parse 2.0 | document VLM | <1B | Bengali in its IndicVisionBench evaluation | Colab (Linux + NVIDIA only) |
| NVIDIA Nemotron OCR v2 | OCR | 84M | **no** (English, Chinese, Japanese, Korean, Russian) | not tested |

## How to run

### Laptop: Ollama (general VLMs)

1. Install Ollama for Windows from ollama.com (version 0.12.7 or newer).
2. `ollama pull qwen3-vl:4b` (also try `qwen3-vl:8b` and `gemma4:e4b`).
3. In `.env`: `VLM_BASE_URL=http://localhost:11434/v1`, `VLM_MODEL=qwen3-vl:4b`, `VLM_PROMPT=transcribe`.
4. Read the collected ads: `python scripts/ads_to_text.py D:\CSE499\ads_raw --reader vlm --out D:\CSE499\ads_raw\out_vlm`

### Colab / Kaggle T4: PaddleOCR-VL, Nemotron Parse, Qwen3-VL-8B, Gemma 4

Open `notebooks/vlm_readers_colab.ipynb`, upload the 7 gold pictures as a zip, run the sections, and
download `vlm_texts.zip`.

### Score all readers on the 7 gold ads

```
cd backend
python scripts/compare_readers.py D:\CSE499\gold_images --readers tesseract,gemini,vlm --vlm-label qwen3-vl-4b-ollama --texts D:\CSE499\vlm_texts
```

`summary.md` gives CER, WER, word recall, word precision (low means misread or invented words) and
claim recall (share of gold claims present in the text) per reader. Run the `vlm` reader once per
Ollama model, changing `VLM_MODEL` and `--vlm-label`: earlier readers stay in the table.

## Fully local

Set `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama`, `LLM_MODEL=qwen3-vl:4b` and
`LLM_MIN_SECONDS_BETWEEN_CALLS=0`. Then the extractor and research agent use the same local model. Expect
lower extraction quality than Gemini with a 4B model; measure it with `scripts/eval_real_ads.py`.

## Serving PaddleOCR-VL or Nemotron Parse to the app

Both have official vLLM recipes (OpenAI-compatible server). Serve one on a Linux GPU (WSL2 or Colab), set
`VLM_BASE_URL` to that server, `VLM_MODEL` to the served model name, and `VLM_PROMPT=paddleocr_vl` or
`nemotron_parse`. The app sends the model's own task prompt and strips layout tags from the reply.

## More gold: typed text for collected ads

The 7 JSON gold ads are few. Type the visible text of more ads, one UTF-8 file per ad
(`D:\CSE499\ads_raw\gold_text\g001.txt`): every visible word, one printed line per line, no labels.
Then add the folder (pictures can be in a second folder):

```
python scripts/compare_readers.py D:\CSE499\gold_images D:\CSE499\ads_raw --gold-dir D:\CSE499\ads_raw\gold_text --texts D:\CSE499\vlm_texts
```

Typed ads get CER, WER and word recall/precision; claim recall stays on the 7 claim-labelled ads.
`summary.md` then has one table for all ads, one for the 7, and one for the typed ads.
Cards of one ad (`g001_1.png`, `g001_2.png`) are read separately and joined in card order.

Drafted gold text must be checked word by word against the picture by a person before it counts as
gold. A draft made with any AI model favours readers that make the same mistakes as that model, so
every unchecked line biases the comparison.

## Fully local (no API at all)

The claim extractor and the research agent can run on the same Ollama model as the reader. Set in `.env`:

```
OCR_PRIMARY_PROVIDER=vlm
VLM_MODEL=qwen3-vl:4b-instruct
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M
LLM_NUM_CTX=8192
LLM_TIMEOUT_SECONDS=300
LLM_MIN_SECONDS_BETWEEN_CALLS=0
```

With `LLM_PROVIDER=ollama` the app calls Ollama's own `/api/chat`: thinking off, a short JSON shape in the
prompt instead of the full schema, one worked example for ad extraction, no constrained decoding by default
(`LLM_JSON_FORMAT=none`; Ollama's JSON grammar made Qwen3 garble য় and return empty objects), য়/ড়/ঢ় sent as
letter + nukta, and the context window set by `LLM_NUM_CTX` (the OpenAI-style `/v1` route
keeps Ollama's small default and silently cuts long prompts; the app prints a warning when a prompt fills the
window). Reader and text model share one model and one window size, so Ollama keeps a single copy in GPU memory.
On a 6 GB GPU a 4B model with 8192 tokens fits; Gemma 4 E4B (about 6.6 GB on Ollama) spills to the CPU.
PubMed, Europe PMC, openFDA and web search are still used by the research agent: they are public lookups, not
model APIs.
