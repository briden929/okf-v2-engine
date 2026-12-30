# okf-v2-engine

Takes the OKF book bundles you already have and builds a cleaner, cross-linked **V2**
knowledge base with many LLM API keys. PDFs are not read again and no OCR is run.

**Audit -> Clean -> Extract -> Verify -> Consolidate -> Build -> Ask**

| Step | What happens |
|---|---|
| Audit | finds every book (folder `03_OKF` or `*_OKF.zip`), skips tables of contents, reference lists, empty and unreliable-OCR pages |
| Clean | removes repeated headers, page numbers, hyphenation, duplicate text copies; words are not rewritten |
| Extract | a model writes atomic facts, each with an exact quote, type, evidence type, ingredients, conditions |
| Verify | code rejects a fact whose quote is not in the page, whose numbers or units differ from the quote, or that drops a negation, limit (up to, at least), hedge (may) or study setting (in vitro); a second model call checks meaning, and a fact without a clear yes is held in `review/held.jsonl` |
| Consolidate | one concept file per ingredient / condition / topic across all books, with page citations; differing percentages are listed |
| Build | `OKF_V2/` + `OKF_V2.zip`, `facts.jsonl`, `search.jsonl`, `review/`, `REPORT.json` |

## Keys

See `keys.example.txt`. Supported: openai, openrouter, groq, gemini, mistral, deepseek,
together, cerebras, nvidia, cloudflare, anthropic, and any OpenAI-compatible server
(`custom`, with `url=`). Keys are rotated; a rate-limited key rests, a rejected key is dropped,
and the run continues on the others. Keys are never written to the results.

## Run

In Google Colab: paste `colab_runner.py` into one cell (instructions at its top).

On a computer:

```
pip install -r requirements.txt
python run.py --input OKF_BOOKS --out v2_out --keys keys.txt --dry-run
python run.py --input OKF_BOOKS --out v2_out --keys keys.txt --limit 30
python run.py --input OKF_BOOKS --out v2_out --keys keys.txt --limit 0
python ask.py --bundle v2_out/OKF_V2 --keys keys.txt "What does niacinamide do?"
```

Run the same command again after a stop: finished pages come from the cache.

## Check before you trust it

- Facts are machine-checked, not reviewed by a person. Read a sample against the book pages.
- Tables are not compared with the page images. Text OCR'd from page images is only held for review; `--skip-image-ocr` spends no requests on it.
- The page text is sent to the API providers you list. Some free tiers may keep or train on it.
- The books belong to their publishers. Keep the results private unless you have a licence.

## Test

`python -m unittest tests/test_engine.py` - uses a fake server on localhost, no real keys.
