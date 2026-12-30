#!/usr/bin/env python3
"""Build OKF V2 from existing OKF bundles.

python run.py --input OKF_BOOKS --out v2_out --keys keys.txt --book Photoprotection --limit 30
"""
import argparse
import collections
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from okf_v2.build import build
from okf_v2.extract import cache_name, extract
from okf_v2.llm import AllKeysDead, Pool, parse_keys
from okf_v2.sources import find_bundles, load_book


def run(args, keys_text):
    out = Path(args.out)
    cache = Path(args.cache) if args.cache else out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    bundles = [b for b in find_bundles(args.input)
               if not args.book or any(w.lower() in b[0].lower() for w in args.book)]
    if not bundles:
        sys.exit(f"No OKF bundle found in {args.input}")
    units, skipped = [], collections.Counter()
    for name, kind, path in bundles:
        found, junk = load_book(name, kind, path)
        print(f"{name}: {len(found)} pages/topics to use, skipped {dict(junk)}", flush=True)
        found = found[:args.limit] if args.limit else found
        if args.skip_image_ocr:                  # their facts are only ever held for review
            images = sum(1 for u in found if u.get("unchecked_ocr"))
            found = [u for u in found if not u.get("unchecked_ocr")]
            if images:
                print(f"  not sent: {images} image-OCR section(s)", flush=True)
        units += found
        skipped += junk
    if not units:
        sys.exit("Nothing to process (no 'Page' or 'topic' files with text).")
    chars = sum(len(u["text"]) for u in units)
    print(f"\nSelected {len(units)} units, about {chars // 4:,} input tokens per pass"
          f"{'' if args.no_judge else ' (+ a checking pass)'}.")
    if args.dry_run:
        return None

    pool = Pool(parse_keys(keys_text))
    workers = args.workers or max(2, min(32, len(pool.keys)))     # --workers overrides
    judge = not args.no_judge
    done, failed, todo = {}, [], []
    for i, unit in enumerate(units):
        file = cache / cache_name(unit, judge)
        if file.exists():
            saved = json.loads(file.read_text(encoding="utf-8"))
            done[i] = (saved["accepted"], saved["rejected"])
        else:
            todo.append(i)
    print(f"{len(done)} already in cache, {len(todo)} to do, {len(pool.keys)} key(s), "
          f"{workers} workers\n", flush=True)

    def work(i):
        accepted, rejected = extract(pool, units[i], judge)
        file = cache / cache_name(units[i], judge)
        temp = file.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(accepted=accepted, rejected=rejected), ensure_ascii=False),
                        encoding="utf-8")
        os.replace(temp, file)                      # never leaves a half-written cache file
        return i, accepted, rejected

    started, stop, count = time.time(), "", 0
    executor = ThreadPoolExecutor(max_workers=workers)
    queue, running, again = list(todo), {}, set()
    try:
        while True:
            while len(running) < workers and not stop:
                if not queue:
                    break
                i = queue.pop(0)
                running[executor.submit(work, i)] = i
            if not running:
                break
            ready, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in ready:
                i = running.pop(future)
                try:
                    _, accepted, rejected = future.result()
                    done[i] = (accepted, rejected)
                    count += 1
                    status = f"+{len(accepted)} facts, {len(rejected)} rejected"
                except AllKeysDead as e:
                    stop, status = f"all keys stopped working: {e}", "stopped"
                except Exception as e:              # one bad page must not end a long run
                    if i not in again:              # once more at the end, with other keys
                        again.add(i)
                        queue.append(i)
                        print(f"  will retry later: {units[i]['locator'][:45]} ({str(e)[:100]})",
                              flush=True)
                        continue
                    count += 1
                    failed.append(dict(book=units[i]["book"], locator=units[i]["locator"],
                                       error=str(e)[:300]))
                    status = f"FAILED {str(e)[:120]}"
                rate = max(count, 1) / max(time.time() - started, 1)
                # the first replies say nothing about speed: 30 requests are still running
                left = f"~{int((len(todo) - count) / rate / 60)} min left ({rate * 60:.0f} pages/min)" \
                    if count >= min(40, len(todo)) else "measuring speed"
                print(f"[{count}/{len(todo)}] {units[i]['folder'][:30]} | {units[i]['locator'][:45]} "
                      f"| {status} | {left}", flush=True)
                if count and count % 25 == 0:
                    print("  " + pool.summary(), flush=True)
    except KeyboardInterrupt:
        stop = "stopped by you"
        print("\nStopping: building the bundle from what is finished...", flush=True)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        pool.close()

    results = [(units[i], *done[i]) for i in sorted(done)]
    report = dict(complete=len(done) == len(units), selected=len(units), stopped=stop,
                  failed=failed, skipped_junk=dict(skipped), limit_per_book=args.limit,
                  second_check=judge, keys=pool.stats())
    report = build(results, out, report)
    print("\n" + json.dumps({k: v for k, v in report.items() if k not in ("failed", "keys")},
                            indent=2, ensure_ascii=False))
    print("  ", pool.summary())
    if not report["complete"]:
        print("\nNOT complete. Run the same command again: finished pages come from the cache.")
    print(f"\nBundle: {out / 'OKF_V2'}\nZIP:    {out / 'OKF_V2.zip'}")
    return report


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="OKF_BOOKS folder, one book folder, or a ZIP")
    p.add_argument("--out", required=True)
    p.add_argument("--cache", help="resume folder; default: <out>/cache")
    p.add_argument("--keys", help="key file; default: LLM_KEYS environment variable")
    p.add_argument("--book", action="append", help="only books whose folder name contains this")
    p.add_argument("--limit", type=int, default=30, help="pages per book (pilot). 0 = all")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--no-judge", action="store_true", help="skip the second checking call")
    p.add_argument("--skip-image-ocr", action="store_true",
                   help="do not spend requests on unchecked OCR text from page images")
    p.add_argument("--dry-run", action="store_true", help="only count pages and tokens")
    return p.parse_args(argv)


def main():
    args = arguments()
    text = Path(args.keys).read_text(encoding="utf-8-sig") if args.keys else os.environ.get("LLM_KEYS", "")
    if not text.strip() and not args.dry_run:
        sys.exit("No keys. Use --keys keys.txt or set LLM_KEYS (see keys.example.txt).")
    run(args, text)


if __name__ == "__main__":
    main()
