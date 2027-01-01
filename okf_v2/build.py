"""Write the V2 bundle: clean pages, cross-book concept files, registries, review lists, ZIP."""
import collections
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .extract import cache_name
from .sources import find_bundles, load_book

# one name for the same ingredient across books (extend as you find more)
ALIASES = {
    # only names for the same substance. Families stay separate: vitamin B3 also means niacin,
    # vitamin E and vitamin C include derivatives, and "HA" has other meanings.
    "nicotinamide": "niacinamide", "l-ascorbic acid": "ascorbic acid",
    "tio2": "titanium dioxide", "zno": "zinc oxide",
    "sls": "sodium lauryl sulfate", "sodium lauryl sulphate": "sodium lauryl sulfate",
    "aha": "alpha hydroxy acids", "ahas": "alpha hydroxy acids",
    "alpha-hydroxy acids": "alpha hydroxy acids", "alpha hydroxy acid": "alpha hydroxy acids",
}
KINDS = {"ingredients": "Ingredient", "conditions": "Condition", "topics": "Topic"}


def canonical(name):
    low = re.sub(r"\s+", " ", name.strip().lower()).strip(" .,:;")
    low = ALIASES.get(low, low)
    if low.endswith("s") and not low.endswith(("ss", "is", "us", "acids", "as")) and len(low) > 4:
        low = low[:-1]
    return ALIASES.get(low, low)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80] or "item"


def write(path, front, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    head = yaml.safe_dump(front, sort_keys=False, allow_unicode=True, width=1000)
    path.write_text(f"---\n{head}---\n\n{body.rstrip()}\n", encoding="utf-8")


def dump_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def combine(okf_books, folders, cache, out, judge=True, limit=0, say=print):
    """One knowledge base from the cached pages of many books. No API calls."""
    def cached(unit):
        file = Path(cache) / cache_name(unit, judge)
        if not file.exists():
            return None
        saved = json.loads(file.read_text(encoding="utf-8"))
        return unit, saved["accepted"], saved["rejected"]

    results, started = [], time.time()
    with ThreadPoolExecutor(max_workers=16) as readers:        # many small files on Drive
        for number, folder in enumerate(folders, 1):
            before = len(results)
            for name, kind, path in find_bundles(Path(okf_books) / folder):
                units = load_book(name, kind, path)[0]
                results += filter(None, readers.map(cached, units[:limit] if limit else units))
            say(f"  [{number}/{len(folders)}] {folder}: {len(results) - before} pages from cache "
                f"({(time.time() - started) / 60:.0f} min)")
    return build(results, out, dict(books_in_run=len(folders)), say)


def build(results, out, report, say=lambda text: None):
    """results: [(unit, accepted, rejected)] in book order."""
    out = Path(out)
    bundle = out / "OKF_V2"
    if bundle.exists():
        shutil.rmtree(bundle)                       # rebuilt from the cache every time
    facts, rejected, held, search, pages = [], [], [], [], {}
    groups = {k: collections.defaultdict(list) for k in KINDS}
    names = {k: {} for k in KINDS}

    for unit, accepted, refused in results:
        page = f"pages/{slug(unit['folder'])}/{slug(Path(unit['path']).stem)}.md"
        n = 2
        while page in pages:
            page = f"pages/{slug(unit['folder'])}/{slug(Path(unit['path']).stem)}-{n}.md"
            n += 1
        pages[page] = unit
        where = dict(book=unit["book"], locator=unit["locator"], page=page)
        write(bundle / page, dict(type="Source Text", title=unit["locator"], book=unit["book"],
                                  original=unit["path"]),
              f"# {unit['book']} - {unit['locator']}\n\n{unit['text']}")
        search.append(dict(path=page, book=unit["book"], locator=unit["locator"], text=unit["text"]))
        for r in refused:
            (held if r["reason"].startswith("held") else rejected).append(dict(r, **where))
        for f in accepted:
            fact = dict(id=f"F{len(facts) + 1:06d}", **f, **where)
            facts.append(fact)
            for kind in KINDS:
                for name in fact[kind]:
                    key = canonical(name)
                    if key:
                        names[kind].setdefault(key, name)
                        groups[kind][key].append(fact)

    say(f"  writing concept files: {sum(map(len, groups.values())):,}")
    conflicts = []
    for kind, type_ in KINDS.items():
        listing, used = [], set()
        for key, items in sorted(groups[kind].items()):
            items = list({f["id"]: f for f in items}.values())
            title = ALIASES.get(names[kind][key].lower(), names[kind][key])
            title = title[:1].upper() + title[1:]
            file = slug(key)
            while file in used:
                file += "-x"
            used.add(file)
            books = sorted({f["book"] for f in items})
            body = f"# {title}\n\n"
            for t in sorted({f["type"] for f in items}):
                body += f"## {t.replace('_', ' ').capitalize()}\n\n"
                for f in (x for x in items if x["type"] == t):
                    number = books.index(f["book"]) + 1
                    body += (f"* {f['claim']} [{number}: [{f['locator']}](/{f['page']})]"
                             f"{'' if f['checked_by'] else ' (quote matched, not double-checked)'}\n"
                             f"  > {' '.join(f['quote'].split())}\n")
                body += "\n"
            body += "# Citations\n\n" + "\n".join(f"[{i}] {b}" for i, b in enumerate(books, 1))
            write(bundle / "concepts" / kind / f"{file}.md",
                  dict(type=type_, title=title, books=len(books), facts=len(items),
                       status="needs-review"), body)
            listing.append(f"* [{title}](/concepts/{kind}/{file}.md) - {len(items)} facts, "
                           f"{len(books)} book(s)")
            if kind == "ingredients":
                by_book = collections.defaultdict(set)
                for f in items:
                    if f["type"] == "concentration":
                        by_book[f["book"]].update(re.findall(r"\d+(?:\.\d+)?\s?%", f["claim"]))
                by_book = {b: v for b, v in by_book.items() if v}
                if len({tuple(sorted(v)) for v in by_book.values()}) > 1:
                    conflicts.append(f"## {title}\n\n" + "".join(
                        f"* {b}: {', '.join(sorted(v))}\n" for b, v in by_book.items()))
        write(bundle / "registries" / f"{kind}.md", dict(type="Index", title=kind.capitalize()),
              f"# {kind.capitalize()}\n\n" + "\n".join(listing))

    write(bundle / "review" / "number_differences.md",
          dict(type="Review", title="Different percentages between books"),
          "# Different percentages between books\n\nThese may be different products, years or "
          "regions. A person must check them.\n\n" + "\n".join(conflicts))
    dump_lines(bundle / "facts.jsonl", facts)
    dump_lines(bundle / "search.jsonl", search)
    dump_lines(bundle / "review" / "rejected.jsonl", rejected)
    dump_lines(bundle / "review" / "held.jsonl", held)

    books = sorted({u["book"] for u, _, _ in results})
    head = yaml.safe_dump(dict(okf_version="0.1"), sort_keys=False)
    (bundle / "index.md").write_text(
        f"---\n{head}---\n\n# Cosmetic science knowledge base (V2)\n\n"
        "Every fact carries the exact source quote and its page. Facts were written by a language "
        "model and checked by code (and, when enabled, by a second model call), not by a person.\n\n"
        + "".join(f"* [{k.capitalize()}](/registries/{k}.md) - {len(groups[k])}\n" for k in KINDS)
        + "* [Differences to check](/review/number_differences.md)\n\n## Books\n\n"
        + "".join(f"* {b}\n" for b in books), encoding="utf-8")
    (bundle / "log.md").write_text(
        f"# Log\n\n## {time.strftime('%Y-%m-%d')}\n\n* Built {len(facts)} facts from "
        f"{len(results)} pages/topics of {len(books)} book(s).\n", encoding="utf-8")

    report.update(books=len(books), units=len(results), facts=len(facts),
                  facts_double_checked=sum(bool(f["checked_by"]) for f in facts),
                  facts_rejected=len(rejected), facts_held_for_review=len(held), ingredients=len(groups["ingredients"]),
                  conditions=len(groups["conditions"]), topics=len(groups["topics"]),
                  number_differences=len(conflicts))
    (out / "REPORT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    say("  making the ZIP")
    shutil.make_archive(str(out / "OKF_V2"), "zip", bundle)
    return report
