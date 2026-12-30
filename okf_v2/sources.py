"""Read the OKF bundles that already exist (folders or ZIPs) and clean their text."""
import collections
import re
import unicodedata
import zipfile
from pathlib import Path

import yaml

FRONT = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)
# everything after these headings in a PDF page file is a second copy of the same page
EXTRA = re.compile(r"\n## (?:Plain PDF text|Native PDF text|OCR text from page images)|\n\* \[Table ")
OCR_PART = re.compile(r"\n## OCR text from page images[^\n]*\n(.*?)(?=\n## |\n\* \[Table |\Z)", re.S)
CITE_LINE = re.compile(r"(?:\b(?:19|20)\d\d\b.*(?:;|:)\s?\d+)|\bet al\b|\bdoi\b|https?://", re.I)


def parse(markdown):
    match = FRONT.match(markdown)
    if not match:
        return {}, markdown
    try:
        front = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        front = {}
    return front, markdown[match.end():]


def _from_folder(root):
    for path in sorted(root.rglob("*.md")):
        yield path.relative_to(root).as_posix(), path.read_text(encoding="utf-8", errors="replace")


def _from_zip(path):
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if name.endswith(".md"):
                yield name, z.read(name).decode("utf-8", errors="replace")


def find_bundles(root):
    """[(name, kind, path)] for one bundle, or for a folder holding many book folders."""
    root = Path(root)
    if root.is_file():
        return [(root.stem.removesuffix("_OKF"), "zip", root)]
    if (root / "03_OKF").is_dir():
        return [(root.name, "folder", root / "03_OKF")]
    if (root / "pages").is_dir() or (root / "book").is_dir():
        return [(root.name, "folder", root)]
    found = []
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if child.name.startswith("_"):
            continue
        if (child / "03_OKF").is_dir():
            found.append((child.name, "folder", child / "03_OKF"))
        elif child.is_dir() and list(child.glob("*_OKF.zip")):
            found.append((child.name, "zip", sorted(child.glob("*_OKF.zip"))[0]))
        elif child.suffix == ".zip":
            found.append((child.stem.removesuffix("_OKF"), "zip", child))
    return found


def _norm_line(line):
    return re.sub(r"\d+", "#", line.strip().lower())


def clean(text, running=frozenset()):
    """Safai only: no words are rewritten."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)|\[Page image\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\.md(?:#[^)]*)?\)", r"\1", text)
    text = re.sub(r"(?<=[a-z])-\r?\n(?=[a-z])", "", text)             # hyphenated line break
    lines = []
    for line in text.splitlines():
        bare = line.strip()
        if re.fullmatch(r"\d{1,4}|[ivxl]{1,6}", bare) or _norm_line(bare) in running:
            continue
        lines.append(bare if bare.startswith("|") else re.sub(r"[ \t]{2,}", " ", bare))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def junk_reason(text):
    """Why a page holds no knowledge worth sending to a model ('' = keep)."""
    lines = [l for l in text.splitlines() if l.strip()]
    if len(re.sub(r"\W", "", text)) < 200:
        return "almost empty"
    if sum(bool(re.search(r"\.{4,}\s*\d+$", l)) for l in lines) > len(lines) * 0.3:
        return "table of contents"
    numbered = sum(bool(re.match(r"\[?\d{1,3}[\].]?\s+[A-Z]", l)) for l in lines)
    cited = sum(bool(CITE_LINE.search(l)) for l in lines)
    if len(lines) >= 8 and cited > len(lines) * 0.4 and numbered + cited > len(lines) * 0.6:
        return "reference list"
    return ""


def load_book(name, kind, path):
    """(units, skipped). A unit is one page (PDF) or one topic (EPUB) with its source locator."""
    raw, skipped = [], collections.Counter()
    for rel, markdown in (_from_folder(path) if kind == "folder" else _from_zip(path)):
        front, body = parse(markdown)
        image_text = ""
        type_ = str(front.get("type", "")).lower()
        if type_ == "page":
            if "OCR text of this page is not reliable" in body:
                skipped["unreliable OCR"] += 1
                continue
            found = OCR_PART.search(body)
            image_text = found.group(1) if found else ""
            body = EXTRA.split(body.split("## Text", 1)[-1])[0]
            locator, order = f"PDF page {front.get('page')}", front.get("page") or 0
        elif type_ == "topic":
            body = body.split("\n# Citations")[0]
            locator = " > ".join(dict.fromkeys(str(front.get(k)) for k in
                                               ("section", "chapter", "title") if front.get(k)))
            order = len(raw)
        else:
            continue
        raw.append(dict(book=str(front.get("book") or name), folder=name, path=rel, locator=locator,
                        chapter=str(front.get("chapter") or ""), order=order, body=body))
        if image_text.strip():      # words inside figures and table images: kept, never trusted
            raw.append(dict(raw[-1], body=image_text, unchecked_ocr=True,
                            locator=f"{locator} (image OCR, unchecked)"))

    # a short line repeated on many pages is a running header or footer
    seen = collections.Counter()
    for u in raw:
        seen.update({_norm_line(l) for l in u["body"].splitlines()
                     if 3 < len(l.strip()) < 90 and not l.lstrip().startswith(("|", "#", "*", "-"))})
    running = frozenset(l for l, n in seen.items() if len(raw) >= 10 and n > len(raw) * 0.25)

    units = []
    for u in sorted(raw, key=lambda u: (u["order"], u["path"])):
        u["text"] = clean(u.pop("body"), running)
        reason = junk_reason(u["text"])
        if reason:
            skipped[reason] += 1
        else:
            units.append(u)
    return units, skipped


def chunks(text, size=7000):
    """Split a long page or topic at blank lines so no model has to cut its reply."""
    out, current = [], ""
    for block in text.split("\n\n"):
        lines = block.split("\n")
        if len(block) > size and len(lines) > 3 and all(l.startswith("|") for l in lines):
            head, part = "\n".join(lines[:2]), []       # every piece of a table keeps its header
            for row in lines[2:]:
                if part and len(head) + len("\n".join(part + [row])) >= size:
                    out += ([current] if current else []) + [head + "\n" + "\n".join(part)]
                    current, part = "", []
                part.append(row)
            block = head + "\n" + "\n".join(part)
        while len(block) > size:
            cut = block.rfind(". ", 0, size) + 1 or size
            out.append(block[:cut])
            block = block[cut:].strip()
        if current and len(current) + len(block) > size:
            out.append(current)
            current = ""
        current = f"{current}\n\n{block}".strip()
    return out + ([current] if current else [])
