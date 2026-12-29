"""Read a folder of .md, .txt and .pdf files and split them into searchable passages."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 900  # the embedding model reads about 256 tokens and ignores the rest
RESERVED = {"account"}  # answers from the account tool cite [account]
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Passage:
    article: str
    text: str


def slug(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(path.with_suffix("")).lower()).strip("-") or "article"


def read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def split(text: str) -> list[str]:
    """One passage per heading; long sections are cut at paragraphs, then sentences."""
    title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("# ")), "")
    passages = []
    for section in re.split(r"(?m)^(?=#{1,4} )", text):
        section = section.strip()
        body = re.sub(r"(?m)\A#{1,4} .*$", "", section).strip()
        if not body:
            continue
        head = section[: len(section) - len(body)].strip().lstrip("# ").strip()
        label = " > ".join(dict.fromkeys(x for x in (title, head) if x))
        prefix = f"# {label}\n" if label else ""
        if len(section) <= MAX_CHARS:
            passages.append(prefix + body)
            continue
        current = ""
        for piece in pieces(body):
            if current and len(current) + len(piece) > MAX_CHARS:
                passages.append(prefix + current.strip())
                current = ""
            current += piece
        passages.append(prefix + current.strip())
    return passages


def pieces(body: str):
    for paragraph in re.split(r"(?<=\n)\n+", body):
        if len(paragraph) <= MAX_CHARS:
            yield paragraph + "\n"
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            for i in range(0, len(sentence), MAX_CHARS):
                yield sentence[i:i + MAX_CHARS] + " "


def load(folder: Path) -> list[Passage]:
    files = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in {".md", ".txt", ".pdf"} and p.is_file()]
    passages, used = [], set(RESERVED)
    for path in files:
        try:
            parts = split(read(path))
        except Exception as exc:  # one broken file must not take the assistant down
            log.warning("skipped %s: %s", path.name, type(exc).__name__)
            continue
        if not parts:
            log.warning("skipped %s: no text found (a scanned PDF needs OCR first)", path.name)
            continue
        base = name = slug(path.relative_to(folder))
        n = 2
        while name in used:
            name, n = f"{base}-{n}", n + 1
        used.add(name)
        passages += [Passage(name, text) for text in parts]
    if not passages:
        raise SystemExit(f"No readable .md, .txt or .pdf files in {folder}")
    return passages
