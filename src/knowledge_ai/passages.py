"""Turns handbook pages into passages that make sense on their own."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SITE = "https://handbook.gitlab.com/handbook/"
MAX_WORDS = 300


@dataclass(frozen=True)
class Passage:
    page: str  # path inside documents/, for example people-group/relocation.md
    trail: str  # "Relocation > Eligibility"
    text: str
    url: str

    def searchable(self) -> str:
        return f"{self.trail}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def split_front_matter(raw: str) -> tuple[str, str]:
    """Returns the page title and the body."""
    match = re.match(r"\s*---\n(.*?)\n---\n?", raw, re.DOTALL)
    if not match:
        return "", raw
    title = re.search(r"^(?:title|linkTitle):\s*(.+)$", match[1], re.MULTILINE)
    return (title[1].strip().strip("\"'") if title else ""), raw[match.end() :]


def clean(text: str) -> str:
    """Removes web markup but keeps the words, tables and lists."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(
        r"\{\{[<%]\s*\w+[^}]*?(?:title|header|summary)=\"([^\"]+)\"[^}]*?[>%]\}\}", r"\n\1\n", text
    )
    text = re.sub(r"\{\{[<%].*?[>%]\}\}", "", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"</?[a-zA-Z][^>\n]*>", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_long(text: str, limit: int = MAX_WORDS) -> list[str]:
    """Splits at paragraphs, then lines, then sentences. Tables keep their header row."""
    pieces: list[tuple[str, str]] = []  # (text, separator before it)
    for block in re.split(r"\n\s*\n", text):
        if len(block.split()) <= limit:
            pieces.append((block, "\n\n"))
            continue
        lines = block.split("\n")
        if len(lines) > 2 and re.fullmatch(r"\s*\|[\s:|-]+\|\s*", lines[1]):
            header = "\n".join(lines[:2])
            room = max(limit - len(header.split()), 1)
            rows, size = [], 0
            for row in lines[2:]:
                words = len(row.split())
                if rows and size + words > room:
                    pieces.append(("\n".join([header, *rows]), "\n\n"))
                    rows, size = [], 0
                rows.append(row)
                size += words
            pieces.append(("\n".join([header, *rows]), "\n\n"))
            continue
        for line in lines:
            if len(line.split()) <= limit:
                pieces.append((line, "\n"))
            else:
                pieces += [(part, " ") for part in re.split(r"(?<=[.!?])\s+", line)]

    chunks: list[str] = []
    for piece, separator in pieces:
        if chunks and len(chunks[-1].split()) + len(piece.split()) <= limit:
            chunks[-1] += separator + piece
        else:
            chunks.append(piece)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def _slug(heading: str) -> str:
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", heading.lower()).strip())


def page_url(page: str) -> str:
    return SITE + re.sub(r"(_index|index)?\.md$", "", page).rstrip("/") + "/"


def split_by_heading(page: str, raw: str) -> list[Passage]:
    title, body = split_front_matter(raw)
    title = title or Path(page).stem
    # A page inside a country folder often never names the country, so keep the folder in the trail.
    folder = Path(page).parent.name.replace("-", " ")
    root = title if folder.lower() in title.lower() else f"{folder} > {title}"

    sections: list[tuple[list[str], str, list[str]]] = [([], "", [])]
    stack: list[tuple[int, str]] = []
    fenced = False
    for line in body.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        heading = None if fenced else re.match(r"(#{1,6})\s+(.+?)\s*#*$", line)
        if not heading:
            sections[-1][2].append(line)
            continue
        custom = re.search(r"\{#([\w-]+)\}", heading[2])
        name = clean(re.sub(r"\{#.*?\}", "", heading[2])).strip("* ")
        level = len(heading[1])
        stack = [item for item in stack if item[0] < level] + [(level, name)]
        sections.append(([item[1] for item in stack], custom[1] if custom else _slug(name), []))

    passages = []
    for names, anchor, lines in sections:
        text = clean("\n".join(lines))
        if len(text.split()) < 5:
            continue
        trail = " > ".join([root, *[name for name in names if name and name != title]])
        url = page_url(page) + (f"#{anchor}" if anchor else "")
        passages += [Passage(page, trail, chunk, url) for chunk in split_long(text)]
    return passages


def split_fixed(page: str, raw: str, size: int = 300, overlap: int = 50) -> list[Passage]:
    """The basic method, kept as a baseline: equal-sized pieces that ignore headings."""
    title, body = split_front_matter(raw)
    words = re.findall(r"\S+\s*", clean(body))
    step = size - overlap
    return [
        Passage(page, title, "".join(words[start : start + size]).strip(), page_url(page))
        for start in range(0, max(len(words) - overlap, 1), step)
        if words
    ]


def load_passages(folder: Path, method: str = "headings") -> list[Passage]:
    split = split_by_heading if method == "headings" else split_fixed
    passages = []
    for path in sorted(folder.rglob("*.md")):
        page = path.relative_to(folder).as_posix()
        passages += split(page, path.read_text(encoding="utf-8").replace("\r\n", "\n"))
    return passages
