import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class Page:
    models: list[str]  # model codes this manual covers, e.g. ["G378", "G379"]
    source: str        # PDF filename (first of any identical copies)
    page: int          # 1-based page number
    text: str


@dataclass
class Chunk:
    id: int
    models: list[str]
    source: str
    page: int
    image: str  # page image path, relative to the project root
    text: str

    def embed_text(self) -> str:
        """Text sent to the embedding model: a short header gives each chunk its context."""
        return f"Polar {'/'.join(self.models)} manual, page {self.page}\n{self.text}"


# ---------- loading ----------

def model_code(pdf: Path) -> str:
    """'cb058-manual-2.pdf' -> 'CB058'"""
    return pdf.stem.split("-manual")[0].upper()


def unique_pdfs(raw_dir: Path) -> dict[Path, list[str]]:
    """Map each distinct PDF (by content hash) to every model code sharing it."""
    by_hash: dict[str, list[Path]] = {}
    for pdf in sorted(raw_dir.glob("*.pdf")):
        digest = hashlib.md5(pdf.read_bytes()).hexdigest()
        by_hash.setdefault(digest, []).append(pdf)
    return {paths[0]: [model_code(p) for p in paths] for paths in by_hash.values()}


# Print-file footer lines, e.g. "G592-..._v17_20240815.indb   5" and "2024/8/15   13:42"
FOOTER = re.compile(r"\.indb\s+\d+\s*$|^\d{4}/\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2}$")


def clean_text(text: str) -> str:
    lines = [l.rstrip() for l in text.splitlines()]
    return "\n".join(l for l in lines if l.strip() and not FOOTER.search(l.strip()))


def load_pdfs(raw_dir: Path) -> list[Page]:
    """Extract the cleaned text of every page of every distinct PDF in raw_dir."""
    pages = []
    for pdf, models in unique_pdfs(raw_dir).items():
        with pymupdf.open(pdf) as doc:
            for i, pg in enumerate(doc, start=1):
                pages.append(Page(models, pdf.name, i, clean_text(pg.get_text())))
    return pages


# ---------- language filter ----------

LANG_TAG = re.compile(r"^(UK|EN|NL|FR|DE|IT|ES|PT)$")
EN_WORDS = set("the and to of is be in for with not this that are it on if or must by from should".split())


def page_language(text: str) -> str | None:
    """The section tag (UK, EN, NL, ...) printed near the top of most pages, if any."""
    top = [l.strip() for l in text.splitlines()[:4]]
    return next((l for l in top if LANG_TAG.match(l)), None)


def english_score(text: str) -> float:
    words = re.findall(r"[a-z]+", text.lower())
    return sum(w in EN_WORDS for w in words) / max(len(words), 1)


def english_pages(pages: list[Page]) -> list[Page]:
    """Keep English-tagged pages, plus untagged pages that read as English."""
    def keep(p: Page) -> bool:
        tag = page_language(p.text)
        return tag in ("UK", "EN") if tag else english_score(p.text) >= 0.15
    return [p for p in pages if keep(p)]


# ---------- page images ----------

def image_path(pages_dir: Path, page: Page) -> Path:
    return pages_dir / Path(page.source).stem / f"p{page.page:03d}.png"


def render_pages(pages: list[Page], raw_dir: Path, pages_dir: Path, dpi: int) -> None:
    """Save a PNG of each page (skips ones already rendered)."""
    by_source: dict[str, list[Page]] = {}
    for p in pages:
        by_source.setdefault(p.source, []).append(p)
    for source, group in by_source.items():
        with pymupdf.open(raw_dir / source) as doc:
            for p in group:
                out = image_path(pages_dir, p)
                if not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    doc[p.page - 1].get_pixmap(dpi=dpi).save(out)


# ---------- chunking ----------

def chunk_pages(pages: list[Page], tokenizer, pages_dir: Path, root: Path,
                max_tokens: int, overlap: int) -> list[Chunk]:
    """Split each page into chunks of whole lines, up to max_tokens each.
    Each new chunk starts with the last ~overlap tokens of the previous one."""
    chunks = []
    for p in pages:
        image = str(image_path(pages_dir, p).relative_to(root))
        lines = p.text.splitlines()
        sizes = [len(tokenizer.tokenize(l)) for l in lines]

        start = 0
        while start < len(lines):
            end, total = start, 0
            while end < len(lines) and (total + sizes[end] <= max_tokens or end == start):
                total += sizes[end]
                end += 1
            chunks.append(Chunk(len(chunks), p.models, p.source, p.page, image,
                                "\n".join(lines[start:end])))
            if end == len(lines):
                break
            # step back over trailing lines to create the overlap
            back, carried = end, 0
            while back - 1 > start and carried + sizes[back - 1] <= overlap:
                back -= 1
                carried += sizes[back]
            start = back
    return chunks
