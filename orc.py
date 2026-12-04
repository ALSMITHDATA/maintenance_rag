from config import (CHUNK_OVERLAP, CHUNK_TOKENS, EMBED_MODEL, INDEX_DIR,
                    PAGES_DIR, RAW_DIR, RENDER_DPI, ROOT)
from embed import embed_chunks, load_model, save_index
from ingest import chunk_pages, english_pages, load_pdfs, render_pages


def build_index():
    pages = load_pdfs(RAW_DIR)
    print(f"Loaded {len(pages)} pages from {len({p.source for p in pages})} distinct PDFs")

    pages = english_pages(pages)
    print(f"Kept {len(pages)} English pages")

    render_pages(pages, RAW_DIR, PAGES_DIR, RENDER_DPI)
    print(f"Page images in {PAGES_DIR.relative_to(ROOT)}/")

    model = load_model(EMBED_MODEL)
    chunks = chunk_pages(pages, model.tokenizer, PAGES_DIR, ROOT, CHUNK_TOKENS, CHUNK_OVERLAP)
    print(f"Split into {len(chunks)} chunks")

    vectors = embed_chunks(model, chunks)
    save_index(chunks, vectors, INDEX_DIR, EMBED_MODEL)
    print(f"Saved {vectors.shape} vectors to {INDEX_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    build_index()
