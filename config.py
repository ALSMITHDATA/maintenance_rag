from pathlib import Path

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"      # source PDFs
PAGES_DIR = ROOT / "data" / "pages"  # rendered page images
INDEX_DIR = ROOT / "data" / "index"  # vectors + chunk text/metadata

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
# BGE expects this prefix on queries only, not on document chunks
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CHUNK_TOKENS = 350   # target chunk size; model limit is 512
CHUNK_OVERLAP = 50   # tokens of context repeated between neighbouring chunks
RENDER_DPI = 150
