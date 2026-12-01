"""Pre-parse the built-in corpus into the parse cache (used at image build time).

Usage: python scripts/build_parse_cache.py
"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api import corpus_store  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
t0 = time.time()
ing = corpus_store.CorpusIngestor()
paths = corpus_store.list_source_pdfs()
for i, p in enumerate(paths, start=1):
    _, cached = ing.reconstruct(p, f"doc_{i:02d}")
    logging.info("[%d/%d] %s %s", i, len(paths), "cached" if cached else "parsed", p.name)
logging.info("Parse cache ready for %d documents in %.1fs -> %s", len(paths), time.time() - t0, corpus_store.cache_dir())
