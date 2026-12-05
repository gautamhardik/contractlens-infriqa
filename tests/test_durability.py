"""Uploads, removals and their caches must survive a restart or redeploy."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.api import corpus_store


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    raw, uploads, cache = tmp_path / "raw", tmp_path / "uploads", tmp_path / "cache"
    for d in (raw, uploads, cache):
        d.mkdir()
    monkeypatch.setenv("CONTRACTLENS_RAW_DIR", str(raw))
    monkeypatch.setenv("CONTRACTLENS_UPLOADS_DIR", str(uploads))
    monkeypatch.setenv("CONTRACTLENS_CACHE_DIR", str(cache))
    return SimpleNamespace(raw=raw, uploads=uploads, cache=cache)


def _pdf(path: Path, body: str) -> Path:
    path.write_bytes(b"%PDF-1.4 " + body.encode())
    return path


def test_uploads_keep_their_order_after_restart(dirs):
    _pdf(dirs.raw / "a.pdf", "a")
    for name in ("zeta.pdf", "alpha.pdf"):  # added in this order
        _pdf(dirs.uploads / name, name)
        corpus_store.record_upload(name)
    names = [p.name for p in corpus_store.list_source_pdfs()]
    assert names == ["a.pdf", "zeta.pdf", "alpha.pdf"]


def test_removed_builtin_stays_removed_and_file_is_untouched(dirs):
    keep, gone = _pdf(dirs.raw / "keep.pdf", "k"), _pdf(dirs.raw / "gone.pdf", "g")
    corpus_store.record_removal(gone)
    assert [p.name for p in corpus_store.list_source_pdfs()] == ["keep.pdf"]
    assert gone.exists() and keep.exists()  # Data/raw is never modified


def test_removed_builtin_can_be_added_back_as_an_upload(dirs):
    gone = _pdf(dirs.raw / "gone.pdf", "g")
    corpus_store.record_removal(gone)
    _pdf(dirs.uploads / "again.pdf", "g")  # same content
    assert [p.name for p in corpus_store.list_source_pdfs()] == ["again.pdf"]


def test_removed_upload_is_dropped_from_the_manifest(dirs):
    up = _pdf(dirs.uploads / "u.pdf", "u")
    corpus_store.record_upload("u.pdf")
    corpus_store.record_removal(up)
    assert corpus_store.load_manifest()["upload_order"] == []


def test_clear_survives_restart_and_restore_brings_everything_back(dirs):
    builtin, upload = _pdf(dirs.raw / "a.pdf", "a"), _pdf(dirs.uploads / "u.pdf", "u")
    corpus_store.record_upload("u.pdf")
    corpus_store.record_clear([builtin, upload])
    assert corpus_store.list_source_pdfs() == []
    assert builtin.exists() and upload.exists()  # nothing is deleted
    corpus_store.restore_all()
    assert [p.name for p in corpus_store.list_source_pdfs()] == ["a.pdf", "u.pdf"]


def test_corrupt_manifest_does_not_break_loading(dirs):
    _pdf(dirs.raw / "a.pdf", "a")
    corpus_store.state_dir().mkdir(parents=True)
    (corpus_store.state_dir() / "manifest.json").write_text("{not json", encoding="utf-8")
    assert [p.name for p in corpus_store.list_source_pdfs()] == ["a.pdf"]


def test_upload_parse_cache_is_stored_with_the_uploads(dirs):
    source = min(Path("Data/raw").glob("*.pdf"), key=lambda p: p.stat().st_size)
    upload = dirs.uploads / "contract.pdf"
    upload.write_bytes(source.read_bytes())
    ing = corpus_store.CorpusIngestor()
    _, cached_first = ing.reconstruct(upload, "doc_50")
    assert not cached_first
    assert list(corpus_store.state_dir().glob("*.json")) and not list(dirs.cache.glob("*.json"))
    _, cached_again = corpus_store.CorpusIngestor().reconstruct(upload, "doc_50")
    assert cached_again


def test_embeddings_are_mirrored_next_to_uploads(dirs):
    from src.retrieval.neural_dense import NvidiaEmbeddingRetriever

    calls = []

    class FakeEmb(NvidiaEmbeddingRetriever):
        def _embed(self, texts, input_type):
            calls.append(len(texts))
            return np.ones((len(texts), 4), dtype=np.float32)

    _pdf(dirs.uploads / "u.pdf", "u")
    chunks = [SimpleNamespace(text=f"clause {i}", document_id="doc_01", chunk_id=f"c{i}") for i in range(3)]
    FakeEmb(api_key="k").index(chunks)
    assert list(corpus_store.state_dir().glob("embeddings_*.npz"))

    # A redeploy starts from the image's cache directory, without the vectors added later.
    for f in dirs.cache.glob("embeddings_*.npz"):
        f.unlink()
    calls.clear()
    FakeEmb(api_key="k").index(chunks)
    assert calls == []  # served from the durable copy; nothing re-embedded


def test_startup_does_not_wait_for_embeddings(dirs, monkeypatch):
    """With an API key and no cached vectors, indices are built at once on LSA and the
    neural embeddings are fetched in the background, then switched in."""
    import threading
    from src.api import server
    from src.retrieval import neural_dense

    source = min(Path("Data/raw").glob("*.pdf"), key=lambda p: p.stat().st_size)
    (dirs.raw / "contract.pdf").write_bytes(source.read_bytes())
    release, calls = threading.Event(), []

    def slow_embed(self, texts, input_type):
        calls.append(len(texts))
        release.wait(timeout=20)
        return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr(neural_dense.NvidiaEmbeddingRetriever, "_embed", slow_embed)
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.setenv("CONTRACTLENS_DENSE", "nvidia")
    monkeypatch.setattr(server, "_embed_inline", False)
    monkeypatch.setattr(server, "get_default_llm_provider", lambda: neural_dense_stub_llm())

    server.state.is_loaded = False
    server.load_corpus_state(max_docs=1)
    try:
        assert server.state.agent is not None
        assert "warming" in server.state.dense_backend  # serving already, on LSA
        release.set()
        for _ in range(100):
            if server.state.dense_backend.startswith("nvidia:"):
                break
            threading.Event().wait(0.1)
        assert server.state.dense_backend.startswith("nvidia:")
        assert calls  # embeddings were fetched off the startup path
    finally:
        release.set()
        server.state.is_loaded = False


def neural_dense_stub_llm():
    from src.rag.generator import FakeLLMProvider
    return FakeLLMProvider()


def test_oversized_upload_is_rejected():
    from fastapi.testclient import TestClient
    from src.api.server import app, load_corpus_state

    load_corpus_state(max_docs=2)
    big = b"%PDF-1.4 " + b"0" * (25 * 1024 * 1024 + 1)
    resp = TestClient(app).post("/api/contracts/upload", files={"file": ("big.pdf", big, "application/pdf")})
    assert resp.status_code == 413
