from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from typer.testing import CliRunner

import findpaper.cli as cli_module
from findpaper.cli import app
from findpaper.config import AppConfig, AppPaths
from findpaper.models import ModelLoadError

runner = CliRunner()


def _write_pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), text)
    doc.save(path)
    doc.close()
    return path


class _FakeEmbedder:
    dim = 384

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        low = text.lower()
        vec[0] = 1.0 if "neural" in low or "transformer" in low else 0.1
        vec[1] = 1.0 if "graph" in low else 0.1
        return vec / np.linalg.norm(vec)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)


class _FakeReranker:
    def __init__(self, score: float = 0.85) -> None:
        self.score = score
        self.calls = 0

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls += 1
        return [self.score for _ in passages]


class _FakeModelManager:
    def __init__(self, *, rerank_score: float = 0.85) -> None:
        self.embedder = _FakeEmbedder()
        self.reranker = _FakeReranker(score=rerank_score)

    def get_embedder(self) -> _FakeEmbedder:
        return self.embedder

    def get_reranker(self) -> _FakeReranker:
        return self.reranker


@pytest.fixture()
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path


def test_cli_sync_index_search_status_and_remove(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mgr = _FakeModelManager(rerank_score=0.88)
    monkeypatch.setattr(cli_module, "_create_model_manager", lambda _cfg: fake_mgr)

    papers1 = isolated_env / "papers1"
    papers2 = isolated_env / "papers2"
    papers1.mkdir()
    papers2.mkdir()
    _write_pdf(
        papers1 / "neural_survey.pdf",
        "Neural Survey\nAbstract: Comprehensive neural transformer overview for NLP tasks.",
    )
    _write_pdf(
        papers1 / "2401.12345.pdf",
        "Efficient Attention\nAbstract: Neural transformer speedup using sparse attention.",
    )
    _write_pdf(
        papers2 / "graph_notes.pdf",
        "Graph Theory\nAbstract: Spectral graph clustering and laplacian eigenvalues.",
    )

    assert runner.invoke(app, ["add", str(papers1), str(papers2)]).exit_code == 0

    sync_res = runner.invoke(app, ["sync"])
    assert sync_res.exit_code == 0
    assert "FAISS Vectors" in sync_res.stdout
    assert AppPaths.from_env().faiss_path.exists()

    status_res = runner.invoke(app, ["status"])
    assert status_res.exit_code == 0
    assert "Vector index" in status_res.stdout
    assert "not created" not in status_res.stdout

    # Search shows both Group 1 (name match) and Group 2 (semantic match)
    search_res = runner.invoke(app, ["search", "neural"])
    assert search_res.exit_code == 0
    assert "Filename / Title Matches" in search_res.stdout
    assert "Semantic Matches" in search_res.stdout
    assert "0.88" in search_res.stdout

    # Filter by folder 2 excludes papers1
    folder_res = runner.invoke(app, ["search", "graph", "--folder", "2"])
    assert folder_res.exit_code == 0
    assert "graph_notes.pdf" in folder_res.stdout
    assert "2401.12345.pdf" not in folder_res.stdout

    # Removing folder 1 cleans its vectors from FAISS
    rm_res = runner.invoke(app, ["remove", "1"])
    assert rm_res.exit_code == 0


def test_cli_search_threshold_message_and_no_threshold(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    low_mgr = _FakeModelManager(rerank_score=0.12)
    monkeypatch.setattr(cli_module, "_create_model_manager", lambda _cfg: low_mgr)

    papers = isolated_env / "papers"
    papers.mkdir()
    _write_pdf(
        papers / "2401.99999.pdf",
        "Sparse Attention\nAbstract: Neural transformer optimization with low rank blocks.",
    )
    assert runner.invoke(app, ["add", str(papers)]).exit_code == 0
    assert runner.invoke(app, ["sync"]).exit_code == 0

    filtered = runner.invoke(app, ["search", "transformer"])
    assert filtered.exit_code == 0
    assert "score_threshold" in filtered.stdout
    assert "--no-threshold" in filtered.stdout

    unfiltered = runner.invoke(app, ["search", "transformer", "--no-threshold"])
    assert unfiltered.exit_code == 0
    assert "2401.99999.pdf" in unfiltered.stdout
    assert "0.12" in unfiltered.stdout


def test_cli_search_name_only_skips_models(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailMgr:
        def get_embedder(self) -> _FakeEmbedder:
            raise AssertionError("Embedder must not be loaded with --name-only")

        def get_reranker(self) -> _FakeReranker:
            raise AssertionError("Reranker must not be loaded with --name-only")

    monkeypatch.setattr(cli_module, "_create_model_manager", lambda _cfg: _FailMgr())

    papers = isolated_env / "papers"
    papers.mkdir()
    _write_pdf(
        papers / "bert_paper.pdf",
        "BERT Overview\nAbstract: Bidirectional encoder representations from transformers.",
    )
    assert runner.invoke(app, ["add", str(papers)]).exit_code == 0
    assert runner.invoke(app, ["sync", "--no-index"]).exit_code == 0

    res = runner.invoke(app, ["search", "bert", "--name-only"])
    assert res.exit_code == 0
    assert "bert_paper.pdf" in res.stdout


def test_cli_search_empty_db_and_invalid_folder(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_module,
        "_create_model_manager",
        lambda _cfg: _FakeModelManager(),
    )

    empty_res = runner.invoke(app, ["search", "anything"])
    assert empty_res.exit_code == 0
    assert "Index has no documents yet" in empty_res.stdout

    bad_folder = runner.invoke(app, ["search", "anything", "--folder", "999"])
    assert bad_folder.exit_code == 1
    assert "Folder not found" in bad_folder.output


def test_cli_search_model_load_error(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenMgr:
        def get_embedder(self) -> _FakeEmbedder:
            raise ModelLoadError("Offline model missing")

        def get_reranker(self) -> _FakeReranker:
            raise ModelLoadError("Offline model missing")

    def _broken(_cfg: AppConfig) -> _BrokenMgr:
        return _BrokenMgr()

    monkeypatch.setattr(cli_module, "_create_model_manager", _broken)

    papers = isolated_env / "papers"
    papers.mkdir()
    _write_pdf(
        papers / "paper.pdf",
        "Sample Title\nAbstract: Enough meaningful text for extraction and FTS5 sync.",
    )
    assert runner.invoke(app, ["add", str(papers)]).exit_code == 0
    assert runner.invoke(app, ["sync", "--no-index"]).exit_code == 0

    # Even without FAISS vectors, reranker is needed when BM25 finds a match
    res = runner.invoke(app, ["search", "meaningful"])
    assert res.exit_code == 1
    assert "Offline model missing" in res.output
    assert "--name-only" in res.output


def test_cli_similar_by_id_name_external_pdf_and_missing(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mgr = _FakeModelManager()
    monkeypatch.setattr(cli_module, "_create_model_manager", lambda _cfg: fake_mgr)

    papers = isolated_env / "papers"
    papers.mkdir()
    _write_pdf(
        papers / "neural_base.pdf",
        "Neural Base\nAbstract: Neural transformer architecture for NLP.",
    )
    _write_pdf(
        papers / "neural_fast.pdf",
        "Neural Fast\nAbstract: Fast transformer attention layers for NLP.",
    )
    _write_pdf(
        papers / "graph_notes.pdf",
        "Graph Theory\nAbstract: Spectral graph clustering and eigenvalues.",
    )
    ext_pdf = isolated_env / "incoming_graph.pdf"
    _write_pdf(
        ext_pdf,
        "Incoming Graph Paper\nAbstract: Graph neural networks and spectral graph theory.",
    )

    assert runner.invoke(app, ["add", str(papers)]).exit_code == 0
    assert runner.invoke(app, ["sync"]).exit_code == 0

    from findpaper.db import Database

    with Database(AppPaths.from_env().db_path) as db:
        neural_base_doc = db.get_document_by_path((papers / "neural_base.pdf").resolve())
        assert neural_base_doc is not None
        neural_base_id = neural_base_doc.id

    by_id = runner.invoke(app, ["similar", str(neural_base_id)])
    assert by_id.exit_code == 0
    assert "Similar to:" in by_id.stdout
    assert "neural_base.pdf" not in by_id.stdout
    assert "neural_fast.pdf" in by_id.stdout

    by_name = runner.invoke(app, ["similar", "neural_base"])
    assert by_name.exit_code == 0
    assert "neural_fast.pdf" in by_name.stdout
    assert "neural_base.pdf" not in by_name.stdout

    by_ext = runner.invoke(app, ["similar", str(ext_pdf)])
    assert by_ext.exit_code == 0
    assert "graph_notes.pdf" in by_ext.stdout

    missing = runner.invoke(app, ["similar", "does_not_exist_xyz"])
    assert missing.exit_code == 1
    assert "Could not find a matching document" in missing.output
