"""Tests unitaires et d'intégration pour les pipelines RAG Vectoriel & GraphRAG (Gemini API)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from app import app
from src.config import Settings
from src.document_loader import chunk_documents, load_documents
from src.evaluator import evaluate_response
from src.graph_rag import GraphRAG
from src.vector_rag import VectorRAG


class _FakeGeminiEmbedder:
    """Stub local uniquement pour exécuter les tests unitaires sans consommer de quota Gemini."""

    active_backend = "gemini (mock-test)"

    def __init__(self) -> None:
        self._vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)

    @staticmethod
    def _norm(arr: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(n == 0, 1.0, n)

    def fit_and_embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._norm(self._vec.fit_transform(texts).toarray().astype(np.float32))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self._norm(self._vec.transform(texts).toarray().astype(np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])


class _FakeGeminiLLM:
    """Stub local uniquement pour tester la logique RAG/GraphRAG sans appel réseau."""

    provider = "gemini"
    model = "gemini-helium-mock"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        if json_mode:
            # Force le fallback intra-document contrôlé lors du test offline
            raise RuntimeError("Mock offline JSON")
        return user_prompt[:1500]


def run_all_tests() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        settings = Settings.from_env(gemini_api_key="test-key-mock")
        settings.output_dir = Path(tmpdir)
        docs = load_documents(settings.data_dir)
        assert len(docs) == 12, f"Attendu 12 documents NOVATEC, trouvé {len(docs)}"
        chunks = chunk_documents(docs, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
        assert len(chunks) >= 24

        llm = _FakeGeminiLLM()
        emb = _FakeGeminiEmbedder()

        vrag = VectorRAG(settings, llm, emb)  # type: ignore[arg-type]
        v_stats = vrag.index(chunks)
        assert v_stats["num_chunks"] == len(chunks)

        grag = GraphRAG(settings, llm, emb)  # type: ignore[arg-type]
        g_stats = grag.build_or_load(docs, chunks, force_rebuild=True)
        assert g_stats["num_nodes"] >= 15
        assert g_stats["num_edges"] >= 20
        assert g_stats["num_communities"] >= 2

        questions = json.loads(settings.benchmark_path.read_text(encoding="utf-8"))
        q4 = next(q for q in questions if q["id"] == "Q4")
        v_q4 = evaluate_response(vrag.query(q4["question"]), q4)
        g_q4 = evaluate_response(grag.query(q4["question"]), q4)
        assert g_q4.context_fact_recall == 1.0, f"Manquants Q4 : {g_q4.missing_facts_context}"
        assert g_q4.context_fact_recall > v_q4.context_fact_recall

        # Vérification serveur Web FastAPI
        client = TestClient(app)
        html = client.get("/").text
        assert "split-layout" in html and "tablist" not in html
        assert client.get("/api/status").status_code == 200
        assert client.get("/api/presets").status_code == 200
        assert client.get("/api/documents").status_code == 200

        print(
            f"ALL GEMINI-ONLY TESTS PASSED | Docs={len(docs)} | Chunks={len(chunks)} | "
            f"Q4 RAG={v_q4.context_fact_recall*100:.0f}% vs GraphRAG={g_q4.context_fact_recall*100:.0f}%"
        )


if __name__ == "__main__":
    run_all_tests()
