"""Pipeline RAG Vectoriel Classique (FAISS / ChromaDB + Embeddings + LLM)."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.config import Settings
from src.document_loader import Chunk
from src.llm_provider import EmbeddingClient, LLMClient


VECTOR_RAG_SYSTEM_PROMPT = """Tu es un analyste industriel rigoureux travaillant chez NOVATEC.
Réponds en français de manière claire, précise et structurée en t'appuyant UNIQUEMENT sur les extraits documentaires fournis dans le CONTEXTE.
Règles strictes :
- Ne jamais inventer d'information absente du contexte.
- Si un maillon d'explication (ex. fournisseur, cause technique, date) n'apparaît pas dans le contexte fourni, dis explicitement que l'information n'est pas disponible dans les extraits récupérés.
- Cite les noms des documents sources entre crochets (ex. [01_fiche_projet_alpha.md]) lorsque c'est pertinent.
"""


@dataclass
class RetrievedChunk:
    """Chunk retourné par la recherche vectorielle avec son score de similarité cosinus."""

    chunk: Chunk
    score: float


@dataclass
class RAGResponse:
    """Résultat standardisé d'une requête (partagé par RAG Vectoriel et GraphRAG)."""

    system_name: str
    question: str
    answer: str
    sources: list[str]
    context_text: str
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    graph_paths: list[str] = field(default_factory=list)
    matched_entities: list[str] = field(default_factory=list)
    communities_used: list[int] = field(default_factory=list)
    search_mode: str = "vector"
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorRAG:
    """Implémentation RAG vectoriel classique avec support FAISS, ChromaDB et fallback NumPy."""

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMClient,
        embedding_client: EmbeddingClient,
    ) -> None:
        self.settings = settings
        self.llm = llm_client
        self.embedder = embedding_client
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self.active_store: str = settings.vector_store
        self._faiss_index: Any = None
        self._chroma_collection: Any = None

    def index(self, chunks: list[Chunk]) -> dict[str, Any]:
        """Vectorise les chunks et construit l'index vectoriel (FAISS ou ChromaDB)."""
        t0 = time.perf_counter()
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.embeddings = self.embedder.fit_and_embed_documents(texts)

        requested = self.settings.vector_store
        if requested == "faiss":
            try:
                import faiss

                dim = self.embeddings.shape[1]
                index = faiss.IndexFlatIP(dim)  # Produit scalaire sur vecteurs L2-normalisés = similarité cosinus
                index.add(self.embeddings)
                self._faiss_index = index
                self.active_store = "faiss (IndexFlatIP / cosinus)"
            except ImportError:
                warnings.warn(
                    "faiss-cpu non installé : bascule automatique sur index cosinus NumPy exact.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._faiss_index = None
                self.active_store = "numpy-cosine (fallback faiss)"

        elif requested == "chromadb":
            try:
                import chromadb

                client = chromadb.EphemeralClient()
                try:
                    client.delete_collection("novatec_rag")
                except Exception:
                    pass
                collection = client.create_collection(
                    name="novatec_rag",
                    metadata={"hnsw:space": "cosine"},
                )
                collection.add(
                    ids=[c.chunk_id for c in chunks],
                    documents=texts,
                    embeddings=self.embeddings.tolist(),
                    metadatas=[
                        {
                            "doc_id": c.doc_id,
                            "source": c.source,
                            "title": c.title,
                            "section": c.section,
                        }
                        for c in chunks
                    ],
                )
                self._chroma_collection = collection
                self.active_store = "chromadb (HNSW / cosinus)"
            except ImportError:
                warnings.warn(
                    "chromadb non installé : bascule automatique sur index cosinus NumPy exact.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._chroma_collection = None
                self.active_store = "numpy-cosine (fallback chromadb)"
        else:
            self.active_store = "numpy-cosine"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "num_chunks": len(chunks),
            "embedding_dim": int(self.embeddings.shape[1]),
            "vector_store": self.active_store,
            "embedding_backend": self.embedder.active_backend,
            "index_ms": round(elapsed_ms, 2),
        }

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Récupère les top_k chunks les plus similaires à la question."""
        if self.embeddings is None or not self.chunks:
            raise RuntimeError("Index vide. Appelez `VectorRAG.index(chunks)` d'abord.")

        k = min(top_k or self.settings.vector_top_k, len(self.chunks))
        query_vec = self.embedder.embed_query(question)

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query_vec, k)
            return [
                RetrievedChunk(chunk=self.chunks[int(idx)], score=float(score))
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]

        if self._chroma_collection is not None:
            res = self._chroma_collection.query(
                query_embeddings=query_vec.tolist(),
                n_results=k,
            )
            id_to_chunk = {c.chunk_id: c for c in self.chunks}
            ids = res["ids"][0]
            distances = res["distances"][0]
            results: list[RetrievedChunk] = []
            for cid, dist in zip(ids, distances):
                results.append(RetrievedChunk(chunk=id_to_chunk[cid], score=float(1.0 - dist)))
            return results

        # Recherche exacte par similarité cosinus NumPy
        sims = (self.embeddings @ query_vec.T).squeeze(-1)
        top_indices = np.argsort(-sims)[:k]
        return [
            RetrievedChunk(chunk=self.chunks[int(idx)], score=float(sims[int(idx)]))
            for idx in top_indices
        ]

    def query(self, question: str, top_k: int | None = None) -> RAGResponse:
        """Exécute un cycle complet Retrieval + Generation du RAG vectoriel."""
        t_start = time.perf_counter()

        t_ret = time.perf_counter()
        retrieved = self.retrieve(question, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        context_blocks: list[str] = []
        sources: list[str] = []
        for rank, item in enumerate(retrieved, start=1):
            if item.chunk.source not in sources:
                sources.append(item.chunk.source)
            context_blocks.append(
                f"--- Extrait {rank} | Source: {item.chunk.source} | "
                f"Section: {item.chunk.section} | Similarité: {item.score:.3f} ---\n"
                f"{item.chunk.text}"
            )
        context_text = "\n\n".join(context_blocks)

        user_prompt = (
            f"CONTEXTE :\n{context_text}\n\n"
            f"QUESTION : {question}\n\n"
            "Fournis une réponse rigoureuse et synthétique en citant les documents sources utilisés."
        )

        t_gen = time.perf_counter()
        answer = self.llm.generate(VECTOR_RAG_SYSTEM_PROMPT, user_prompt)
        generation_ms = (time.perf_counter() - t_gen) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RAGResponse(
            system_name="RAG Vectoriel",
            question=question,
            answer=answer,
            sources=sources,
            context_text=context_text,
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
            retrieved_chunks=retrieved,
            search_mode="vector_top_k",
            metadata={
                "vector_store": self.active_store,
                "top_k": len(retrieved),
                "embedding_backend": self.embedder.active_backend,
            },
        )
