"""Serveur Web FastAPI côte à côte pour RAG Vectoriel et GraphRAG (Google Gemini API uniquement)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_NEO4J_DATABASE,
    DEFAULT_NEO4J_PASSWORD,
    DEFAULT_NEO4J_URI,
    DEFAULT_NEO4J_USERNAME,
    Settings,
)
from src.document_loader import Chunk, Document, chunk_documents, load_documents
from src.graph_rag import CRITICAL_CAUSAL_NODES, ENTITY_TYPE_COLORS, GraphRAG
from src.llm_provider import EmbeddingClient, LLMClient
from src.vector_rag import RAGResponse, VectorRAG

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=12)
    graph_mode: str | None = Field(default=None, description="auto | local_multihop | global_communities")


class ConfigUpdateRequest(BaseModel):
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_embedding_model: str = DEFAULT_GEMINI_EMBEDDING_MODEL
    neo4j_uri: str = DEFAULT_NEO4J_URI
    neo4j_username: str = DEFAULT_NEO4J_USERNAME
    neo4j_password: str = DEFAULT_NEO4J_PASSWORD
    neo4j_database: str = DEFAULT_NEO4J_DATABASE
    vector_top_k: int | None = Field(default=None, ge=1, le=12)
    graph_max_hops: int | None = Field(default=None, ge=1, le=6)
    rebuild_graph: bool = False


class AppEngine:
    """Conteneur d'état partagé pour les deux chatbots alimentés par Google Gemini API."""

    def __init__(self) -> None:
        self.settings: Settings = Settings.from_env()
        self.documents: list[Document] = load_documents(self.settings.data_dir)
        self.chunks: list[Chunk] = chunk_documents(
            self.documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.llm: LLMClient | None = None
        self.embedder: EmbeddingClient | None = None
        self.vector_rag: VectorRAG | None = None
        self.graph_rag: GraphRAG | None = None
        self.vector_stats: dict[str, Any] = {}
        self.graph_stats: dict[str, Any] = {}
        self.ready: bool = False
        self.init_error: str | None = None

        if self.settings.has_api_key:
            try:
                self._init_pipelines(force_rebuild_graph=False)
            except Exception as exc:
                self.ready = False
                self.init_error = str(exc)
        else:
            self.init_error = "Clé GEMINI_API_KEY manquante (.env ou bouton Configurer)."

    def _init_pipelines(self, force_rebuild_graph: bool = False) -> None:
        if self.graph_rag is not None:
            try:
                self.graph_rag.close()
            except Exception:
                pass
        self.llm = LLMClient(self.settings)
        self.embedder = EmbeddingClient(self.settings)

        self.vector_rag = VectorRAG(self.settings, self.llm, self.embedder)
        self.vector_stats = self.vector_rag.index(self.chunks)

        self.graph_rag = GraphRAG(self.settings, self.llm, self.embedder)
        self.graph_stats = self.graph_rag.build_or_load(
            self.documents,
            self.chunks,
            force_rebuild=force_rebuild_graph,
        )
        self.ready = True
        self.init_error = None

    def ensure_ready(self) -> None:
        if not self.ready or self.vector_rag is None or self.graph_rag is None:
            raise HTTPException(
                status_code=400,
                detail=self.init_error
                or "Clé GEMINI_API_KEY requise. Ajoutez-la dans `.env` ou via le bouton Configurer.",
            )

    def reconfigure(self, req: ConfigUpdateRequest) -> dict[str, Any]:
        effective_key = req.gemini_api_key.strip() or self.settings.gemini_api_key
        new_settings = Settings.from_env(
            gemini_api_key=effective_key,
            gemini_model=req.gemini_model.strip() or DEFAULT_GEMINI_MODEL,
            gemini_embedding_model=req.gemini_embedding_model.strip() or DEFAULT_GEMINI_EMBEDDING_MODEL,
            neo4j_uri=req.neo4j_uri.strip() or DEFAULT_NEO4J_URI,
            neo4j_username=req.neo4j_username.strip() or DEFAULT_NEO4J_USERNAME,
            neo4j_password=req.neo4j_password or self.settings.neo4j_password,
            neo4j_database=req.neo4j_database.strip() or DEFAULT_NEO4J_DATABASE,
            vector_top_k=req.vector_top_k or self.settings.vector_top_k,
            graph_max_hops=req.graph_max_hops or self.settings.graph_max_hops,
        )
        if not new_settings.has_api_key:
            raise HTTPException(
                status_code=400,
                detail="Veuillez renseigner votre GEMINI_API_KEY (https://aistudio.google.com/apikey).",
            )

        prev_settings = self.settings
        try:
            self.settings = new_settings
            self._init_pipelines(force_rebuild_graph=req.rebuild_graph)
        except Exception as exc:
            self.settings = prev_settings
            raise HTTPException(status_code=400, detail=f"Erreur initialisation (Gemini / Neo4j) : {exc}") from exc

        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "error": self.init_error,
            "has_api_key": self.settings.has_api_key,
            "llm_provider": "gemini",
            "gemini_model": self.settings.gemini_model,
            "gemini_embedding_model": self.settings.gemini_embedding_model,
            "neo4j_uri": self.settings.neo4j_uri,
            "neo4j_username": self.settings.neo4j_username,
            "neo4j_database": self.settings.neo4j_database,
            "vector_store": self.vector_rag.active_store if self.vector_rag else "faiss (IndexFlatIP / cosinus)",
            "vector_top_k": self.settings.vector_top_k,
            "graph_max_hops": self.settings.graph_max_hops,
            "num_documents": len(self.documents),
            "num_chunks": len(self.chunks),
            "graph_stats": self.graph_stats,
            "vector_stats": self.vector_stats,
        }


def _serialize_response(resp: RAGResponse) -> dict[str, Any]:
    return {
        "system_name": resp.system_name,
        "question": resp.question,
        "answer": resp.answer,
        "sources": resp.sources,
        "retrieval_ms": resp.retrieval_ms,
        "generation_ms": resp.generation_ms,
        "total_ms": resp.total_ms,
        "search_mode": resp.search_mode,
        "matched_entities": resp.matched_entities,
        "graph_paths": resp.graph_paths,
        "communities_used": resp.communities_used,
        "retrieved_chunks": [
            {
                "chunk_id": rc.chunk.chunk_id,
                "source": rc.chunk.source,
                "title": rc.chunk.title,
                "section": rc.chunk.section,
                "score": round(rc.score, 4),
                "text": rc.chunk.text,
            }
            for rc in resp.retrieved_chunks
        ],
        "metadata": resp.metadata,
    }


app = FastAPI(
    title="NOVATEC — RAG Vectoriel vs GraphRAG (Gemini API)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = AppEngine()

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    return engine.get_status()


@app.post("/api/config")
def api_update_config(req: ConfigUpdateRequest) -> dict[str, Any]:
    return engine.reconfigure(req)


@app.get("/api/presets")
def api_presets() -> dict[str, Any]:
    questions = json.loads(engine.settings.benchmark_path.read_text(encoding="utf-8"))
    return {
        "questions": [
            {
                "id": q["id"],
                "category": q["category"],
                "label": q["label"],
                "question": q["question"],
                "expected_facts": q["expected_facts"],
                "expected_sources": q["expected_sources"],
            }
            for q in questions
        ]
    }


@app.post("/api/chat/rag")
def api_chat_rag(req: ChatRequest) -> dict[str, Any]:
    """Endpoint dédié au Chatbot RAG Vectoriel (FAISS + Gemini API)."""
    engine.ensure_ready()
    assert engine.vector_rag is not None
    try:
        resp = engine.vector_rag.query(req.question, top_k=req.top_k)
        return _serialize_response(resp)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat/graphrag")
def api_chat_graphrag(req: ChatRequest) -> dict[str, Any]:
    """Endpoint dédié au Chatbot GraphRAG (NetworkX + Gemini API)."""
    engine.ensure_ready()
    assert engine.graph_rag is not None
    mode = None if (not req.graph_mode or req.graph_mode == "auto") else req.graph_mode
    try:
        resp = engine.graph_rag.query(req.question, force_mode=mode)
        return _serialize_response(resp)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat/compare")
def api_chat_compare(req: ChatRequest) -> dict[str, Any]:
    """Interroge simultanément RAG Vectoriel et GraphRAG via Gemini API."""
    engine.ensure_ready()
    assert engine.vector_rag is not None and engine.graph_rag is not None
    mode = None if (not req.graph_mode or req.graph_mode == "auto") else req.graph_mode
    try:
        rag_resp = engine.vector_rag.query(req.question, top_k=req.top_k)
        graph_resp = engine.graph_rag.query(req.question, force_mode=mode)
        return {
            "question": req.question,
            "vector_rag": _serialize_response(rag_resp),
            "graph_rag": _serialize_response(graph_resp),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/graph")
def api_graph() -> dict[str, Any]:
    engine.ensure_ready()
    assert engine.graph_rag is not None
    g = engine.graph_rag.graph
    return {
        "stats": engine.graph_stats,
        "nodes": [
            {
                "id": n,
                "label": n,
                "type": data.get("type", "ENTITE"),
                "color": ENTITY_TYPE_COLORS.get(data.get("type", "ENTITE"), "#64748B"),
                "community": data.get("community", 0),
                "sources": data.get("sources", []),
                "descriptions": data.get("descriptions", [])[:3],
                "is_critical": n in CRITICAL_CAUSAL_NODES,
                "degree": int(g.degree(n)),
            }
            for n, data in g.nodes(data=True)
        ],
        "edges": [
            {
                "from": u,
                "to": v,
                "relation": data.get("relation", "LIE_A"),
                "descriptions": data.get("descriptions", [])[:2],
                "sources": data.get("sources", []),
                "weight": float(data.get("weight", 1.0)),
                "is_critical": u in CRITICAL_CAUSAL_NODES and v in CRITICAL_CAUSAL_NODES,
            }
            for u, v, data in g.edges(data=True)
        ],
    }


@app.get("/api/documents")
def api_documents() -> dict[str, Any]:
    return {
        "documents": [
            {
                "doc_id": d.doc_id,
                "source": d.source,
                "title": d.title,
                "content": d.content,
            }
            for d in engine.documents
        ]
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
