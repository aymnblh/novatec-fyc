"""Serveur Web FastAPI pour les interfaces dédiées des chatbots RAG Vectoriel et GraphRAG (NOVATEC)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import DEFAULT_LLM_MODELS, Settings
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
    llm_provider: str = Field(..., pattern="^(gemini|openai|groq|ollama|local_extractive)$")
    llm_model: str = ""
    api_key: str = ""
    ollama_base_url: str = ""
    embedding_provider: str | None = Field(default=None, pattern="^(local|tfidf|gemini|openai|ollama)$")
    vector_store: str | None = Field(default=None, pattern="^(faiss|chromadb)$")
    vector_top_k: int | None = Field(default=None, ge=1, le=12)
    graph_max_hops: int | None = Field(default=None, ge=1, le=6)
    rebuild_graph: bool = False


class AppEngine:
    """Conteneur d'état partagé pour les deux chatbots (RAG Vectoriel & GraphRAG)."""

    def __init__(self) -> None:
        self.settings: Settings = Settings.from_env()
        # Si aucun .env n'a été configuré avec une clé ou si local n'est pas installé, garde une initialisation fluide
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []
        self.llm: LLMClient | None = None
        self.embedder: EmbeddingClient | None = None
        self.vector_rag: VectorRAG | None = None
        self.graph_rag: GraphRAG | None = None
        self.vector_stats: dict[str, Any] = {}
        self.graph_stats: dict[str, Any] = {}
        self._init_pipelines(force_rebuild_graph=False)

    def _init_pipelines(self, force_rebuild_graph: bool = False) -> None:
        self.documents = load_documents(self.settings.data_dir)
        self.chunks = chunk_documents(
            self.documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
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

    def reconfigure(self, req: ConfigUpdateRequest) -> dict[str, Any]:
        new_settings = Settings.from_env(
            llm_provider=req.llm_provider,
            llm_model=req.llm_model or DEFAULT_LLM_MODELS.get(req.llm_provider, ""),
            embedding_provider=req.embedding_provider or self.settings.embedding_provider,
            vector_store=req.vector_store or self.settings.vector_store,
            vector_top_k=req.vector_top_k or self.settings.vector_top_k,
        )
        if req.graph_max_hops is not None:
            new_settings.graph_max_hops = req.graph_max_hops
        if req.ollama_base_url:
            new_settings.ollama_base_url = req.ollama_base_url.rstrip("/")

        # Clé API gardée uniquement en mémoire de session si fournie dans l'UI
        if req.api_key:
            if req.llm_provider == "gemini":
                new_settings.gemini_api_key = req.api_key.strip()
            elif req.llm_provider == "openai":
                new_settings.openai_api_key = req.api_key.strip()
            elif req.llm_provider == "groq":
                new_settings.groq_api_key = req.api_key.strip()

        prev_settings = self.settings
        try:
            self.settings = new_settings
            self._init_pipelines(force_rebuild_graph=req.rebuild_graph)
        except Exception as exc:
            self.settings = prev_settings
            self._init_pipelines(force_rebuild_graph=False)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        return {
            "llm_provider": self.settings.llm_provider,
            "llm_model": self.settings.llm_model,
            "is_offline_mode": self.llm.is_offline_mode if self.llm else True,
            "embedding_provider": self.settings.embedding_provider,
            "embedding_backend": self.embedder.active_backend if self.embedder else "",
            "vector_store": self.vector_rag.active_store if self.vector_rag else "",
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
    title="NOVATEC — Chatbots RAG Vectoriel vs GraphRAG",
    version="1.0.0",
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
    """Retourne les questions suggérées issues du benchmark NOVATEC."""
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
    """Endpoint dédié au Chatbot RAG Vectoriel (FAISS / ChromaDB)."""
    assert engine.vector_rag is not None
    try:
        resp = engine.vector_rag.query(req.question, top_k=req.top_k)
        return _serialize_response(resp)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat/graphrag")
def api_chat_graphrag(req: ChatRequest) -> dict[str, Any]:
    """Endpoint dédié au Chatbot GraphRAG (Graphe de connaissances + Communautés)."""
    assert engine.graph_rag is not None
    mode = None if (not req.graph_mode or req.graph_mode == "auto") else req.graph_mode
    try:
        resp = engine.graph_rag.query(req.question, force_mode=mode)
        return _serialize_response(resp)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat/compare")
def api_chat_compare(req: ChatRequest) -> dict[str, Any]:
    """Interroge simultanément les deux chatbots sur la même question pour comparaison directe."""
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
    """Expose le graphe de connaissances complet (nœuds, arêtes, communautés) pour visualisation interactive."""
    assert engine.graph_rag is not None
    g = engine.graph_rag.graph
    nodes = []
    for n, data in g.nodes(data=True):
        ntype = data.get("type", "ENTITE")
        nodes.append(
            {
                "id": n,
                "label": n,
                "type": ntype,
                "color": ENTITY_TYPE_COLORS.get(ntype, "#64748B"),
                "community": data.get("community", 0),
                "sources": data.get("sources", []),
                "descriptions": data.get("descriptions", [])[:3],
                "is_critical": n in CRITICAL_CAUSAL_NODES,
                "degree": int(g.degree(n)),
            }
        )
    edges = []
    for u, v, data in g.edges(data=True):
        edges.append(
            {
                "from": u,
                "to": v,
                "relation": data.get("relation", "LIE_A"),
                "relations": data.get("relations", []),
                "descriptions": data.get("descriptions", [])[:2],
                "sources": data.get("sources", []),
                "weight": float(data.get("weight", 1.0)),
                "is_critical": u in CRITICAL_CAUSAL_NODES and v in CRITICAL_CAUSAL_NODES,
            }
        )
    return {
        "stats": engine.graph_stats,
        "nodes": nodes,
        "edges": edges,
        "communities": [
            {
                "id": cid,
                "members": members,
                "summary": engine.graph_rag.community_summaries.get(cid, ""),
            }
            for cid, members in sorted(engine.graph_rag.communities.items())
        ],
    }


@app.get("/api/benchmark")
def api_benchmark() -> dict[str, Any]:
    """Retourne les résultats du dernier benchmark s'il a déjà été généré."""
    path = engine.settings.output_dir / "benchmark_results.json"
    if not path.exists():
        return {"available": False, "message": "Lancez `python run_benchmark.py` pour générer les résultats."}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"available": True, **data}


@app.get("/api/documents")
def api_documents() -> dict[str, Any]:
    """Retourne la liste des 12 documents internes NOVATEC pour consultation rapide."""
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
