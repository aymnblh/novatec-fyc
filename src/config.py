"""Configuration centralisée chargée depuis `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


DEFAULT_LLM_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "ollama": "llama3.2",
    "local_extractive": "extractive-offline",
}

DEFAULT_EMBEDDING_MODELS = {
    "local": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "tfidf": "tfidf-multilingual-local",
    "gemini": "gemini-embedding-001",
    "openai": "text-embedding-3-small",
    "ollama": "nomic-embed-text",
}


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on", "oui"}


@dataclass
class Settings:
    """Paramètres d'exécution pour les pipelines RAG et GraphRAG."""

    # Chemins
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data" / "novatec"
    benchmark_path: Path = PROJECT_ROOT / "data" / "questions_benchmark.json"
    output_dir: Path = PROJECT_ROOT / "outputs"

    # LLM
    llm_provider: str = "ollama"
    llm_model: str = ""
    gemini_api_key: str = ""
    openai_api_key: str = ""
    groq_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.1

    # Embeddings & Vector Store
    embedding_provider: str = "local"
    embedding_model: str = ""
    vector_store: str = "faiss"

    # Hyperparamètres
    chunk_size: int = 520
    chunk_overlap: int = 80
    vector_top_k: int = 4
    graph_max_hops: int = 4
    graph_top_entities: int = 6

    # Évaluation
    enable_llm_judge: bool = False

    @classmethod
    def from_env(
        cls,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        embedding_provider: str | None = None,
        vector_store: str | None = None,
        vector_top_k: int | None = None,
    ) -> "Settings":
        provider = (llm_provider or os.getenv("LLM_PROVIDER", "local_extractive")).strip().lower()
        model = (llm_model or os.getenv("LLM_MODEL", "")).strip() or DEFAULT_LLM_MODELS.get(provider, "")

        emb_provider = (embedding_provider or os.getenv("EMBEDDING_PROVIDER", "local")).strip().lower()
        emb_model = (os.getenv("EMBEDDING_MODEL", "")).strip() or DEFAULT_EMBEDDING_MODELS.get(emb_provider, "")

        vstore = (vector_store or os.getenv("VECTOR_STORE", "faiss")).strip().lower()

        settings = cls(
            llm_provider=provider,
            llm_model=model,
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            temperature=float(os.getenv("TEMPERATURE", "0.1")),
            embedding_provider=emb_provider,
            embedding_model=emb_model,
            vector_store=vstore,
            chunk_size=int(os.getenv("CHUNK_SIZE", "520")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "80")),
            vector_top_k=vector_top_k if vector_top_k is not None else int(os.getenv("VECTOR_TOP_K", "4")),
            graph_max_hops=int(os.getenv("GRAPH_MAX_HOPS", "4")),
            graph_top_entities=int(os.getenv("GRAPH_TOP_ENTITIES", "6")),
            enable_llm_judge=_env_bool("ENABLE_LLM_JUDGE", False),
        )
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        return settings
