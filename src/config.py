"""Configuration centralisée (Google Gemini API + Neo4j local) chargée depuis `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_GEMINI_MODEL = "gemini-helium"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_NEO4J_USERNAME = "neo4j"
DEFAULT_NEO4J_PASSWORD = "novatec2026"
DEFAULT_NEO4J_DATABASE = "neo4j"


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on", "oui"}


@dataclass
class Settings:
    """Paramètres d'exécution pour RAG Vectoriel (FAISS) et GraphRAG (Neo4j) avec Gemini API."""

    # Chemins
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data" / "novatec"
    benchmark_path: Path = PROJECT_ROOT / "data" / "questions_benchmark.json"
    output_dir: Path = PROJECT_ROOT / "outputs"

    # Google Gemini API
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_embedding_model: str = DEFAULT_GEMINI_EMBEDDING_MODEL

    # Neo4j Local
    neo4j_uri: str = DEFAULT_NEO4J_URI
    neo4j_username: str = DEFAULT_NEO4J_USERNAME
    neo4j_password: str = DEFAULT_NEO4J_PASSWORD
    neo4j_database: str = DEFAULT_NEO4J_DATABASE

    # Hyperparamètres RAG & GraphRAG
    chunk_size: int = 520
    chunk_overlap: int = 80
    vector_top_k: int = 4
    graph_max_hops: int = 4
    graph_top_entities: int = 6

    # Évaluation
    enable_llm_judge: bool = False

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key.strip())

    @classmethod
    def from_env(
        cls,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        gemini_embedding_model: str | None = None,
        neo4j_uri: str | None = None,
        neo4j_username: str | None = None,
        neo4j_password: str | None = None,
        neo4j_database: str | None = None,
        vector_top_k: int | None = None,
        graph_max_hops: int | None = None,
    ) -> "Settings":
        api_key = (
            gemini_api_key
            if gemini_api_key is not None
            else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        model = (gemini_model or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_GEMINI_MODEL
        emb_model = (
            gemini_embedding_model or os.getenv("GEMINI_EMBEDDING_MODEL", "")
        ).strip() or DEFAULT_GEMINI_EMBEDDING_MODEL

        settings = cls(
            gemini_api_key=api_key,
            gemini_model=model,
            gemini_embedding_model=emb_model,
            neo4j_uri=(neo4j_uri or os.getenv("NEO4J_URI", "")).strip() or DEFAULT_NEO4J_URI,
            neo4j_username=(neo4j_username or os.getenv("NEO4J_USERNAME", "")).strip() or DEFAULT_NEO4J_USERNAME,
            neo4j_password=(
                neo4j_password
                if neo4j_password is not None and neo4j_password != ""
                else os.getenv("NEO4J_PASSWORD", DEFAULT_NEO4J_PASSWORD)
            ).strip(),
            neo4j_database=(neo4j_database or os.getenv("NEO4J_DATABASE", "")).strip() or DEFAULT_NEO4J_DATABASE,
            chunk_size=int(os.getenv("CHUNK_SIZE", "520")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "80")),
            vector_top_k=vector_top_k if vector_top_k is not None else int(os.getenv("VECTOR_TOP_K", "4")),
            graph_max_hops=graph_max_hops if graph_max_hops is not None else int(os.getenv("GRAPH_MAX_HOPS", "4")),
            graph_top_entities=int(os.getenv("GRAPH_TOP_ENTITIES", "6")),
            enable_llm_judge=_env_bool("ENABLE_LLM_JUDGE", False),
        )
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        return settings
