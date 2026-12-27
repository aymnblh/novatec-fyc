"""Configuration centralisée (Google Gemini API uniquement) chargée depuis `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_GEMINI_MODEL = "gemini-helium"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on", "oui"}


@dataclass
class Settings:
    """Paramètres d'exécution pour RAG Vectoriel et GraphRAG avec Google Gemini API."""

    # Chemins
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data" / "novatec"
    benchmark_path: Path = PROJECT_ROOT / "data" / "questions_benchmark.json"
    output_dir: Path = PROJECT_ROOT / "outputs"

    # Google Gemini API
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_embedding_model: str = DEFAULT_GEMINI_EMBEDDING_MODEL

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
            chunk_size=int(os.getenv("CHUNK_SIZE", "520")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "80")),
            vector_top_k=vector_top_k if vector_top_k is not None else int(os.getenv("VECTOR_TOP_K", "4")),
            graph_max_hops=graph_max_hops if graph_max_hops is not None else int(os.getenv("GRAPH_MAX_HOPS", "4")),
            graph_top_entities=int(os.getenv("GRAPH_TOP_ENTITIES", "6")),
            enable_llm_judge=_env_bool("ENABLE_LLM_JUDGE", False),
        )
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        return settings
