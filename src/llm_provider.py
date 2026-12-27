"""Client Google Gemini API (génération via Interactions API + embeddings gemini-embedding-001)."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
from google import genai

from src.config import Settings


class LLMClient:
    """Client de génération utilisant exclusivement Google Gemini API (`google-genai`)."""

    def __init__(self, settings: Settings) -> None:
        if not settings.has_api_key:
            raise ValueError(
                "Clé GEMINI_API_KEY manquante. Renseignez-la dans `.env` ou via le bouton Configurer."
            )
        self.settings = settings
        self.provider = "gemini"
        self.model = settings.gemini_model
        self._client = genai.Client(api_key=settings.gemini_api_key)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Génère une réponse texte ou JSON structuré via Gemini Interactions API."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "system_instruction": system_prompt,
            "input": user_prompt,
            "store": False,
        }
        if json_mode:
            fmt: dict[str, Any] = {
                "type": "text",
                "mime_type": "application/json",
            }
            if json_schema is not None:
                fmt["schema"] = json_schema
            kwargs["response_format"] = fmt

        interaction = self._client.interactions.create(**kwargs)
        return (interaction.output_text or "").strip()

    @staticmethod
    def parse_json_response(raw_text: str) -> dict[str, Any]:
        """Extrait proprement un objet JSON depuis une sortie Gemini."""
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
        if fence_match:
            cleaned = fence_match.group(1)
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start : end + 1]
        return json.loads(cleaned)


class EmbeddingClient:
    """Client d'embeddings utilisant exclusivement Google Gemini API (`gemini-embedding-001`)."""

    def __init__(self, settings: Settings, batch_size: int = 32) -> None:
        if not settings.has_api_key:
            raise ValueError(
                "Clé GEMINI_API_KEY manquante pour les embeddings Gemini."
            )
        self.settings = settings
        self.provider = "gemini"
        self.model_name = settings.gemini_embedding_model
        self.batch_size = batch_size
        self.active_backend = f"gemini ({self.model_name})"
        self._client = genai.Client(api_key=settings.gemini_api_key)

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms

    def fit_and_embed_documents(self, texts: list[str]) -> np.ndarray:
        """Vectorise les documents du corpus (normalisés L2 pour similarité cosinus FAISS)."""
        return self.embed_texts(texts)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Vectorise une liste de textes par lots via `client.models.embed_content`."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self._client.models.embed_content(
                model=self.model_name,
                contents=batch,
            )
            for emb in response.embeddings:
                all_vectors.append(list(emb.values))

        return self._l2_normalize(np.array(all_vectors, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        """Vectorise une requête unique (shape: [1, dim])."""
        return self.embed_texts([query])
