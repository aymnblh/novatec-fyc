"""Abstraction unifiée des fournisseurs LLM et Embeddings (Gemini, OpenAI, Groq, Ollama, Local)."""

from __future__ import annotations

import json
import re
import warnings
from typing import Any

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import Settings


class LLMClient:
    """Client LLM multi-fournisseurs configurable via `.env`."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.llm_provider
        self.model = settings.llm_model
        self._client: Any = None
        self._init_provider()

    @property
    def is_offline_mode(self) -> bool:
        return self.provider == "local_extractive"

    def _init_provider(self) -> None:
        if self.provider == "gemini":
            if not self.settings.gemini_api_key:
                raise ValueError(
                    "GEMINI_API_KEY est vide dans `.env`. "
                    "Renseignez votre clé ou passez LLM_PROVIDER=ollama / local_extractive."
                )
            from google import genai

            self._client = genai.Client(api_key=self.settings.gemini_api_key)

        elif self.provider == "openai":
            if not self.settings.openai_api_key:
                raise ValueError(
                    "OPENAI_API_KEY est vide dans `.env`. "
                    "Renseignez votre clé ou passez LLM_PROVIDER=ollama / local_extractive."
                )
            from openai import OpenAI

            self._client = OpenAI(api_key=self.settings.openai_api_key)

        elif self.provider == "groq":
            if not self.settings.groq_api_key:
                raise ValueError(
                    "GROQ_API_KEY est vide dans `.env`. "
                    "Renseignez votre clé ou passez LLM_PROVIDER=ollama / local_extractive."
                )
            # Appel compatible OpenAI HTTP (ne nécessite même pas le package `groq`)
            self._client = "groq_http"

        elif self.provider == "ollama":
            self._client = "ollama_http"

        elif self.provider == "local_extractive":
            self._client = "offline"

        else:
            raise ValueError(
                f"Fournisseur LLM inconnu : '{self.provider}'. "
                "Choix supportés : gemini, openai, groq, ollama, local_extractive."
            )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        """Génère une complétion texte (ou JSON structuré) via le fournisseur configuré."""
        temp = self.settings.temperature if temperature is None else temperature

        if self.provider == "gemini":
            from google.genai import types

            cfg_kwargs: dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": temp,
            }
            if json_mode:
                cfg_kwargs["response_mime_type"] = "application/json"

            response = self._client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            return (response.text or "").strip()

        if self.provider == "openai":
            kwargs: dict[str, Any] = {
                "model": self.model,
                "temperature": temp,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = self._client.chat.completions.create(**kwargs)
            return (resp.choices[0].message.content or "").strip()

        if self.provider == "groq":
            headers = {
                "Authorization": f"Bearer {self.settings.groq_api_key}",
                "Content-Type": "application/json",
            }
            payload: dict[str, Any] = {
                "model": self.model,
                "temperature": temp,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=90,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

        if self.provider == "ollama":
            payload = {
                "model": self.model,
                "stream": False,
                "options": {"temperature": temp},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                payload["format"] = "json"
            try:
                resp = requests.post(
                    f"{self.settings.ollama_base_url}/api/chat",
                    json=payload,
                    timeout=180,
                )
                resp.raise_for_status()
            except requests.RequestException as exc:
                raise RuntimeError(
                    f"Impossible de joindre Ollama sur {self.settings.ollama_base_url} "
                    f"(modèle '{self.model}'). Vérifiez qu'Ollama est lancé et que le modèle est "
                    f"téléchargé (`ollama pull {self.model}`). Détail : {exc}"
                ) from exc
            return resp.json()["message"]["content"].strip()

        # Mode `local_extractive` : synthèse extractive déterministe basée uniquement sur le contexte fourni
        return self._extractive_synthesis(user_prompt)

    @staticmethod
    def _extractive_synthesis(user_prompt: str) -> str:
        """Synthétise de manière déterministe les éléments pertinents du contexte (mode démo hors-ligne)."""
        # Extrait la question et le contexte du prompt standardisé
        question_match = re.search(r"QUESTION\s*:\s*(.+?)(?:\n\n|\Z)", user_prompt, flags=re.S)
        context_match = re.search(r"CONTEXTE\s*:\s*(.+?)(?:\n\nQUESTION|\Z)", user_prompt, flags=re.S)
        question = question_match.group(1).strip() if question_match else ""
        context = context_match.group(1).strip() if context_match else user_prompt

        q_tokens = {
            t.lower()
            for t in re.findall(r"[A-Za-zÀ-ÿ0-9\-]+", question)
            if len(t) >= 3
        }

        # Sépare les chaînes causales du graphe des phrases factuelles issues des extraits documentaires
        lines = [
            ln.strip()
            for ln in context.splitlines()
            if ln.strip()
            and not ln.strip().startswith("---")
            and not ln.strip().startswith("===")
            and not ln.strip().startswith("[Communauté")
            and not ln.strip().startswith("#")
        ]

        causal_lines: list[str] = []
        fact_lines: list[tuple[float, int, str]] = []
        seen_norm: set[str] = set()

        for idx, line in enumerate(lines):
            norm_key = line.lower()[:120]
            if norm_key in seen_norm:
                continue
            seen_norm.add(norm_key)

            if "Chaîne causale :" in line:
                causal_lines.append(line.lstrip("-• "))
                continue

            l_tokens = {t.lower() for t in re.findall(r"[A-Za-zÀ-ÿ0-9\-]+", line)}
            overlap = len(q_tokens & l_tokens)
            # Bonus léger pour les chiffres, dates, montants et triplets riches
            info_bonus = 0.8 if re.search(r"\d+|€|%|ISO|UNECE|X47|F-2|F-1|A3", line) else 0.0
            relation_bonus = 0.5 if "--[" in line else 0.0
            score = overlap + info_bonus + relation_bonus
            fact_lines.append((score, idx, line))

        fact_lines.sort(key=lambda x: (-x[0], x[1]))
        selected_facts = sorted(fact_lines[:18], key=lambda x: x[1])

        parts: list[str] = [
            "Synthèse basée exclusivement sur le contexte récupéré (mode local extractif sans API) :"
        ]
        if causal_lines:
            parts.append("\nChaînes causales identifiées :")
            for cl in causal_lines[:5]:
                parts.append(f"  • {cl}")
        parts.append("\nÉléments factuels clés :")
        for _, _, ln in selected_facts:
            parts.append(f"- {ln.lstrip('-• ')}")
        return "\n".join(parts)

    @staticmethod
    def parse_json_response(raw_text: str) -> dict[str, Any]:
        """Extrait proprement un objet JSON depuis une sortie LLM (tolère les blocs ```json)."""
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
    """Client d'embeddings unifié avec fallback automatique vers TF-IDF local."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.embedding_provider
        self.model_name = settings.embedding_model
        self._st_model: Any = None
        self._api_client: Any = None
        self._tfidf: TfidfVectorizer | None = None
        self.active_backend: str = self.provider
        self._init_backend()

    def _init_backend(self) -> None:
        if self.provider == "local":
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.model_name)
                self.active_backend = f"sentence-transformers ({self.model_name})"
            except Exception as exc:
                warnings.warn(
                    f"Sentence-Transformers indisponible ({exc}). "
                    "Bascule automatique sur TF-IDF local (scikit-learn).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.provider = "tfidf"
                self.active_backend = "tfidf-local (fallback)"

        elif self.provider == "gemini":
            if not self.settings.gemini_api_key:
                raise ValueError("GEMINI_API_KEY requis pour EMBEDDING_PROVIDER=gemini.")
            from google import genai

            self._api_client = genai.Client(api_key=self.settings.gemini_api_key)
            self.active_backend = f"gemini ({self.model_name})"

        elif self.provider == "openai":
            if not self.settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY requis pour EMBEDDING_PROVIDER=openai.")
            from openai import OpenAI

            self._api_client = OpenAI(api_key=self.settings.openai_api_key)
            self.active_backend = f"openai ({self.model_name})"

        elif self.provider == "ollama":
            self.active_backend = f"ollama ({self.model_name})"

        elif self.provider == "tfidf":
            self.active_backend = "tfidf-local"

        else:
            raise ValueError(f"EMBEDDING_PROVIDER inconnu : '{self.provider}'.")

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms

    def fit_and_embed_documents(self, texts: list[str]) -> np.ndarray:
        """Vectorise l'ensemble des documents du corpus (normalisé L2 pour produit scalaire = cosinus)."""
        if self.provider == "tfidf":
            self._tfidf = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"(?u)\b[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9\-]+\b",
            )
            matrix = self._tfidf.fit_transform(texts).toarray().astype(np.float32)
            return self._l2_normalize(matrix)

        return self.embed_texts(texts)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Vectorise une liste de textes."""
        if self.provider == "tfidf":
            if self._tfidf is None:
                raise RuntimeError("Appelez `fit_and_embed_documents` avant `embed_texts` en mode TF-IDF.")
            matrix = self._tfidf.transform(texts).toarray().astype(np.float32)
            return self._l2_normalize(matrix)

        if self.provider == "local":
            vecs = self._st_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return self._l2_normalize(vecs)

        if self.provider == "gemini":
            result = self._api_client.models.embed_content(
                model=self.model_name,
                contents=texts,
            )
            vecs = np.array([emb.values for emb in result.embeddings], dtype=np.float32)
            return self._l2_normalize(vecs)

        if self.provider == "openai":
            resp = self._api_client.embeddings.create(model=self.model_name, input=texts)
            vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
            return self._l2_normalize(vecs)

        if self.provider == "ollama":
            vectors: list[list[float]] = []
            for text in texts:
                resp = requests.post(
                    f"{self.settings.ollama_base_url}/api/embeddings",
                    json={"model": self.model_name, "prompt": text},
                    timeout=60,
                )
                resp.raise_for_status()
                vectors.append(resp.json()["embedding"])
            return self._l2_normalize(np.array(vectors, dtype=np.float32))

        raise RuntimeError(f"Backend embedding non géré : {self.provider}")

    def embed_query(self, query: str) -> np.ndarray:
        """Vectorise une requête unique (shape: [1, dim])."""
        return self.embed_texts([query])
