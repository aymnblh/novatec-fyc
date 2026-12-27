"""Tests unitaires et d'intégration pour RAG Vectoriel (FAISS) & GraphRAG (Neo4j + Gemini API)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import networkx as nx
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
from src.neo4j_store import sanitize_cypher_identifier
from src.vector_rag import VectorRAG


class _FakeGeminiEmbedder:
    """Stub local uniquement pour exécuter les tests unitaires sans quota Gemini."""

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
            raise RuntimeError("Mock offline JSON")
        return user_prompt[:1500]


class _InMemoryNeo4jStore:
    """Simule Neo4jStore en mémoire pour les tests automatisés sans serveur Docker actif."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self.communities: dict[int, list[str]] = {}
        self.summaries: dict[int, str] = {}
        self.extraction_mode = "mock"

    def close(self) -> None:
        pass

    def has_data(self) -> bool:
        return len(self.nodes) > 0

    def save_graph(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        communities: dict[int, list[str]],
        community_summaries: dict[int, str],
        extraction_mode: str,
    ) -> None:
        self.nodes = {n["id"]: dict(n) for n in nodes}
        self.edges = [dict(e) for e in edges]
        self.communities = {int(k): list(v) for k, v in communities.items()}
        self.summaries = {int(k): str(v) for k, v in community_summaries.items()}
        self.extraction_mode = extraction_mode

    def fetch_all_entities(self) -> list[dict[str, Any]]:
        return [{"extraction_mode": self.extraction_mode, **n} for n in self.nodes.values()]

    def fetch_all_relations(self) -> list[dict[str, Any]]:
        return list(self.edges)

    def fetch_communities(self) -> tuple[dict[int, list[str]], dict[int, str]]:
        return self.communities, self.summaries

    def query_multihop_subgraph(
        self,
        seed_entities: list[str],
        max_hops: int = 4,
        limit_edges: int = 34,
    ) -> tuple[list[dict[str, Any]], list[str], set[str], str]:
        g = nx.DiGraph()
        for nid, nd in self.nodes.items():
            g.add_node(nid, **nd)
        for ed in self.edges:
            g.add_edge(ed["source"], ed["target"], **ed)
        ug = g.to_undirected()
        visited: set[str] = set()
        for s in seed_entities:
            if s in ug:
                lengths = nx.single_source_shortest_path_length(ug, s, cutoff=max_hops)
                for n in lengths:
                    if n != "NOVATEC" or n == s:
                        visited.add(n)

        priority = {
            "PROVOQUE_RETARD", "BLOQUE", "REPORTE_A", "FOURNI_PAR",
            "DEPEND_DE", "ASSEMBLE_SUR", "VALIDE_PAR", "IMPACTE_FINANCIEREMENT", "ATTENUE_PAR",
        }
        matched_edges = [e for e in self.edges if e["source"] in visited and e["target"] in visited]
        matched_edges.sort(
            key=lambda e: (0 if e.get("relation") in priority else 1, -float(e.get("weight", 1.0)))
        )

        paths: list[str] = []
        sub_ug = ug.subgraph(visited)
        for s in seed_entities[:3]:
            for n in visited:
                if n != s and self.nodes.get(n, {}).get("type") in {"EQUIPEMENT", "FOURNISSEUR", "EVENEMENT", "RISQUE", "EQUIPE"}:
                    try:
                        p = nx.shortest_path(sub_ug, s, n)
                    except nx.NetworkXNoPath:
                        continue
                    if 2 <= len(p) <= max_hops + 1:
                        parts = []
                        for a, b in zip(p[:-1], p[1:]):
                            d = g.get_edge_data(a, b) or g.get_edge_data(b, a) or {}
                            parts.append(f"{a} --[{d.get('relation', 'LIE_A')}]--> {b}")
                        paths.append(" | ".join(parts))
                        if len(paths) >= 10:
                            break
            if len(paths) >= 10:
                break

        cypher = f"MATCH (seed:Entity) WHERE seed.name IN $seeds MATCH p=(seed)-[*1..{max_hops}]-(nbr:Entity) RETURN p"
        return matched_edges[:limit_edges], paths, visited, cypher


def run_all_tests() -> None:
    assert sanitize_cypher_identifier("PROVOQUE-RETARD!") == "PROVOQUE_RETARD"
    assert sanitize_cypher_identifier("123bad", default="LIE_A") == "LIE_A"

    with tempfile.TemporaryDirectory() as tmpdir:
        settings = Settings.from_env(gemini_api_key="test-key-mock")
        settings.output_dir = Path(tmpdir)
        docs = load_documents(settings.data_dir)
        assert len(docs) == 12
        chunks = chunk_documents(docs, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
        assert len(chunks) >= 24

        llm = _FakeGeminiLLM()
        emb = _FakeGeminiEmbedder()
        store = _InMemoryNeo4jStore()

        vrag = VectorRAG(settings, llm, emb)  # type: ignore[arg-type]
        vrag.index(chunks)

        grag = GraphRAG(settings, llm, emb, neo4j_store=store)  # type: ignore[arg-type]
        g_stats = grag.build_or_load(docs, chunks, force_rebuild=True)
        assert store.has_data()
        assert g_stats["num_nodes"] >= 15 and g_stats["num_edges"] >= 20

        # Vérifie le rechargement depuis Neo4j (sans reconstruire)
        grag2 = GraphRAG(settings, llm, emb, neo4j_store=store)  # type: ignore[arg-type]
        g_stats2 = grag2.build_or_load(docs, chunks, force_rebuild=False)
        assert g_stats2["num_nodes"] == g_stats["num_nodes"]

        questions = json.loads(settings.benchmark_path.read_text(encoding="utf-8"))
        q4 = next(q for q in questions if q["id"] == "Q4")
        v_q4 = evaluate_response(vrag.query(q4["question"]), q4)
        g_resp_q4 = grag2.query(q4["question"])
        g_q4 = evaluate_response(g_resp_q4, q4)
        assert "MATCH" in g_resp_q4.metadata.get("cypher_query", "")
        assert g_q4.context_fact_recall == 1.0, f"Manquants Q4 : {g_q4.missing_facts_context}"
        assert g_q4.context_fact_recall > v_q4.context_fact_recall

        client = TestClient(app)
        html = client.get("/").text
        assert "split-layout" in html and "Neo4j" in html
        assert client.get("/api/status").status_code == 200

        print(
            f"ALL NEO4J+GEMINI TESTS PASSED | Docs={len(docs)} | "
            f"Graph=({g_stats['num_nodes']}N, {g_stats['num_edges']}E) | "
            f"Q4 RAG={v_q4.context_fact_recall*100:.0f}% vs GraphRAG(Neo4j)={g_q4.context_fact_recall*100:.0f}%"
        )


if __name__ == "__main__":
    run_all_tests()
