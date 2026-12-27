"""Tests d'intégration automatisés pour le comparateur RAG Vectoriel vs GraphRAG (NOVATEC)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.document_loader import chunk_documents, load_documents
from src.evaluator import evaluate_response
from src.graph_rag import GraphRAG
from src.llm_provider import EmbeddingClient, LLMClient
from src.vector_rag import VectorRAG


def run_all_tests() -> None:
    settings = Settings.from_env(
        llm_provider="local_extractive",
        embedding_provider="tfidf",
        vector_store="faiss",
    )

    # 1. Chargement corpus NOVATEC
    docs = load_documents(settings.data_dir)
    assert len(docs) == 12, f"Attendu 12 documents NOVATEC, trouvé {len(docs)}"
    chunks = chunk_documents(docs, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    assert len(chunks) >= 24, f"Trop peu de chunks générés : {len(chunks)}"

    llm = LLMClient(settings)
    emb = EmbeddingClient(settings)

    # 2. RAG Vectoriel
    vrag = VectorRAG(settings, llm, emb)
    v_stats = vrag.index(chunks)
    assert v_stats["num_chunks"] == len(chunks)

    # 3. GraphRAG
    grag = GraphRAG(settings, llm, emb)
    g_stats = grag.build_or_load(docs, chunks, force_rebuild=True)
    assert g_stats["num_nodes"] >= 15, f"Graphe trop petit : {g_stats}"
    assert g_stats["num_edges"] >= 20, f"Trop peu de relations : {g_stats}"
    assert g_stats["num_communities"] >= 2, f"Communautés non détectées : {g_stats}"

    # 4. Vérification sur la question phare Q4 (chaîne causale complète multi-hop)
    questions = json.loads(settings.benchmark_path.read_text(encoding="utf-8"))
    q4 = next(q for q in questions if q["id"] == "Q4")

    v_q4 = evaluate_response(vrag.query(q4["question"]), q4)
    g_q4 = evaluate_response(grag.query(q4["question"]), q4)

    assert g_q4.context_fact_recall == 1.0, (
        f"GraphRAG devrait couvrir 100 % de la chaîne causale Q4, manquants : {g_q4.missing_facts_context}"
    )
    assert g_q4.context_fact_recall > v_q4.context_fact_recall, (
        f"Sur Q4 (multi-hop), GraphRAG ({g_q4.context_fact_recall}) doit surpasser RAG ({v_q4.context_fact_recall})"
    )

    # 5. Vérification sur une question globale (Q9)
    q9 = next(q for q in questions if q["id"] == "Q9")
    g_q9 = evaluate_response(grag.query(q9["question"]), q9)
    assert g_q9.search_mode == "global_communities"
    assert g_q9.context_fact_recall >= 0.8, f"Couverture Q9 insuffisante : {g_q9.missing_facts_context}"

    # 6. Vérification exports visuels
    png_path = grag.export_png()
    html_path = grag.export_html()
    assert png_path.exists() and png_path.stat().st_size > 10_000
    assert html_path.exists() and html_path.stat().st_size > 1_000

    print(
        f"ALL TESTS PASSED | Docs={len(docs)} | Chunks={len(chunks)} | "
        f"Graph=({g_stats['num_nodes']}N, {g_stats['num_edges']}E, {g_stats['num_communities']}C) | "
        f"Q4 RAG={v_q4.context_fact_recall*100:.0f}% vs GraphRAG={g_q4.context_fact_recall*100:.0f}%"
    )


if __name__ == "__main__":
    run_all_tests()
