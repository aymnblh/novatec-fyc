"""Script principal du benchmark comparatif RAG Vectoriel vs GraphRAG (Google Gemini API)."""

from __future__ import annotations

import argparse
import json
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import Settings
from src.document_loader import chunk_documents, load_documents
from src.evaluator import (
    QuestionComparison,
    evaluate_response,
    export_benchmark_charts,
    export_markdown_report,
    save_benchmark_json,
    summarize_benchmark,
)
from src.graph_rag import GraphRAG
from src.llm_provider import EmbeddingClient, LLMClient
from src.vector_rag import VectorRAG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exécute le benchmark complet RAG Vectoriel vs GraphRAG via Google Gemini API."
    )
    parser.add_argument("--model", default=None, help="Modèle Gemini (défaut : gemini-helium)")
    parser.add_argument("--embedding-model", default=None, help="Modèle embeddings (défaut : gemini-embedding-001)")
    parser.add_argument("--top-k", type=int, default=None, help="Nombre de chunks pour le RAG vectoriel")
    parser.add_argument(
        "--rebuild-graph",
        action="store_true",
        help="Force la reconstruction du graphe de connaissances via Gemini API",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()

    settings = Settings.from_env(
        gemini_model=args.model,
        gemini_embedding_model=args.embedding_model,
        vector_top_k=args.top_k,
    )

    console.print(
        Panel.fit(
            f"[bold cyan]Benchmark RAG Vectoriel (FAISS) vs GraphRAG (Neo4j) — NOVATEC[/bold cyan]\n"
            f"Gemini : [green]{settings.gemini_model}[/green] | "
            f"Embeddings : [yellow]{settings.gemini_embedding_model}[/yellow] | "
            f"Neo4j : [magenta]{settings.neo4j_uri}[/magenta]",
            border_style="cyan",
        )
    )

    documents = load_documents(settings.data_dir)
    chunks = chunk_documents(documents, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    console.print(f"📄 [bold]{len(documents)}[/bold] documents chargés → [bold]{len(chunks)}[/bold] chunks indexables.")

    llm_client = LLMClient(settings)
    emb_client = EmbeddingClient(settings)

    vector_rag = VectorRAG(settings, llm_client, emb_client)
    v_stats = vector_rag.index(chunks)
    console.print(
        f"🔹 [bold blue]RAG Vectoriel prêt[/bold blue] : {v_stats['vector_store']} | "
        f"{v_stats['embedding_backend']} | dim={v_stats['embedding_dim']} ({v_stats['index_ms']} ms)"
    )

    graph_rag = GraphRAG(settings, llm_client, emb_client)
    g_stats = graph_rag.build_or_load(documents, chunks, force_rebuild=args.rebuild_graph)
    console.print(
        f"🔸 [bold green]GraphRAG prêt[/bold green] : {g_stats['num_nodes']} entités, "
        f"{g_stats['num_edges']} relations, {g_stats['num_communities']} communautés "
        f"[{g_stats['extraction_mode']}] ({g_stats['build_ms']} ms)"
    )

    png_path = graph_rag.export_png()
    html_path = graph_rag.export_html()
    console.print(f"🕸️  Visualisations du graphe exportées : [underline]{png_path}[/underline] & [underline]{html_path}[/underline]")

    questions = json.loads(settings.benchmark_path.read_text(encoding="utf-8"))
    judge = llm_client if settings.enable_llm_judge else None
    comparisons: list[QuestionComparison] = []

    console.print(f"\n🚀 Exécution du benchmark sur [bold]{len(questions)}[/bold] questions...\n")
    for q in questions:
        v_resp = vector_rag.query(q["question"])
        g_resp = graph_rag.query(q["question"])

        v_eval = evaluate_response(v_resp, q, judge_llm=judge)
        g_eval = evaluate_response(g_resp, q, judge_llm=judge)

        comparisons.append(
            QuestionComparison(
                id=q["id"],
                category=q["category"],
                label=q["label"],
                question=q["question"],
                expected_facts=q["expected_facts"],
                expected_sources=q["expected_sources"],
                reference_answer=q["reference_answer"],
                vector_rag=v_eval,
                graph_rag=g_eval,
            )
        )
        console.print(
            f"  [bold]{q['id']}[/bold] ({q['label']}) → "
            f"RAG ctx=[blue]{v_eval.context_fact_recall*100:5.1f}%[/blue] "
            f"ans=[blue]{v_eval.answer_fact_recall*100:5.1f}%[/blue] | "
            f"GraphRAG ctx=[green]{g_eval.context_fact_recall*100:5.1f}%[/green] "
            f"ans=[green]{g_eval.answer_fact_recall*100:5.1f}%[/green]"
        )

    summary = summarize_benchmark(comparisons)
    table = Table(title="\nRésumé comparatif par catégorie", show_lines=True)
    table.add_column("Catégorie", style="bold")
    table.add_column("RAG\nFaits contexte", justify="right", style="blue")
    table.add_column("GraphRAG\nFaits contexte", justify="right", style="green")
    table.add_column("RAG\nFaits réponse", justify="right", style="blue")
    table.add_column("GraphRAG\nFaits réponse", justify="right", style="green")
    table.add_column("RAG\nSources", justify="right", style="cyan")
    table.add_column("GraphRAG\nSources", justify="right", style="bright_green")

    for cat in ("factuelle_1hop", "multihop_causal", "globale_synthese"):
        if cat not in summary["by_category"]:
            continue
        c = summary["by_category"][cat]
        table.add_row(
            cat,
            f"{c['vector_rag']['context_fact_recall']*100:.1f}%",
            f"{c['graph_rag']['context_fact_recall']*100:.1f}%",
            f"{c['vector_rag']['answer_fact_recall']*100:.1f}%",
            f"{c['graph_rag']['answer_fact_recall']*100:.1f}%",
            f"{c['vector_rag']['source_recall']*100:.1f}%",
            f"{c['graph_rag']['source_recall']*100:.1f}%",
        )

    ov = summary["overall"]
    table.add_row(
        "[bold]GLOBAL[/bold]",
        f"[bold]{ov['vector_rag']['context_fact_recall']*100:.1f}%[/bold]",
        f"[bold]{ov['graph_rag']['context_fact_recall']*100:.1f}%[/bold]",
        f"[bold]{ov['vector_rag']['answer_fact_recall']*100:.1f}%[/bold]",
        f"[bold]{ov['graph_rag']['answer_fact_recall']*100:.1f}%[/bold]",
        f"[bold]{ov['vector_rag']['source_recall']*100:.1f}%[/bold]",
        f"[bold]{ov['graph_rag']['source_recall']*100:.1f}%[/bold]",
    )
    console.print(table)

    run_meta = {
        "num_documents": len(documents),
        "num_chunks": len(chunks),
        "llm_provider": "gemini",
        "llm_model": settings.gemini_model,
        "embedding_backend": emb_client.active_backend,
        "vector_store": vector_rag.active_store,
        "vector_top_k": settings.vector_top_k,
        **g_stats,
    }
    json_path = save_benchmark_json(comparisons, summary, run_meta, settings.output_dir / "benchmark_results.json")
    md_path = export_markdown_report(comparisons, summary, run_meta, settings.output_dir / "benchmark_report.md")
    chart_path = export_benchmark_charts(comparisons, summary, settings.output_dir / "benchmark_charts.png")

    console.print("\n✅ [bold green]Livrables générés avec succès :[/bold green]")
    console.print(f"   • Rapport Markdown : {md_path}")
    console.print(f"   • Graphiques PNG   : {chart_path}")
    console.print(f"   • Résultats JSON   : {json_path}")
    console.print(f"   • Graphe PNG       : {png_path}")
    console.print(f"   • Graphe Interactif: {html_path}")
    graph_rag.close()


if __name__ == "__main__":
    main()
