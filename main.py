"""Interface CLI interactive pour comparer RAG Vectoriel et GraphRAG côte à côte sur NOVATEC."""

from __future__ import annotations

import argparse
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel

from src.config import Settings
from src.document_loader import chunk_documents, load_documents
from src.graph_rag import GraphRAG
from src.llm_provider import EmbeddingClient, LLMClient
from src.vector_rag import RAGResponse, VectorRAG


FLAGSHIP_QUESTION = (
    "Pourquoi le lancement de l'E-Drive 400 (Projet Alpha) est-il reporté au 6 octobre 2026 ? "
    "Retracez toute la chaîne causale depuis l'incident technique d'origine jusqu'à la décision finale."
)


def render_comparison(console: Console, v_resp: RAGResponse, g_resp: RAGResponse) -> None:
    """Affiche les réponses RAG Vectoriel et GraphRAG côte à côte dans le terminal."""
    v_meta = (
        f"[dim]Mode : {v_resp.search_mode} | Latence : {v_resp.total_ms} ms "
        f"(récup. {v_resp.retrieval_ms} ms)[/dim]\n"
        f"[bold blue]Sources ({len(v_resp.sources)}) :[/bold blue] {', '.join(v_resp.sources)}\n\n"
        f"{v_resp.answer}"
    )

    paths_preview = ""
    if g_resp.graph_paths:
        top_paths = "\n".join(f"  • {p}" for p in g_resp.graph_paths[:4])
        paths_preview = f"\n[bold yellow]Chemins multi-sauts détectés :[/bold yellow]\n{top_paths}\n"

    g_meta = (
        f"[dim]Mode : {g_resp.search_mode} | Latence : {g_resp.total_ms} ms "
        f"(récup. {g_resp.retrieval_ms} ms)[/dim]\n"
        f"[bold green]Entités d'ancrage :[/bold green] {', '.join(g_resp.matched_entities)}\n"
        f"[bold green]Sources reliées ({len(g_resp.sources)}) :[/bold green] {', '.join(g_resp.sources)}"
        f"{paths_preview}\n"
        f"{g_resp.answer}"
    )

    panel_v = Panel(v_meta, title="[bold blue]RAG Vectoriel Classique[/bold blue]", border_style="blue")
    panel_g = Panel(g_meta, title="[bold green]GraphRAG (Graphe + Communautés)[/bold green]", border_style="green")
    console.print(Columns([panel_v, panel_g], equal=True, expand=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Comparateur interactif RAG Vectoriel vs GraphRAG — Corpus NOVATEC."
    )
    parser.add_argument("--question", "-q", type=str, default=None, help="Poser une question unique puis quitter")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Lance la démonstration phare sur la chaîne causale du retard du Projet Alpha",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "groq", "ollama", "local_extractive"],
        default=None,
        help="Surcharge LLM_PROVIDER du fichier .env",
    )
    parser.add_argument("--model", default=None, help="Surcharge LLM_MODEL du fichier .env")
    parser.add_argument(
        "--embedding",
        choices=["local", "tfidf", "gemini", "openai", "ollama"],
        default=None,
        help="Surcharge EMBEDDING_PROVIDER du fichier .env",
    )
    parser.add_argument(
        "--vector-store",
        choices=["faiss", "chromadb"],
        default=None,
        help="Base vectorielle à utiliser (faiss ou chromadb)",
    )
    parser.add_argument("--rebuild-graph", action="store_true", help="Reconstruit le graphe de connaissances")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    settings = Settings.from_env(
        llm_provider=args.provider,
        llm_model=args.model,
        embedding_provider=args.embedding,
        vector_store=args.vector_store,
    )

    console.print(
        Panel.fit(
            f"[bold cyan]Comparateur RAG Vectoriel vs GraphRAG — Cas NOVATEC[/bold cyan]\n"
            f"LLM: [green]{settings.llm_provider}[/green] ({settings.llm_model}) | "
            f"Embeddings: [yellow]{settings.embedding_provider}[/yellow] | "
            f"Store: [magenta]{settings.vector_store}[/magenta]",
            border_style="cyan",
        )
    )

    documents = load_documents(settings.data_dir)
    chunks = chunk_documents(documents, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    llm_client = LLMClient(settings)
    emb_client = EmbeddingClient(settings)

    vector_rag = VectorRAG(settings, llm_client, emb_client)
    vector_rag.index(chunks)

    graph_rag = GraphRAG(settings, llm_client, emb_client)
    g_stats = graph_rag.build_or_load(documents, chunks, force_rebuild=args.rebuild_graph)
    graph_rag.export_png()
    graph_rag.export_html()

    console.print(
        f"✅ Prêt : {len(documents)} documents ({len(chunks)} chunks) | "
        f"Graphe : {g_stats['num_nodes']} entités, {g_stats['num_edges']} relations, "
        f"{g_stats['num_communities']} communautés.\n"
    )

    if args.demo or args.question:
        q = args.question or FLAGSHIP_QUESTION
        console.print(f"[bold]Question :[/bold] {q}\n")
        v_resp = vector_rag.query(q)
        g_resp = graph_rag.query(q)
        render_comparison(console, v_resp, g_resp)
        return

    # Mode interactif REPL
    console.print(
        "[dim]Tapez votre question sur NOVATEC (ou 'demo' pour la question phare, 'quit' pour quitter).[/dim]\n"
    )
    while True:
        try:
            q = console.input("[bold cyan]Question NOVATEC > [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"quit", "exit", "q"}:
            break
        if q.lower() == "demo":
            q = FLAGSHIP_QUESTION
            console.print(f"[italic]{q}[/italic]\n")

        v_resp = vector_rag.query(q)
        g_resp = graph_rag.query(q)
        render_comparison(console, v_resp, g_resp)
        console.print()


if __name__ == "__main__":
    main()
