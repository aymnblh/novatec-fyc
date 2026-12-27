"""Module d'évaluation comparative objective entre RAG Vectoriel et GraphRAG."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.llm_provider import LLMClient
from src.vector_rag import RAGResponse


JUDGE_SYSTEM_PROMPT = """Tu es un évaluateur académique impartial comparant une réponse générée à une réponse de référence.
Retourne STRICTEMENT un objet JSON :
{"score": <entier de 1 à 5>, "justification": "<1 phrase courte>"}
Barème :
5 = Tous les maillons causaux et faits clés sont exacts et complets.
4 = Quasi complet, un détail mineur manquant.
3 = Partiellement correct, un maillon intermédiaire important manque.
2 = Très incomplet ou hors-sujet partiel.
1 = Faux ou ne répond pas à la question.
"""


JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "integer"},
        "justification": {"type": "string"},
    },
    "required": ["score", "justification"],
}


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    cleaned = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", cleaned)


def _fact_present(fact: str, text: str) -> bool:
    """Vérifie de façon robuste la présence d'un fait clé dans un texte (tolère espaces/tirets/accents)."""
    f_norm = _norm(fact)
    t_norm = _norm(text)
    if f_norm in t_norm:
        return True
    # Tolère variantes d'espaces dans les nombres/unités (ex. "36 500 €" vs "36500 €")
    f_compact = re.sub(r"[\s\-]+", "", f_norm)
    t_compact = re.sub(r"[\s\-]+", "", t_norm)
    if len(f_compact) >= 4 and f_compact in t_compact:
        return True
    return False


@dataclass
class SystemQuestionEval:
    """Métriques d'un système (RAG ou GraphRAG) sur une question du benchmark."""

    system_name: str
    search_mode: str
    context_fact_recall: float
    answer_fact_recall: float
    source_recall: float
    matched_facts_context: list[str]
    missing_facts_context: list[str]
    matched_facts_answer: list[str]
    missing_facts_answer: list[str]
    sources_found: list[str]
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    answer: str
    graph_paths: list[str]
    llm_judge_score: float | None = None
    llm_judge_note: str | None = None


@dataclass
class QuestionComparison:
    """Comparaison côte à côte sur une question du benchmark."""

    id: str
    category: str
    label: str
    question: str
    expected_facts: list[str]
    expected_sources: list[str]
    reference_answer: str
    vector_rag: SystemQuestionEval
    graph_rag: SystemQuestionEval


def evaluate_response(
    response: RAGResponse,
    question_item: dict[str, Any],
    judge_llm: LLMClient | None = None,
) -> SystemQuestionEval:
    """Calcule les métriques objectives (+ juge LLM optionnel) pour une réponse."""
    expected_facts: list[str] = question_item["expected_facts"]
    expected_sources: list[str] = question_item["expected_sources"]

    matched_ctx = [f for f in expected_facts if _fact_present(f, response.context_text)]
    missing_ctx = [f for f in expected_facts if f not in matched_ctx]

    matched_ans = [f for f in expected_facts if _fact_present(f, response.answer)]
    missing_ans = [f for f in expected_facts if f not in matched_ans]

    ctx_recall = len(matched_ctx) / max(len(expected_facts), 1)
    ans_recall = len(matched_ans) / max(len(expected_facts), 1)

    found_sources_set = set(response.sources)
    src_hits = sum(1 for s in expected_sources if s in found_sources_set)
    src_recall = src_hits / max(len(expected_sources), 1)

    judge_score: float | None = None
    judge_note: str | None = None
    if judge_llm is not None:
        prompt = (
            f"QUESTION : {question_item['question']}\n\n"
            f"RÉPONSE DE RÉFÉRENCE : {question_item['reference_answer']}\n\n"
            f"RÉPONSE ÉVALUÉE ({response.system_name}) :\n{response.answer}\n\n"
            "Note cette réponse de 1 à 5 en JSON."
        )
        try:
            raw = judge_llm.generate(
                JUDGE_SYSTEM_PROMPT,
                prompt,
                json_mode=True,
                json_schema=JUDGE_JSON_SCHEMA,
            )
            parsed = LLMClient.parse_json_response(raw)
            judge_score = float(parsed.get("score", 0))
            judge_note = str(parsed.get("justification", ""))
        except Exception:
            judge_score = None

    return SystemQuestionEval(
        system_name=response.system_name,
        search_mode=response.search_mode,
        context_fact_recall=round(ctx_recall, 4),
        answer_fact_recall=round(ans_recall, 4),
        source_recall=round(src_recall, 4),
        matched_facts_context=matched_ctx,
        missing_facts_context=missing_ctx,
        matched_facts_answer=matched_ans,
        missing_facts_answer=missing_ans,
        sources_found=response.sources,
        retrieval_ms=response.retrieval_ms,
        generation_ms=response.generation_ms,
        total_ms=response.total_ms,
        answer=response.answer,
        graph_paths=response.graph_paths,
        llm_judge_score=judge_score,
        llm_judge_note=judge_note,
    )


def summarize_benchmark(comparisons: list[QuestionComparison]) -> dict[str, Any]:
    """Agrège les scores globalement et par catégorie de questions."""
    by_cat: dict[str, list[QuestionComparison]] = defaultdict(list)
    for comp in comparisons:
        by_cat[comp.category].append(comp)

    def agg(items: list[QuestionComparison]) -> dict[str, Any]:
        return {
            "count": len(items),
            "vector_rag": {
                "context_fact_recall": round(float(np.mean([i.vector_rag.context_fact_recall for i in items])), 4),
                "answer_fact_recall": round(float(np.mean([i.vector_rag.answer_fact_recall for i in items])), 4),
                "source_recall": round(float(np.mean([i.vector_rag.source_recall for i in items])), 4),
                "avg_retrieval_ms": round(float(np.mean([i.vector_rag.retrieval_ms for i in items])), 2),
                "avg_total_ms": round(float(np.mean([i.vector_rag.total_ms for i in items])), 2),
            },
            "graph_rag": {
                "context_fact_recall": round(float(np.mean([i.graph_rag.context_fact_recall for i in items])), 4),
                "answer_fact_recall": round(float(np.mean([i.graph_rag.answer_fact_recall for i in items])), 4),
                "source_recall": round(float(np.mean([i.graph_rag.source_recall for i in items])), 4),
                "avg_retrieval_ms": round(float(np.mean([i.graph_rag.retrieval_ms for i in items])), 2),
                "avg_total_ms": round(float(np.mean([i.graph_rag.total_ms for i in items])), 2),
            },
        }

    return {
        "overall": agg(comparisons),
        "by_category": {cat: agg(items) for cat, items in by_cat.items()},
    }


def export_benchmark_charts(
    comparisons: list[QuestionComparison],
    summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Génère les graphiques comparatifs RAG Vectoriel vs GraphRAG (prêts pour soutenance/rapport)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # --- Panneau 1 : Rappel des faits clés par catégorie ---
    cat_labels_map = {
        "factuelle_1hop": "Factuelles\n(1-hop)",
        "multihop_causal": "Multi-sauts\n(Chaîne causale)",
        "globale_synthese": "Globales\n(Synthèse)",
    }
    ordered_cats = [c for c in ("factuelle_1hop", "multihop_causal", "globale_synthese") if c in summary["by_category"]]
    labels = [cat_labels_map.get(c, c) for c in ordered_cats]
    v_ctx = [summary["by_category"][c]["vector_rag"]["context_fact_recall"] * 100 for c in ordered_cats]
    g_ctx = [summary["by_category"][c]["graph_rag"]["context_fact_recall"] * 100 for c in ordered_cats]
    v_ans = [summary["by_category"][c]["vector_rag"]["answer_fact_recall"] * 100 for c in ordered_cats]
    g_ans = [summary["by_category"][c]["graph_rag"]["answer_fact_recall"] * 100 for c in ordered_cats]

    x = np.arange(len(labels))
    w = 0.28
    ax1 = axes[0]
    b1 = ax1.bar(x - w / 2, v_ctx, w, label="RAG Vectoriel (Contexte)", color="#3B82F6", alpha=0.9)
    b2 = ax1.bar(x + w / 2, g_ctx, w, label="GraphRAG (Contexte)", color="#10B981", alpha=0.9)
    ax1.scatter(x - w / 2, v_ans, color="#1D4ED8", marker="D", s=45, zorder=5, label="RAG (Réponse finale)")
    ax1.scatter(x + w / 2, g_ans, color="#047857", marker="D", s=45, zorder=5, label="GraphRAG (Réponse finale)")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.0f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax1.set_ylim(0, 115)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel("Couverture des faits clés attendus (%)", fontsize=10)
    ax1.set_title("Couverture des faits par type de question", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # --- Panneau 2 : Détail question par question (Q1..Q10) ---
    ax2 = axes[1]
    q_ids = [c.id for c in comparisons]
    vq_scores = [c.vector_rag.context_fact_recall * 100 for c in comparisons]
    gq_scores = [c.graph_rag.context_fact_recall * 100 for c in comparisons]

    y = np.arange(len(q_ids))
    h_bar = 0.36
    ax2.barh(y - h_bar / 2, vq_scores, h_bar, label="RAG Vectoriel", color="#3B82F6", alpha=0.9)
    ax2.barh(y + h_bar / 2, gq_scores, h_bar, label="GraphRAG", color="#10B981", alpha=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(q_ids, fontsize=9.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Rappel des faits clés dans le contexte récupéré (%)", fontsize=10)
    ax2.set_title("Détail par question (Q1–Q3: 1-hop | Q4–Q8: Multi-hop | Q9–Q10: Global)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=9)

    fig.suptitle(
        "Benchmark Comparatif RAG Vectoriel vs GraphRAG — Cas NOVATEC (Projet Alpha / E-Drive 400)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def export_markdown_report(
    comparisons: list[QuestionComparison],
    summary: dict[str, Any],
    run_meta: dict[str, Any],
    output_path: Path,
) -> Path:
    """Génère un rapport Markdown complet prêt à être intégré dans un dossier scolaire."""
    cat_titles = {
        "factuelle_1hop": "Questions factuelles directes (1-hop)",
        "multihop_causal": "Raisonnement multi-sauts & chaîne causale (Multi-hop)",
        "globale_synthese": "Questions globales & synthèse transversale",
    }

    lines: list[str] = [
        "# Rapport Comparatif — RAG Vectoriel vs GraphRAG (Corpus NOVATEC)",
        "",
        "## 1. Configuration expérimentale",
        "",
        f"- **Corpus** : NOVATEC SAS (`{run_meta.get('num_documents', 12)}` documents internes, `{run_meta.get('num_chunks', 0)}` chunks)",
        f"- **LLM** : `{run_meta.get('llm_provider')}` (`{run_meta.get('llm_model')}`)",
        f"- **Embeddings** : `{run_meta.get('embedding_backend')}`",
        f"- **Base Vectorielle (RAG)** : `{run_meta.get('vector_store')}` (top_k = `{run_meta.get('vector_top_k')}`)",
        f"- **Graphe de Connaissances (GraphRAG)** : `{run_meta.get('num_nodes')}` entités, `{run_meta.get('num_edges')}` relations, `{run_meta.get('num_communities')}` communautés (`{run_meta.get('extraction_mode')}`)",
        "",
        "## 2. Résultats globaux par catégorie",
        "",
        "| Catégorie | Nb Q. | RAG — Faits contexte | GraphRAG — Faits contexte | RAG — Faits réponse | GraphRAG — Faits réponse | RAG — Sources | GraphRAG — Sources |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cat in ("factuelle_1hop", "multihop_causal", "globale_synthese"):
        if cat not in summary["by_category"]:
            continue
        c = summary["by_category"][cat]
        vr, gr = c["vector_rag"], c["graph_rag"]
        lines.append(
            f"| {cat_titles.get(cat, cat)} | {c['count']} | "
            f"{vr['context_fact_recall']*100:.1f}% | **{gr['context_fact_recall']*100:.1f}%** | "
            f"{vr['answer_fact_recall']*100:.1f}% | **{gr['answer_fact_recall']*100:.1f}%** | "
            f"{vr['source_recall']*100:.1f}% | **{gr['source_recall']*100:.1f}%** |"
        )

    ov = summary["overall"]
    lines.append(
        f"| **TOTAL GLOBAL** | **{ov['count']}** | "
        f"**{ov['vector_rag']['context_fact_recall']*100:.1f}%** | **{ov['graph_rag']['context_fact_recall']*100:.1f}%** | "
        f"**{ov['vector_rag']['answer_fact_recall']*100:.1f}%** | **{ov['graph_rag']['answer_fact_recall']*100:.1f}%** | "
        f"**{ov['vector_rag']['source_recall']*100:.1f}%** | **{ov['graph_rag']['source_recall']*100:.1f}%** |"
    )

    lines.extend(
        [
            "",
            "### Latence moyenne (récupération / totale)",
            "",
            f"- **RAG Vectoriel** : récupération `{ov['vector_rag']['avg_retrieval_ms']} ms` | totale `{ov['vector_rag']['avg_total_ms']} ms`",
            f"- **GraphRAG** : récupération `{ov['graph_rag']['avg_retrieval_ms']} ms` | totale `{ov['graph_rag']['avg_total_ms']} ms`",
            "",
            "## 3. Étude de cas phare : l'enquête sur le report du Projet Alpha (Q4)",
            "",
        ]
    )

    q4 = next((c for c in comparisons if c.id == "Q4"), None)
    if q4 is not None:
        lines.extend(
            [
                f"> **Question Q4** : *{q4.question}*",
                "",
                f"- **RAG Vectoriel** : `{q4.vector_rag.context_fact_recall*100:.0f}%` des maillons retrouvés dans le contexte.",
                f"  - Faits trouvés : {', '.join(q4.vector_rag.matched_facts_context) or 'aucun'}",
                f"  - **Maillons manquants** : {', '.join(q4.vector_rag.missing_facts_context) or 'aucun'}",
                f"  - Sources récupérées : `{', '.join(q4.vector_rag.sources_found)}`",
                f"- **GraphRAG** : `{q4.graph_rag.context_fact_recall*100:.0f}%` des maillons retrouvés dans le contexte.",
                f"  - Faits trouvés : {', '.join(q4.graph_rag.matched_facts_context) or 'aucun'}",
                f"  - Maillons manquants : {', '.join(q4.graph_rag.missing_facts_context) or 'aucun'}",
                f"  - Sources reliées par le graphe : `{', '.join(q4.graph_rag.sources_found)}`",
                "",
                "**Chemins causaux extraits par GraphRAG :**",
                "",
            ]
        )
        for p in q4.graph_rag.graph_paths[:6]:
            lines.append(f"- `{p}`")

    lines.extend(
        [
            "",
            "## 4. Détail complet question par question",
            "",
            "| ID | Catégorie | RAG Contexte | GraphRAG Contexte | RAG Réponse | GraphRAG Réponse | Maillons manqués (RAG) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for c in comparisons:
        missed = ", ".join(c.vector_rag.missing_facts_context) or "—"
        lines.append(
            f"| {c.id} | {c.label} | {c.vector_rag.context_fact_recall*100:.0f}% | "
            f"**{c.graph_rag.context_fact_recall*100:.0f}%** | "
            f"{c.vector_rag.answer_fact_recall*100:.0f}% | **{c.graph_rag.answer_fact_recall*100:.0f}%** | {missed} |"
        )

    lines.extend(
        [
            "",
            "## 5. Enseignements clés pour la comparaison RAG vs GraphRAG",
            "",
            "1. **Questions factuelles directes (1-hop, Q1–Q3)** : le RAG vectoriel est rapide, simple et très efficace lorsque toute la réponse réside dans un seul document fortement similaire à la question.",
            "2. **Raisonnement multi-sauts (Multi-hop, Q4–Q8)** : le RAG vectoriel souffre du *fossé lexical/sémantique* — la question parle du *report au 6 octobre* et de l'*E-Drive 400*, alors que la cause racine (*panne du four F-2* chez *Beta Mécanique*) ne mentionne jamais ni le Projet Alpha ni le 6 octobre. GraphRAG comble ce fossé en traversant les relations explicites (`Projet Alpha → Pièces X47 → Beta Mécanique → Four F-2` et `Pièces X47 → Cellule A3 → Équipe Qualité → Report 6 octobre`).",
            "3. **Questions globales (Q9–Q10)** : le RAG vectoriel reste limité à une fenêtre locale de `top_k` extraits, tandis que GraphRAG exploite les **résumés de communautés** pour fournir une vue transversale du corpus.",
            "4. **Compromis ingénierie** : GraphRAG demande un coût d'indexation supérieur (extraction d'entités/relations et résumés de communautés) mais offre une explicabilité forte (chemins causaux traçables) et un avantage décisif dès que la connaissance est fragmentée entre plusieurs documents.",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def save_benchmark_json(
    comparisons: list[QuestionComparison],
    summary: dict[str, Any],
    run_meta: dict[str, Any],
    output_path: Path,
) -> Path:
    payload = {
        "meta": run_meta,
        "summary": summary,
        "comparisons": [asdict(c) for c in comparisons],
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path
