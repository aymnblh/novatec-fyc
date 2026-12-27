"""Pipeline GraphRAG complet : Graphe de Connaissances, Communautés, Recherche Locale Multi-Hop & Globale."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from src.config import Settings
from src.document_loader import Chunk, Document
from src.llm_provider import EmbeddingClient, LLMClient
from src.neo4j_store import Neo4jStore
from src.vector_rag import RAGResponse, RetrievedChunk


EXTRACTION_SYSTEM_PROMPT = """Tu es un expert en extraction de graphes de connaissances industriels (Knowledge Graph).
À partir d'un document d'entreprise en français, extrais les ENTITÉS clés et les RELATIONS orientées entre elles.
Réponds STRICTEMENT en JSON valide respectant exactement ce schéma :
{
  "entities": [
    {"name": "Nom canonique", "type": "PROJET|PRODUIT|COMPOSANT|FOURNISSEUR|EQUIPEMENT|EQUIPE|PERSONNE|CLIENT|EVENEMENT|NORME|RISQUE|ENTREPRISE", "description": "Courte description factuelle"}
  ],
  "relations": [
    {"source": "Nom canonique entité source", "target": "Nom canonique entité cible", "relation": "TYPE_RELATION_EN_MAJUSCULES", "description": "Explication factuelle courte avec dates/chiffres", "weight": 1.0}
  ]
}
Consignes critiques :
- Capture en priorité les relations de dépendance (DEPEND_DE), d'approvisionnement (FOURNI_PAR), de panne/incident (SUBIT_PANNE, PROVOQUE, BLOQUE, RETARDE), d'assemblage (ASSEMBLE_SUR), de validation (VALIDE_PAR), de report (REPORTE_A) et d'impact financier/risque (GENERE_SURCOUT, EXPOSE_A, ATTENUE_PAR).
- Utilise des noms canoniques cohérents (ex. "Projet Alpha", "E-Drive 400", "Pièces X47", "Beta Mécanique", "Four F-2", "Cellule d'assemblage A3", "Équipe Qualité", "Report au 6 octobre 2026", "Four interne F-1").
"""

EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["name", "type", "description"],
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "relation": {"type": "string"},
                    "description": {"type": "string"},
                    "weight": {"type": "number"},
                },
                "required": ["source", "target", "relation", "description"],
            },
        },
    },
    "required": ["entities", "relations"],
}


COMMUNITY_SUMMARY_SYSTEM_PROMPT = """Tu es un architecte GraphRAG chargé de rédiger un résumé synthétique d'une communauté d'entités dans un graphe de connaissances d'entreprise.
Résume en 3 à 5 phrases claires en français : les acteurs/composants principaux de la communauté, leurs relations clés, les causalités/risques et les chiffres ou dates marquants.
Ne rajoute aucun fait absent des triplets fournis.
"""

GRAPHRAG_ANSWER_SYSTEM_PROMPT = """Tu es un analyste industriel senior chez NOVATEC utilisant un moteur GraphRAG (graphe de connaissances + communautés + sources documentaires liées).
Réponds en français de manière rigoureuse, complète et structurée en t'appuyant UNIQUEMENT sur le CONTEXTE fourni (chaînes causales du graphe, relations, résumés de communautés et extraits documentaires vérifiés).
Consignes :
- Lorsque la question porte sur un retard, un incident ou un lien entre éléments, explicite clairement toute la chaîne de causalité étape par étape (ex. A → B → C → D).
- Distingue soigneusement les équipements internes (ex. Four interne F-1) des équipements fournisseurs externes (ex. Four F-2 chez Beta Mécanique) si pertinent.
- Cite les documents sources entre crochets [nom_fichier.md] et inclus les dates et chiffres exacts présents dans le contexte.
"""


# Table d'alias légers pour la résolution d'entités (Entity Resolution)
ENTITY_CANONICAL_PATTERNS: list[tuple[str, str, str]] = [
    (r"\bprojet\s+alpha\b", "Projet Alpha", "PROJET"),
    (r"\bprojet\s+gamma\b", "Projet Gamma", "PROJET"),
    (r"\be[\-\s]?drive\s*400\b", "E-Drive 400", "PRODUIT"),
    (r"\be[\-\s]?drive\s*200(?:\s*gen2)?\b", "E-Drive 200", "PRODUIT"),
    (r"\be[\-\s]?drive\s*600(?:\s*hd)?\b", "E-Drive 600 HD", "PRODUIT"),
    (r"\bpi[eè]ces?\s+x47\b|\bx47\b|\bnvt-x47-rev3\b", "Pièces X47", "COMPOSANT"),
    (r"\bonduleurs?\s+(?:sic\s+)?inv[\-\s]?90\b|\binv[\-\s]?90\b", "Onduleurs INV-90", "COMPOSANT"),
    (r"\bcapteurs?\s+(?:de\s+position\s+magn[eé]tiques\s+)?hall[\-\s]?h8\b|\bhall[\-\s]?h8\b", "Capteurs Hall-H8", "COMPOSANT"),
    (r"\b(?:carters?\s+(?:aluminium\s+moul[eé]\s+haute\s+pression\s+)?|pi[eè]ces?\s+)y12\b|\by12\b", "Pièces Y12", "COMPOSANT"),
    (r"\bbeta\s+m[eé]canique(?:\s+sas)?\b", "Beta Mécanique", "FOURNISSEUR"),
    (r"\belectrovolt(?:\s+systems)?\b", "ElectroVolt Systems", "FOURNISSEUR"),
    (r"\balpha\s+fonderie\b", "Alpha Fonderie", "FOURNISSEUR"),
    (r"\bfonderie\s+alpine\b", "Fonderie Alpine", "FOURNISSEUR"),
    (r"\bsiliciumtech\b", "SiliciumTech", "FOURNISSEUR"),
    (r"\bpr[eé]cision\s+rh[oô]ne\b", "Précision Rhône", "FOURNISSEUR"),
    (r"\bfour\s+f[\-\s]?2\b", "Four F-2", "EQUIPEMENT"),
    (r"\bfour\s+(?:de\s+s[eé]chage\s+r[eé]sine\s+)?(?:interne\s+)?f[\-\s]?1\b", "Four interne F-1", "EQUIPEMENT"),
    (r"\bcellule(?:\s+d['’]assemblage)?\s+a3\b", "Cellule d'assemblage A3", "EQUIPEMENT"),
    (r"\bcellule(?:\s+d['’]assemblage)?\s+a2\b", "Cellule d'assemblage A2", "EQUIPEMENT"),
    (r"\bcellule(?:\s+d['’]assemblage)?\s+a1\b", "Cellule d'assemblage A1", "EQUIPEMENT"),
    (r"\b[eé]quipe\s+qualit[eé]\b|\bdirection\s+qualit[eé]\b", "Équipe Qualité", "EQUIPE"),
    (r"\bvoltmobil(?:\s+utilitaires)?\b", "VoltMobil Utilitaires", "CLIENT"),
    (r"\bclaire\s+moreau\b", "Claire Moreau", "PERSONNE"),
    (r"\bsophie\s+laurent\b", "Sophie Laurent", "PERSONNE"),
    (r"\bjulien\s+roche\b", "Julien Roche", "PERSONNE"),
    (r"\bmarc\s+delacroix\b", "Marc Delacroix", "PERSONNE"),
    (r"\bkarim\s+benali\b", "Karim Benali", "PERSONNE"),
    (r"\bthomas\s+giraud\b", "Thomas Giraud", "PERSONNE"),
    (r"\b[eé]ric\s+dumas\b", "Éric Dumas", "PERSONNE"),
    (r"\biso\s*26262\b|\bunece\s*r100\b", "Normes ISO 26262 / UNECE R100", "NORME"),
    (r"\b6\s+octobre(?:\s+2026)?\b", "Report au 6 octobre 2026", "EVENEMENT"),
    (r"\b36\s*500\s*€\b|\bsurco[uû]ts?\s+directs?\b", "Surcoûts directs (36 500 €)", "RISQUE"),
    (r"\b45\s*000\s*€\b|\bp[eé]nalit[eé]s?\s+contractuelles?\b", "Pénalité VoltMobil (45 000 €)", "RISQUE"),
    (r"\bmono[\-\s]?source\b|\bsingle[\-\s]?sourcing\b", "Risque Mono-Source", "RISQUE"),
    (r"\bdouble[\-\s]?sourcing\b|\bmulti[\-\s]?fournisseurs\b", "Stratégie Double-Sourcing", "RISQUE"),
    (r"\bnovatec(?:\s+sas)?\b", "NOVATEC", "ENTREPRISE"),
]


ENTITY_TYPE_COLORS: dict[str, str] = {
    "PROJET": "#2563EB",
    "PRODUIT": "#0891B2",
    "COMPOSANT": "#D97706",
    "FOURNISSEUR": "#7C3AED",
    "EQUIPEMENT": "#DC2626",
    "EQUIPE": "#059669",
    "PERSONNE": "#64748B",
    "CLIENT": "#EC4899",
    "EVENEMENT": "#B91C1C",
    "NORME": "#0D9488",
    "RISQUE": "#EA580C",
    "ENTREPRISE": "#1E293B",
}

# Chaîne causale de référence mise en évidence dans le schéma visuel
CRITICAL_CAUSAL_NODES = {
    "Four F-2",
    "Beta Mécanique",
    "Pièces X47",
    "Cellule d'assemblage A3",
    "Équipe Qualité",
    "Report au 6 octobre 2026",
    "E-Drive 400",
    "Projet Alpha",
}


def _normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def canonicalize_entity_name(raw_name: str, raw_type: str = "ENTITE") -> tuple[str, str]:
    """Résout les variantes lexicales d'une entité vers un nom canonique unifié."""
    cleaned = re.sub(r"\s+", " ", raw_name.strip(" .,:;\"'()"))
    for pattern, canonical, etype in ENTITY_CANONICAL_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            return canonical, etype
    return cleaned, raw_type.upper() if raw_type else "ENTITE"


class GraphRAG:
    """Moteur GraphRAG complet adossé à Neo4j (Cypher) + Google Gemini API."""

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMClient,
        embedding_client: EmbeddingClient,
        neo4j_store: Neo4jStore | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm_client
        self.embedder = embedding_client
        self.store: Neo4jStore = neo4j_store if neo4j_store is not None else Neo4jStore(settings)
        self.graph: nx.DiGraph = nx.DiGraph()
        self.chunks_by_id: dict[str, Chunk] = {}
        self.chunks_by_source: dict[str, list[Chunk]] = defaultdict(list)
        self.communities: dict[int, list[str]] = {}
        self.node_to_community: dict[str, int] = {}
        self.community_summaries: dict[int, str] = {}
        self._entity_names: list[str] = []
        self._entity_embeddings: np.ndarray | None = None
        self.extraction_mode: str = ""

    def close(self) -> None:
        self.store.close()

    @property
    def cache_path(self) -> Path:
        return self.settings.output_dir / "knowledge_graph.json"

    def _hydrate_local_mirror_from_neo4j(self) -> str:
        """Charge les entités, relations et communautés depuis Neo4j pour indexation embeddings & exports."""
        self.graph = nx.DiGraph()
        entities = self.store.fetch_all_entities()
        relations = self.store.fetch_all_relations()
        mode = "neo4j"
        for node in entities:
            nid = node["id"]
            mode = str(node.get("extraction_mode", mode))
            self.graph.add_node(
                nid,
                type=node.get("type", "ENTITE"),
                descriptions=list(node.get("descriptions") or []),
                sources=list(node.get("sources") or []),
                chunk_ids=list(node.get("chunk_ids") or []),
                community=int(node.get("community", 0)),
            )
        for edge in relations:
            self.graph.add_edge(
                edge["source"],
                edge["target"],
                relation=edge.get("relation", "LIE_A"),
                relations=list(edge.get("relations") or [edge.get("relation", "LIE_A")]),
                descriptions=list(edge.get("descriptions") or []),
                sources=list(edge.get("sources") or []),
                chunk_ids=list(edge.get("chunk_ids") or []),
                weight=float(edge.get("weight", 1.0)),
            )
        self.communities, self.community_summaries = self.store.fetch_communities()
        self.node_to_community = {
            member: cid for cid, members in self.communities.items() for member in members
        }
        return mode

    def build_or_load(
        self,
        documents: list[Document],
        chunks: list[Chunk],
        force_rebuild: bool = False,
    ) -> dict[str, Any]:
        """Construit le graphe via Gemini API et le persiste dans Neo4j (ou recharge depuis Neo4j)."""
        t0 = time.perf_counter()
        self.chunks_by_id = {c.chunk_id: c for c in chunks}
        self.chunks_by_source = defaultdict(list)
        for c in chunks:
            self.chunks_by_source[c.source].append(c)

        desired_mode = f"neo4j+gemini:{self.llm.model}"

        if not force_rebuild and self.store.has_data():
            loaded_mode = self._hydrate_local_mirror_from_neo4j()
            self.extraction_mode = f"{loaded_mode} (Neo4j)"
            self._build_entity_index()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return self.get_stats(build_ms=elapsed_ms)

        self.graph = nx.DiGraph()
        self._extract_graph_with_llm(documents, chunks)
        self.extraction_mode = desired_mode

        self._detect_communities()
        self._summarize_communities()

        # Persistance officielle dans Neo4j via requêtes Cypher MERGE
        nodes_payload = [{"id": n, **data} for n, data in self.graph.nodes(data=True)]
        edges_payload = [
            {"source": u, "target": v, **data}
            for u, v, data in self.graph.edges(data=True)
        ]
        self.store.save_graph(
            nodes=nodes_payload,
            edges=edges_payload,
            communities=self.communities,
            community_summaries=self.community_summaries,
            extraction_mode=desired_mode,
        )

        self._build_entity_index()
        self._save_graph_json(self.cache_path, desired_mode)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self.get_stats(build_ms=elapsed_ms)

    def _add_entity(
        self,
        name: str,
        etype: str,
        description: str,
        source: str,
        chunk_ids: list[str] | None = None,
    ) -> str:
        canon_name, canon_type = canonicalize_entity_name(name, etype)
        if not canon_name or len(canon_name) < 2:
            return ""
        if not self.graph.has_node(canon_name):
            self.graph.add_node(
                canon_name,
                type=canon_type,
                descriptions=[description] if description else [],
                sources=[source],
                chunk_ids=list(chunk_ids or []),
            )
        else:
            node = self.graph.nodes[canon_name]
            if node.get("type") in {"", "ENTITE"} and canon_type != "ENTITE":
                node["type"] = canon_type
            if description and description not in node["descriptions"]:
                node["descriptions"].append(description)
            if source not in node["sources"]:
                node["sources"].append(source)
            for cid in chunk_ids or []:
                if cid not in node["chunk_ids"]:
                    node["chunk_ids"].append(cid)
        return canon_name

    def _add_relation(
        self,
        source_ent: str,
        target_ent: str,
        relation: str,
        description: str,
        doc_source: str,
        chunk_ids: list[str] | None = None,
        weight: float = 1.0,
    ) -> None:
        src, src_type = canonicalize_entity_name(source_ent)
        tgt, tgt_type = canonicalize_entity_name(target_ent)
        if not src or not tgt or src == tgt:
            return
        if not self.graph.has_node(src):
            self._add_entity(src, src_type, "", doc_source, chunk_ids)
        if not self.graph.has_node(tgt):
            self._add_entity(tgt, tgt_type, "", doc_source, chunk_ids)

        rel_clean = re.sub(r"[^A-Z0-9_]", "_", _normalize_text(relation).upper()).strip("_") or "LIE_A"
        if self.graph.has_edge(src, tgt):
            edge = self.graph[src][tgt]
            edge["weight"] = float(edge.get("weight", 1.0)) + float(weight)
            if rel_clean not in edge["relations"]:
                edge["relations"].append(rel_clean)
            if description and description not in edge["descriptions"]:
                edge["descriptions"].append(description)
            if doc_source not in edge["sources"]:
                edge["sources"].append(doc_source)
            for cid in chunk_ids or []:
                if cid not in edge["chunk_ids"]:
                    edge["chunk_ids"].append(cid)
        else:
            self.graph.add_edge(
                src,
                tgt,
                relation=rel_clean,
                relations=[rel_clean],
                descriptions=[description] if description else [],
                sources=[doc_source],
                chunk_ids=list(chunk_ids or []),
                weight=float(weight),
            )

    def _extract_graph_with_llm(self, documents: list[Document], chunks: list[Chunk]) -> None:
        """Extrait les entités et relations document par document à l'aide du LLM configuré."""
        for doc in documents:
            doc_chunk_ids = [c.chunk_id for c in self.chunks_by_source.get(doc.source, [])]
            prompt = (
                f"DOCUMENT SOURCE : {doc.source}\n"
                f"TITRE : {doc.title}\n\n"
                f"CONTENU :\n{doc.content}\n\n"
                "Extrais les entités et relations factuelles en JSON."
            )
            try:
                raw = self.llm.generate(
                    EXTRACTION_SYSTEM_PROMPT,
                    prompt,
                    json_mode=True,
                    json_schema=EXTRACTION_JSON_SCHEMA,
                )
                parsed = LLMClient.parse_json_response(raw)
            except Exception:
                # Repli de sécurité sur l'extracteur syntaxique pour ce document uniquement si le JSON échoue
                self._extract_single_document_offline(doc, self.chunks_by_source.get(doc.source, []))
                continue

            for ent in parsed.get("entities", []):
                name = str(ent.get("name", "")).strip()
                etype = str(ent.get("type", "ENTITE")).strip()
                desc = str(ent.get("description", "")).strip()
                if name:
                    self._add_entity(name, etype, desc, doc.source, doc_chunk_ids[:2])

            for rel in parsed.get("relations", []):
                src = str(rel.get("source", "")).strip()
                tgt = str(rel.get("target", "")).strip()
                rtype = str(rel.get("relation", "LIE_A")).strip()
                desc = str(rel.get("description", "")).strip()
                weight = float(rel.get("weight", 1.0) or 1.0)
                if src and tgt:
                    # Associe les chunks du document où source ou cible apparaissent
                    matching_cids = self._find_supporting_chunks(doc.source, src, tgt) or doc_chunk_ids[:2]
                    self._add_relation(src, tgt, rtype, desc, doc.source, matching_cids, weight)

    def _find_supporting_chunks(self, doc_source: str, src: str, tgt: str) -> list[str]:
        s_norm = _normalize_text(src)
        t_norm = _normalize_text(tgt)
        matched: list[str] = []
        for ch in self.chunks_by_source.get(doc_source, []):
            c_norm = _normalize_text(ch.text)
            if s_norm in c_norm or t_norm in c_norm:
                matched.append(ch.chunk_id)
        return matched

    def _extract_graph_offline(self, documents: list[Document], chunks: list[Chunk]) -> None:
        """Extracteur déterministe hors-ligne (sans clé API) analysant chaque document/chunk séparément."""
        for doc in documents:
            doc_chunks = self.chunks_by_source.get(doc.source, [])
            self._extract_single_document_offline(doc, doc_chunks)

    def _extract_single_document_offline(self, doc: Document, doc_chunks: list[Chunk]) -> None:
        """Extrait entités et relations intra-document à partir des phrases réelles du document."""
        # 1. Détection d'entités par chunk
        for ch in doc_chunks:
            sentences = re.split(r"(?<=[.!?])\s+|\n+", ch.text)
            chunk_entities: list[tuple[str, str]] = []

            for sent in sentences:
                sent_clean = sent.strip(" -*•\t")
                if len(sent_clean) < 12 or sent_clean.startswith("#"):
                    continue
                found_matches: list[tuple[int, str, str]] = []
                seen_canon: set[str] = set()
                for pattern, canonical, etype in ENTITY_CANONICAL_PATTERNS:
                    m = re.search(pattern, sent_clean, flags=re.IGNORECASE)
                    if m and canonical not in seen_canon:
                        seen_canon.add(canonical)
                        found_matches.append((m.start(), canonical, etype))
                found_matches.sort(key=lambda x: x[0])
                found_in_sent: list[tuple[str, str]] = [(c, t) for _, c, t in found_matches]
                for cname, ctype in found_in_sent:
                    if (cname, ctype) not in chunk_entities:
                        chunk_entities.append((cname, ctype))

                for cname, ctype in found_in_sent:
                    self._add_entity(cname, ctype, sent_clean[:220], doc.source, [ch.chunk_id])

                # Création de relations orientées à partir des co-occurrences dans une même phrase
                if len(found_in_sent) >= 2:
                    rel_label = self._infer_relation_label(sent_clean)
                    # Relie la première entité (sujet principal de la phrase) aux autres entités mentionnées
                    head_name, _ = found_in_sent[0]
                    for other_name, _ in found_in_sent[1:]:
                        if head_name == "NOVATEC" and len(found_in_sent) > 2:
                            continue
                        self._add_relation(
                            head_name,
                            other_name,
                            rel_label,
                            sent_clean[:240],
                            doc.source,
                            [ch.chunk_id],
                            weight=1.5 if rel_label in {"PROVOQUE_RETARD", "DEPEND_DE", "FOURNI_PAR", "BLOQUE", "REPORTE_A"} else 1.0,
                        )
                    # Relie également les paires adjacentes importantes dans une même phrase causale
                    if len(found_in_sent) >= 3:
                        for i in range(1, len(found_in_sent) - 1):
                            a_name, _ = found_in_sent[i]
                            b_name, _ = found_in_sent[i + 1]
                            if "NOVATEC" not in {a_name, b_name}:
                                self._add_relation(
                                    a_name,
                                    b_name,
                                    rel_label,
                                    sent_clean[:240],
                                    doc.source,
                                    [ch.chunk_id],
                                    weight=1.0,
                                )

            # Liens intra-chunk entre entité titre/principale du document et entités du chunk
            doc_anchor = self._detect_document_anchor(doc)
            if doc_anchor:
                for cname, _ in chunk_entities:
                    if cname != doc_anchor and cname != "NOVATEC" and not self.graph.has_edge(doc_anchor, cname):
                        self._add_relation(
                            doc_anchor,
                            cname,
                            "ASSOCIE_A",
                            f"Co-mentionné dans {doc.title} ({ch.section})",
                            doc.source,
                            [ch.chunk_id],
                            weight=0.6,
                        )

    @staticmethod
    def _detect_document_anchor(doc: Document) -> str | None:
        for pattern, canonical, _ in ENTITY_CANONICAL_PATTERNS:
            if canonical == "NOVATEC":
                continue
            if re.search(pattern, doc.title, flags=re.IGNORECASE):
                return canonical
        return None

    @staticmethod
    def _infer_relation_label(sentence: str) -> str:
        s = _normalize_text(sentence)
        if any(k in s for k in ("panne", "arret d'urgence", "rupture", "defaillance", "indisponibilite")):
            return "PROVOQUE_RETARD"
        if any(k in s for k in ("paralyse", "arret partiel", "absence", "interrompu", "suspendu")):
            return "BLOQUE"
        if any(k in s for k in ("report", "glisse", "decalage", "no-go", "repousse")):
            return "REPORTE_A"
        if any(k in s for k in ("fournisseur", "fourni", "fournit", "sous-traitant", "commande")):
            return "FOURNI_PAR"
        if any(k in s for k in ("depend", "repose sur", "nomenclature", "composant")):
            return "DEPEND_DE"
        if any(k in s for k in ("assemble", "montage", "ligne", "emmanchement")):
            return "ASSEMBLE_SUR"
        if any(k in s for k in ("homologation", "qualite", "essais", "validation", "certification", "iso")):
            return "VALIDE_PAR"
        if any(k in s for k in ("surcout", "penalite", "budget", "marge", "euros", "€")):
            return "IMPACTE_FINANCIEREMENT"
        if any(k in s for k in ("double-sourcing", "second fournisseur", "attenuation", "recommande")):
            return "ATTENUE_PAR"
        return "LIE_A"

    def _detect_communities(self) -> None:
        """Détecte les communautés thématiques du graphe (Louvain / greedy modularity)."""
        self.communities = {}
        self.node_to_community = {}
        if self.graph.number_of_nodes() == 0:
            return

        undirected = self.graph.to_undirected()
        try:
            comms = list(nx.community.louvain_communities(undirected, weight="weight", seed=42))
        except Exception:
            comms = list(nx.community.greedy_modularity_communities(undirected, weight="weight"))

        # Trie les communautés par taille décroissante
        comms.sort(key=lambda c: (-len(c), sorted(c)[0]))
        for cid, members in enumerate(comms):
            sorted_members = sorted(members)
            self.communities[cid] = sorted_members
            for node in sorted_members:
                self.node_to_community[node] = cid
                self.graph.nodes[node]["community"] = cid

    def _summarize_communities(self) -> None:
        """Génère un résumé structuré pour chaque communauté (base de la Recherche Globale)."""
        self.community_summaries = {}
        for cid, members in self.communities.items():
            subg = self.graph.subgraph(members)
            triples: list[str] = []
            sources: set[str] = set()
            for u, v, data in subg.edges(data=True):
                rel = "/".join(data.get("relations", [data.get("relation", "LIE_A")])[:2])
                desc = (data.get("descriptions") or [""])[0]
                srcs = data.get("sources", [])
                sources.update(srcs)
                triples.append(f"- {u} --[{rel}]--> {v} : {desc} ({', '.join(srcs)})")

            member_list = ", ".join(
                f"{m} ({self.graph.nodes[m].get('type', 'ENTITE')})" for m in members
            )

            if not triples:
                self.community_summaries[cid] = (
                    f"[Communauté {cid} | {len(members)} entités | Sources: {', '.join(sorted(sources))}]\n"
                    f"Entités clés : {member_list}"
                )
            else:
                prompt = (
                    f"Communauté {cid} — Entités : {member_list}\n\n"
                    f"Relations internes :\n" + "\n".join(triples[:25]) + "\n\n"
                    "Rédige un résumé dense et factuel de cette communauté."
                )
                summary = self.llm.generate(COMMUNITY_SUMMARY_SYSTEM_PROMPT, prompt)
                self.community_summaries[cid] = (
                    f"[Communauté {cid} | Sources: {', '.join(sorted(sources))}]\n{summary}"
                )

    def _build_entity_index(self) -> None:
        """Indexe les entités du graphe par embeddings pour lier toute requête aux nœuds pertinents."""
        self._entity_names = list(self.graph.nodes())
        if not self._entity_names:
            self._entity_embeddings = None
            return
        entity_texts = []
        for name in self._entity_names:
            node = self.graph.nodes[name]
            desc = " ".join(node.get("descriptions", [])[:2])
            entity_texts.append(f"{name} ({node.get('type', '')}) : {desc}")
        self._entity_embeddings = self.embedder.embed_texts(entity_texts)

    def _save_graph_json(self, path: Path, mode: str) -> None:
        payload = {
            "extraction_mode": mode,
            "nodes": [
                {"id": n, **data}
                for n, data in self.graph.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, **data}
                for u, v, data in self.graph.edges(data=True)
            ],
            "communities": {str(k): v for k, v in self.communities.items()},
            "community_summaries": {str(k): v for k, v in self.community_summaries.items()},
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_graph_json(self, path: Path) -> str:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.graph = nx.DiGraph()
        for node in data.get("nodes", []):
            nid = node["id"]
            attrs = {k: v for k, v in node.items() if k != "id"}
            self.graph.add_node(nid, **attrs)
        for edge in data.get("edges", []):
            u, v = edge["source"], edge["target"]
            attrs = {k: val for k, val in edge.items() if k not in {"source", "target"}}
            self.graph.add_edge(u, v, **attrs)
        self.communities = {int(k): v for k, v in data.get("communities", {}).items()}
        self.node_to_community = {
            node: cid for cid, members in self.communities.items() for node in members
        }
        self.community_summaries = {
            int(k): v for k, v in data.get("community_summaries", {}).items()
        }
        return str(data.get("extraction_mode", "unknown"))

    def get_stats(self, build_ms: float = 0.0) -> dict[str, Any]:
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "num_communities": len(self.communities),
            "graph_backend": f"Neo4j ({self.settings.neo4j_uri})",
            "extraction_mode": self.extraction_mode,
            "build_ms": round(build_ms, 2),
        }

    @staticmethod
    def classify_query_mode(question: str) -> str:
        """Détermine si la question requiert une recherche Globale (communautés) ou Locale Multi-Hop."""
        q = _normalize_text(question)
        global_markers = (
            "synthese globale",
            "vue d'ensemble",
            "principaux risques",
            "ensemble des",
            "tous les projets",
            "cartographie",
            "comment s'articulent",
            "globalement",
            "plan d'action",
        )
        if any(m in q for m in global_markers):
            return "global_communities"
        return "local_multihop"

    def _match_seed_entities(self, question: str) -> list[str]:
        """Associe la question aux entités d'ancrage du graphe (lexical exact + similarité sémantique)."""
        if not self._entity_names:
            return []

        q_norm = _normalize_text(question)
        scores: dict[str, float] = defaultdict(float)

        # 1. Matching lexical / expressions régulières canoniques (haute précision)
        for pattern, canonical, _ in ENTITY_CANONICAL_PATTERNS:
            if canonical in self.graph and re.search(pattern, question, flags=re.IGNORECASE):
                scores[canonical] += 3.0

        for name in self._entity_names:
            name_norm = _normalize_text(name)
            if name_norm in q_norm:
                scores[name] += 2.5
            else:
                # Correspondance partielle sur mots significatifs (>= 4 lettres ou codes X47 / F-2 / A3)
                tokens = [t for t in re.findall(r"[a-z0-9\-]+", name_norm) if len(t) >= 2]
                hits = sum(1 for t in tokens if re.search(rf"\b{re.escape(t)}\b", q_norm))
                if hits > 0:
                    scores[name] += 0.9 * (hits / max(len(tokens), 1))

        # 2. Matching par embeddings des entités
        if self._entity_embeddings is not None:
            q_vec = self.embedder.embed_query(question)
            sims = (self._entity_embeddings @ q_vec.T).squeeze(-1)
            top_emb = np.argsort(-sims)[: self.settings.graph_top_entities]
            for idx in top_emb:
                if sims[int(idx)] > 0.15:
                    scores[self._entity_names[int(idx)]] += float(sims[int(idx)]) * 1.5

        ranked = sorted(scores.items(), key=lambda x: -x[1])
        # Évite de prendre "NOVATEC" seul comme nœud ultra-hub si d'autres entités plus précises matchent
        selected = [n for n, _ in ranked if n != "NOVATEC"][: self.settings.graph_top_entities]
        if not selected and ranked:
            selected = [ranked[0][0]]
        return selected

    def _traverse_multihop(
        self,
        seed_entities: list[str],
        max_hops: int,
    ) -> tuple[list[tuple[str, str, dict[str, Any]]], list[str], set[str]]:
        """Explore le voisinage multi-sauts (BFS bidirectionnel) et extrait les chemins causaux clés."""
        undirected = self.graph.to_undirected()
        visited_depth: dict[str, int] = {}
        queue: deque[tuple[str, int]] = deque()

        for ent in seed_entities:
            if ent in undirected:
                visited_depth[ent] = 0
                queue.append((ent, 0))

        # Relations prioritaires lors de l'expansion profonde (évite l'explosion sur nœuds hubs génériques)
        priority_relations = {
            "DEPEND_DE",
            "FOURNI_PAR",
            "PROVOQUE_RETARD",
            "BLOQUE",
            "REPORTE_A",
            "ASSEMBLE_SUR",
            "VALIDE_PAR",
            "IMPACTE_FINANCIEREMENT",
            "ATTENUE_PAR",
        }

        while queue:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for nbr in undirected.neighbors(curr):
                if nbr == "NOVATEC" and depth >= 1:
                    continue
                edge_data = self.graph.get_edge_data(curr, nbr) or self.graph.get_edge_data(nbr, curr) or {}
                rels = set(edge_data.get("relations", []))
                # Au-delà de 1 saut, on privilégie les relations métier structurantes (pas les simples co-mentions)
                if depth >= 1 and rels and not (rels & priority_relations) and edge_data.get("weight", 0) < 1.0:
                    continue
                if nbr not in visited_depth:
                    visited_depth[nbr] = depth + 1
                    queue.append((nbr, depth + 1))

        sub_nodes = set(visited_depth.keys())
        edges_collected: list[tuple[str, str, dict[str, Any]]] = []
        for u, v, data in self.graph.subgraph(sub_nodes).edges(data=True):
            edges_collected.append((u, v, data))

        # Trie les arêtes par pertinence : forte priorité aux relations métier/causales sur les simples co-mentions
        def edge_rank(item: tuple[str, str, dict[str, Any]]) -> tuple[float, float]:
            u, v, d = item
            rels = set(d.get("relations", []))
            if rels & priority_relations:
                rel_bonus = 5.0
            elif "ASSOCIE_A" in rels and len(rels) == 1:
                rel_bonus = -1.5
            else:
                rel_bonus = 1.0
            min_d = min(visited_depth.get(u, max_hops), visited_depth.get(v, max_hops))
            return (rel_bonus + float(d.get("weight", 1.0)) - 0.25 * min_d, float(d.get("weight", 1.0)))

        edges_collected.sort(key=edge_rank, reverse=True)
        # Filtre les simples co-mentions `ASSOCIE_A` si suffisamment de relations riches existent
        rich_edges = [e for e in edges_collected if set(e[2].get("relations", [])) != {"ASSOCIE_A"}]
        if len(rich_edges) >= 12:
            edges_collected = rich_edges

        # Extrait des chemins explicites (shortest paths) entre entités d'ancrage et nœuds de cause/effet
        paths_text: list[str] = []
        sub_undirected = undirected.subgraph(sub_nodes)
        important_targets = [
            n for n in sub_nodes
            if self.graph.nodes[n].get("type") in {"EQUIPEMENT", "FOURNISSEUR", "EVENEMENT", "RISQUE", "EQUIPE"}
            and n not in seed_entities
        ]
        # Ajoute aussi les paires entre seeds elles-mêmes
        pair_candidates: list[tuple[str, str]] = []
        for i, s1 in enumerate(seed_entities):
            for s2 in seed_entities[i + 1 :]:
                pair_candidates.append((s1, s2))
        for s1 in seed_entities[:3]:
            for tgt in important_targets[:6]:
                pair_candidates.append((s1, tgt))

        seen_paths: set[str] = set()
        for src, tgt in pair_candidates:
            if src not in sub_undirected or tgt not in sub_undirected or src == tgt:
                continue
            try:
                path = nx.shortest_path(sub_undirected, src, tgt)
            except nx.NetworkXNoPath:
                continue
            if 2 <= len(path) <= max_hops + 1:
                formatted_steps: list[str] = []
                for a, b in zip(path[:-1], path[1:]):
                    d = self.graph.get_edge_data(a, b) or self.graph.get_edge_data(b, a) or {}
                    rel = d.get("relation", "LIE_A")
                    formatted_steps.append(f"{a} --[{rel}]--> {b}")
                chain = " | ".join(formatted_steps)
                if chain not in seen_paths:
                    seen_paths.add(chain)
                    paths_text.append(chain)
            if len(paths_text) >= 10:
                break

        return edges_collected[:34], paths_text, sub_nodes

    def query(self, question: str, force_mode: str | None = None) -> RAGResponse:
        """Exécute une requête GraphRAG (routage automatique Local Multi-Hop vs Global Communities)."""
        t_start = time.perf_counter()
        t_ret = time.perf_counter()

        mode = force_mode or self.classify_query_mode(question)
        seed_entities = self._match_seed_entities(question)

        sources: list[str] = []
        retrieved_chunks: list[RetrievedChunk] = []
        graph_paths: list[str] = []
        communities_used: list[int] = []
        context_sections: list[str] = []

        cypher_used = ""

        if mode == "global_communities":
            # Recherche GLOBALE via Cypher Neo4j : récupère tous les résumés de communautés
            cypher_used = "MATCH (c:Community) RETURN c.id, c.members, c.summary ORDER BY c.id"
            _, fresh_summaries = self.store.fetch_communities()
            summaries_map = fresh_summaries or self.community_summaries

            comm_blocks: list[str] = []
            for cid in sorted(summaries_map.keys()):
                communities_used.append(cid)
                comm_blocks.append(summaries_map[cid])
            context_sections.append(
                "=== RÉSUMÉS DES COMMUNAUTÉS NEO4J (GLOBAL SEARCH) ===\n" + "\n\n".join(comm_blocks)
            )

            chunk_scores = self._score_chunks_for_nodes(set(self.graph.nodes()), question, limit=7)
            for ch, sc in chunk_scores:
                retrieved_chunks.append(RetrievedChunk(chunk=ch, score=sc))
                if ch.source not in sources:
                    sources.append(ch.source)

            if retrieved_chunks:
                doc_blocks = [
                    f"--- Source: {rc.chunk.source} | Section: {rc.chunk.section} ---\n{rc.chunk.text}"
                    for rc in retrieved_chunks
                ]
                context_sections.append("=== EXTRAITS DOCUMENTAIRES D'APPUI ===\n" + "\n\n".join(doc_blocks))

        else:
            # Recherche LOCALE MULTI-HOP exécutée en Cypher directement dans Neo4j
            edge_rows, graph_paths, sub_nodes, cypher_used = self.store.query_multihop_subgraph(
                seed_entities, max_hops=self.settings.graph_max_hops
            )
            edges: list[tuple[str, str, dict[str, Any]]] = [
                (r["source"], r["target"], r) for r in edge_rows
            ]

            if graph_paths:
                context_sections.append(
                    "=== CHAÎNES CAUSALES & CHEMINS MULTI-SAUTS EXTRAITS DE NEO4J (CYPHER) ===\n"
                    + "\n".join(f"- Chaîne causale : {p}" for p in graph_paths)
                )

            if edges:
                triple_lines: list[str] = []
                linked_chunk_ids: list[str] = []
                for u, v, data in edges:
                    rel = "/".join(data.get("relations", [data.get("relation", "LIE_A")])[:2])
                    desc = (data.get("descriptions") or [""])[0]
                    srcs = data.get("sources", [])
                    for s in srcs:
                        if s not in sources:
                            sources.append(s)
                    for cid in data.get("chunk_ids", []):
                        if cid not in linked_chunk_ids:
                            linked_chunk_ids.append(cid)
                    triple_lines.append(f"- {u} --[{rel}]--> {v} : {desc} [{', '.join(srcs)}]")
                context_sections.append(
                    "=== RELATIONS DU SOUS-GRAPHE NEO4J ===\n" + "\n".join(triple_lines)
                )
            else:
                linked_chunk_ids = []

            # Résumés des communautés touchées par les nœuds traversés
            for node in seed_entities:
                cid = self.node_to_community.get(node)
                if cid is not None and cid not in communities_used:
                    communities_used.append(cid)
            if communities_used:
                comm_text = "\n\n".join(
                    self.community_summaries[cid]
                    for cid in communities_used[:3]
                    if cid in self.community_summaries
                )
                context_sections.append("=== CONTEXTE DE COMMUNAUTÉS ===\n" + comm_text)

            # Récupère les chunks originaux rattachés aux entités d'ancrage, aux nœuds critiques et aux arêtes traversées
            seed_and_key_chunk_ids: list[str] = []
            for node in list(seed_entities) + [
                n for n in sub_nodes
                if self.graph.nodes[n].get("type") in {"EQUIPEMENT", "FOURNISSEUR", "EVENEMENT", "RISQUE", "EQUIPE"}
            ]:
                if node in self.graph:
                    for cid in self.graph.nodes[node].get("chunk_ids", []):
                        if cid not in seed_and_key_chunk_ids:
                            seed_and_key_chunk_ids.append(cid)

            combined_chunk_ids: list[str] = []
            for cid in linked_chunk_ids + seed_and_key_chunk_ids:
                if cid not in combined_chunk_ids:
                    combined_chunk_ids.append(cid)

            candidate_chunks: list[Chunk] = [
                self.chunks_by_id[cid] for cid in combined_chunk_ids if cid in self.chunks_by_id
            ]
            # Complète si besoin avec des chunks couvrant les nœuds atteints
            if len(candidate_chunks) < 8:
                extra = self._score_chunks_for_nodes(sub_nodes, question, limit=8)
                seen_ids = {c.chunk_id for c in candidate_chunks}
                for ch, _ in extra:
                    if ch.chunk_id not in seen_ids:
                        candidate_chunks.append(ch)
                        seen_ids.add(ch.chunk_id)

            # Priorise les chunks diversifiés par document source (max 2 chunks par document, jusqu'à 9 chunks)
            selected_chunks = self._select_diverse_chunks(candidate_chunks, question, max_chunks=9)
            for ch, sc in selected_chunks:
                retrieved_chunks.append(RetrievedChunk(chunk=ch, score=sc))
                if ch.source not in sources:
                    sources.append(ch.source)

            if retrieved_chunks:
                doc_blocks = [
                    f"--- Source: {rc.chunk.source} | Section: {rc.chunk.section} ---\n{rc.chunk.text}"
                    for rc in retrieved_chunks
                ]
                context_sections.append(
                    "=== EXTRAITS DOCUMENTAIRES RELIÉS PAR LE GRAPHE ===\n" + "\n\n".join(doc_blocks)
                )

        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
        context_text = "\n\n".join(context_sections)

        user_prompt = (
            f"CONTEXTE :\n{context_text}\n\n"
            f"QUESTION : {question}\n\n"
            "Réponds de façon complète, structurée et sourcée en exploitant les liens du graphe."
        )

        t_gen = time.perf_counter()
        answer = self.llm.generate(GRAPHRAG_ANSWER_SYSTEM_PROMPT, user_prompt)
        generation_ms = (time.perf_counter() - t_gen) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RAGResponse(
            system_name="GraphRAG",
            question=question,
            answer=answer,
            sources=sources,
            context_text=context_text,
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
            retrieved_chunks=retrieved_chunks,
            graph_paths=graph_paths,
            matched_entities=seed_entities,
            communities_used=communities_used,
            search_mode=mode,
            metadata={
                "graph_backend": f"Neo4j ({self.settings.neo4j_uri})",
                "cypher_query": cypher_used,
                "num_nodes": self.graph.number_of_nodes(),
                "num_edges": self.graph.number_of_edges(),
                "num_communities": len(self.communities),
                "extraction_mode": self.extraction_mode,
            },
        )

    def _score_chunks_for_nodes(
        self,
        nodes: set[str],
        question: str,
        limit: int = 7,
    ) -> list[tuple[Chunk, float]]:
        q_tokens = {t for t in re.findall(r"[a-z0-9\-]+", _normalize_text(question)) if len(t) >= 3}
        scored: list[tuple[Chunk, float]] = []
        for ch in self.chunks_by_id.values():
            c_norm = _normalize_text(ch.text)
            node_hits = sum(1 for n in nodes if _normalize_text(n) in c_norm)
            q_hits = sum(1 for t in q_tokens if t in c_norm)
            score = node_hits * 0.6 + q_hits * 0.4
            if score > 0:
                scored.append((ch, float(score)))
        scored.sort(key=lambda x: -x[1])
        return self._select_diverse_chunks([c for c, _ in scored], question, max_chunks=limit)

    def _select_diverse_chunks(
        self,
        chunks: list[Chunk],
        question: str,
        max_chunks: int = 7,
    ) -> list[tuple[Chunk, float]]:
        """Sélectionne les chunks les plus informatifs en assurant une bonne couverture multi-documents."""
        if not chunks:
            return []
        q_tokens = {t for t in re.findall(r"[a-z0-9\-]+", _normalize_text(question)) if len(t) >= 3}
        scored: list[tuple[Chunk, float]] = []
        for idx, ch in enumerate(chunks):
            c_norm = _normalize_text(ch.text)
            q_hits = sum(1 for t in q_tokens if t in c_norm)
            # Préserve en partie l'ordre d'importance du graphe + pertinence lexicale
            score = (1.0 / (1.0 + 0.1 * idx)) + 0.35 * q_hits
            scored.append((ch, round(float(score), 3)))
        scored.sort(key=lambda x: -x[1])

        chosen: list[tuple[Chunk, float]] = []
        per_source: dict[str, int] = defaultdict(int)
        for ch, sc in scored:
            if per_source[ch.source] >= 2:
                continue
            chosen.append((ch, sc))
            per_source[ch.source] += 1
            if len(chosen) >= max_chunks:
                break
        return chosen

    def export_png(self, output_path: Path | None = None) -> Path:
        """Génère une visualisation statique haute résolution du graphe de connaissances NOVATEC."""
        out = output_path or (self.settings.output_dir / "knowledge_graph.png")
        fig, ax = plt.subplots(figsize=(16, 11), dpi=180)
        fig.patch.set_facecolor("#F8FAFC")
        ax.set_facecolor("#F8FAFC")

        if self.graph.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "Graphe vide", ha="center", va="center", fontsize=14)
            fig.savefig(out, bbox_inches="tight")
            plt.close(fig)
            return out

        pos = nx.spring_layout(self.graph, k=1.45, iterations=120, seed=42)
        degrees = dict(self.graph.degree())

        node_colors = []
        node_sizes = []
        edge_widths = []
        edge_colors = []

        for n in self.graph.nodes():
            ntype = self.graph.nodes[n].get("type", "ENTITE")
            node_colors.append(ENTITY_TYPE_COLORS.get(ntype, "#475569"))
            base_size = 650 + degrees.get(n, 1) * 140
            if n in CRITICAL_CAUSAL_NODES:
                base_size += 350
            node_sizes.append(min(base_size, 2600))

        for u, v, d in self.graph.edges(data=True):
            if u in CRITICAL_CAUSAL_NODES and v in CRITICAL_CAUSAL_NODES:
                edge_colors.append("#DC2626")
                edge_widths.append(2.6)
            else:
                edge_colors.append("#94A3B8")
                edge_widths.append(1.0)

        nx.draw_networkx_edges(
            self.graph,
            pos,
            ax=ax,
            edge_color=edge_colors,
            width=edge_widths,
            alpha=0.72,
            arrows=True,
            arrowsize=13,
            connectionstyle="arc3,rad=0.08",
        )
        nx.draw_networkx_nodes(
            self.graph,
            pos,
            ax=ax,
            node_color=node_colors,
            node_size=node_sizes,
            edgecolors="#0F172A",
            linewidths=1.2,
            alpha=0.95,
        )
        nx.draw_networkx_labels(
            self.graph,
            pos,
            ax=ax,
            font_size=8.5,
            font_weight="bold",
            font_color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.88),
        )

        # Étiquettes d'arêtes uniquement sur la chaîne causale critique pour préserver la lisibilité
        causal_edge_labels = {
            (u, v): d.get("relation", "")
            for u, v, d in self.graph.edges(data=True)
            if u in CRITICAL_CAUSAL_NODES and v in CRITICAL_CAUSAL_NODES
        }
        nx.draw_networkx_edge_labels(
            self.graph,
            pos,
            edge_labels=causal_edge_labels,
            ax=ax,
            font_size=7,
            font_color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FEF2F2", edgecolor="none", alpha=0.85),
        )

        # Légende des types d'entités présents
        present_types = sorted({self.graph.nodes[n].get("type", "ENTITE") for n in self.graph.nodes()})
        handles = [
            plt.Line2D(
                [0], [0], marker="o", color="w", label=t,
                markerfacecolor=ENTITY_TYPE_COLORS.get(t, "#475569"),
                markersize=9, markeredgecolor="#0F172A",
            )
            for t in present_types
        ]
        handles.append(
            plt.Line2D([0], [0], color="#DC2626", lw=2.6, label="Chaîne causale critique (Retard Alpha)")
        )
        ax.legend(handles=handles, loc="upper left", frameon=True, facecolor="white", fontsize=8.5, ncol=2)
        ax.set_title(
            f"Graphe de Connaissances NOVATEC (GraphRAG) — "
            f"{self.graph.number_of_nodes()} entités, {self.graph.number_of_edges()} relations, "
            f"{len(self.communities)} communautés",
            fontsize=13,
            fontweight="bold",
            color="#0F172A",
            pad=14,
        )
        ax.axis("off")
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out

    def export_html(self, output_path: Path | None = None) -> Path:
        """Exporte une visualisation interactive HTML du graphe (PyVis ou Vis.js autonome)."""
        out = output_path or (self.settings.output_dir / "knowledge_graph.html")
        try:
            from pyvis.network import Network

            net = Network(height="780px", width="100%", directed=True, bgcolor="#0F172A", font_color="#F8FAFC")
            net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=160)

            for n, data in self.graph.nodes(data=True):
                ntype = data.get("type", "ENTITE")
                comm = data.get("community", 0)
                desc = " | ".join(data.get("descriptions", [])[:2])
                srcs = ", ".join(data.get("sources", []))
                title_html = f"<b>{n}</b> ({ntype})<br>Communauté : {comm}<br>Sources : {srcs}<br>{desc}"
                color = ENTITY_TYPE_COLORS.get(ntype, "#64748B")
                size = 28 if n in CRITICAL_CAUSAL_NODES else 18
                net.add_node(n, label=n, title=title_html, color=color, size=size, group=comm)

            for u, v, data in self.graph.edges(data=True):
                rel = data.get("relation", "LIE_A")
                desc = " | ".join(data.get("descriptions", [])[:2])
                srcs = ", ".join(data.get("sources", []))
                is_crit = u in CRITICAL_CAUSAL_NODES and v in CRITICAL_CAUSAL_NODES
                net.add_edge(
                    u,
                    v,
                    label=rel,
                    title=f"<b>{rel}</b><br>{desc}<br>Sources : {srcs}",
                    color="#EF4444" if is_crit else "#64748B",
                    width=3 if is_crit else 1,
                )
            net.write_html(str(out))
            return out
        except ImportError:
            # Fallback HTML autonome basé sur vis-network (fonctionne sans pyvis installé)
            nodes_js = []
            for n, data in self.graph.nodes(data=True):
                ntype = data.get("type", "ENTITE")
                comm = data.get("community", 0)
                desc = " | ".join(data.get("descriptions", [])[:2])
                srcs = ", ".join(data.get("sources", []))
                nodes_js.append(
                    {
                        "id": n,
                        "label": n,
                        "title": f"{n} ({ntype}) | Communauté {comm} | Sources: {srcs} | {desc}",
                        "color": ENTITY_TYPE_COLORS.get(ntype, "#64748B"),
                        "size": 26 if n in CRITICAL_CAUSAL_NODES else 16,
                    }
                )
            edges_js = []
            for u, v, data in self.graph.edges(data=True):
                rel = data.get("relation", "LIE_A")
                desc = " | ".join(data.get("descriptions", [])[:2])
                is_crit = u in CRITICAL_CAUSAL_NODES and v in CRITICAL_CAUSAL_NODES
                edges_js.append(
                    {
                        "from": u,
                        "to": v,
                        "label": rel,
                        "title": f"{rel}: {desc}",
                        "arrows": "to",
                        "color": "#EF4444" if is_crit else "#64748B",
                        "width": 3 if is_crit else 1,
                    }
                )
            html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <title>Graphe de Connaissances NOVATEC — GraphRAG</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    body {{ margin: 0; font-family: Segoe UI, sans-serif; background: #0f172a; color: #f8fafc; }}
    header {{ padding: 14px 20px; background: #1e293b; border-bottom: 1px solid #334155; }}
    #network {{ width: 100vw; height: calc(100vh - 64px); }}
  </style>
</head>
<body>
  <header>
    <strong>Graphe de Connaissances NOVATEC (GraphRAG)</strong> —
    {self.graph.number_of_nodes()} entités · {self.graph.number_of_edges()} relations · {len(self.communities)} communautés
    (en rouge : chaîne causale critique du retard Projet Alpha)
  </header>
  <div id="network"></div>
  <script>
    const nodes = new vis.DataSet({json.dumps(nodes_js, ensure_ascii=False)});
    const edges = new vis.DataSet({json.dumps(edges_js, ensure_ascii=False)});
    const container = document.getElementById("network");
    new vis.Network(container, {{ nodes, edges }}, {{
      nodes: {{ shape: "dot", font: {{ color: "#f8fafc", size: 13 }} }},
      edges: {{ font: {{ color: "#cbd5e1", size: 10, strokeWidth: 0 }}, smooth: {{ type: "dynamic" }} }},
      physics: {{ barnesHut: {{ gravitationalConstant: -7000, springLength: 165 }} }}
    }});
  </script>
</body>
</html>"""
            out.write_text(html, encoding="utf-8")
            return out
