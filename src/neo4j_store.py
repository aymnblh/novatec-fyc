"""Couche d'accès Neo4j (Cypher) pour le stockage, la traversée multi-hop et les communautés GraphRAG."""

from __future__ import annotations

import re
from typing import Any

from neo4j import Driver, GraphDatabase

from src.config import Settings


ALLOWED_ENTITY_LABELS = {
    "PROJET",
    "PRODUIT",
    "COMPOSANT",
    "FOURNISSEUR",
    "EQUIPEMENT",
    "EQUIPE",
    "PERSONNE",
    "CLIENT",
    "EVENEMENT",
    "NORME",
    "RISQUE",
    "ENTREPRISE",
    "ENTITE",
}


def sanitize_cypher_identifier(raw: str, default: str = "LIE_A") -> str:
    """Nettoie un label ou type de relation pour l'injecter en toute sécurité en Cypher."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip().upper()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        return default
    return cleaned[:48]


class Neo4jStore:
    """Client Neo4j local exécutant l'ingestion, les requêtes multi-sauts Cypher et les communautés."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.uri = settings.neo4j_uri
        self.database = settings.neo4j_database
        self._driver: Driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
        )
        self.verify_connectivity()

    def verify_connectivity(self) -> None:
        try:
            self._driver.verify_connectivity()
        except Exception as exc:
            raise ConnectionError(
                f"Impossible de se connecter à Neo4j sur {self.uri}. "
                "Démarrez Neo4j local avec `docker compose up -d` (ou Neo4j Desktop) "
                f"et vérifiez NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD dans `.env`. Détail : {exc}"
            ) from exc

    def close(self) -> None:
        self._driver.close()

    def _run(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self._driver.session(database=self.database) as session:
            result = session.run(query, params or {})
            return [record.data() for record in result]

    def ensure_schema(self) -> None:
        """Crée les contraintes d'unicité Neo4j pour les nœuds Entity et Community."""
        self._run(
            "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.name IS UNIQUE"
        )
        self._run(
            "CREATE CONSTRAINT community_id_unique IF NOT EXISTS "
            "FOR (c:Community) REQUIRE c.id IS UNIQUE"
        )

    def clear_graph(self) -> None:
        """Vide les nœuds Entity et Community du graphe NOVATEC avant reconstruction."""
        self._run("MATCH (n) WHERE n:Entity OR n:Community DETACH DELETE n")

    def has_data(self) -> bool:
        rows = self._run("MATCH (e:Entity) RETURN count(e) AS cnt")
        return bool(rows and rows[0]["cnt"] > 0)

    def get_counts(self) -> dict[str, int]:
        n_rows = self._run("MATCH (e:Entity) RETURN count(e) AS cnt")
        e_rows = self._run("MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS cnt")
        c_rows = self._run("MATCH (c:Community) RETURN count(c) AS cnt")
        return {
            "num_nodes": int(n_rows[0]["cnt"]) if n_rows else 0,
            "num_edges": int(e_rows[0]["cnt"]) if e_rows else 0,
            "num_communities": int(c_rows[0]["cnt"]) if c_rows else 0,
        }

    def save_graph(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        communities: dict[int, list[str]],
        community_summaries: dict[int, str],
        extraction_mode: str,
    ) -> None:
        """Persiste entièrement le graphe de connaissances et les communautés dans Neo4j via Cypher."""
        self.ensure_schema()
        self.clear_graph()

        # 1. Insertion des entités avec label dynamique métier (:Entity:<TYPE>)
        for node in nodes:
            etype = sanitize_cypher_identifier(str(node.get("type", "ENTITE")), default="ENTITE")
            if etype not in ALLOWED_ENTITY_LABELS:
                etype = "ENTITE"
            cypher = (
                f"MERGE (e:Entity:{etype} {{name: $name}}) "
                "SET e.type = $type, "
                "    e.descriptions = $descriptions, "
                "    e.sources = $sources, "
                "    e.chunk_ids = $chunk_ids, "
                "    e.community = $community, "
                "    e.extraction_mode = $extraction_mode"
            )
            self._run(
                cypher,
                {
                    "name": node["id"],
                    "type": etype,
                    "descriptions": list(node.get("descriptions", [])),
                    "sources": list(node.get("sources", [])),
                    "chunk_ids": list(node.get("chunk_ids", [])),
                    "community": int(node.get("community", 0)),
                    "extraction_mode": extraction_mode,
                },
            )

        # 2. Insertion des relations orientées typées (ex. -[:PROVOQUE_RETARD]->)
        for edge in edges:
            rel_type = sanitize_cypher_identifier(str(edge.get("relation", "LIE_A")), default="LIE_A")
            cypher = (
                "MATCH (a:Entity {name: $source}), (b:Entity {name: $target}) "
                f"MERGE (a)-[r:{rel_type}]->(b) "
                "SET r.relation = $relation, "
                "    r.relations = $relations, "
                "    r.descriptions = $descriptions, "
                "    r.sources = $sources, "
                "    r.chunk_ids = $chunk_ids, "
                "    r.weight = $weight"
            )
            self._run(
                cypher,
                {
                    "source": edge["source"],
                    "target": edge["target"],
                    "relation": rel_type,
                    "relations": list(edge.get("relations", [rel_type])),
                    "descriptions": list(edge.get("descriptions", [])),
                    "sources": list(edge.get("sources", [])),
                    "chunk_ids": list(edge.get("chunk_ids", [])),
                    "weight": float(edge.get("weight", 1.0)),
                },
            )

        # 3. Insertion des communautés Louvain et leurs résumés
        for cid, members in communities.items():
            self._run(
                "MERGE (c:Community {id: $cid}) "
                "SET c.members = $members, c.summary = $summary "
                "WITH c "
                "UNWIND $members AS mname "
                "MATCH (e:Entity {name: mname}) "
                "MERGE (e)-[:IN_COMMUNITY]->(c)",
                {
                    "cid": int(cid),
                    "members": list(members),
                    "summary": community_summaries.get(cid, ""),
                },
            )

    def fetch_all_entities(self) -> list[dict[str, Any]]:
        return self._run(
            "MATCH (e:Entity) "
            "RETURN e.name AS id, e.type AS type, e.descriptions AS descriptions, "
            "       e.sources AS sources, e.chunk_ids AS chunk_ids, "
            "       coalesce(e.community, 0) AS community, "
            "       coalesce(e.extraction_mode, 'neo4j') AS extraction_mode "
            "ORDER BY e.name"
        )

    def fetch_all_relations(self) -> list[dict[str, Any]]:
        return self._run(
            "MATCH (a:Entity)-[r]->(b:Entity) "
            "RETURN a.name AS source, b.name AS target, type(r) AS relation, "
            "       coalesce(r.relations, [type(r)]) AS relations, "
            "       coalesce(r.descriptions, []) AS descriptions, "
            "       coalesce(r.sources, []) AS sources, "
            "       coalesce(r.chunk_ids, []) AS chunk_ids, "
            "       coalesce(r.weight, 1.0) AS weight"
        )

    def fetch_communities(self) -> tuple[dict[int, list[str]], dict[int, str]]:
        rows = self._run(
            "MATCH (c:Community) "
            "RETURN c.id AS id, coalesce(c.members, []) AS members, coalesce(c.summary, '') AS summary "
            "ORDER BY c.id"
        )
        communities: dict[int, list[str]] = {}
        summaries: dict[int, str] = {}
        for row in rows:
            cid = int(row["id"])
            communities[cid] = list(row["members"])
            summaries[cid] = str(row["summary"])
        return communities, summaries

    def query_multihop_subgraph(
        self,
        seed_entities: list[str],
        max_hops: int = 4,
        limit_edges: int = 34,
    ) -> tuple[list[dict[str, Any]], list[str], set[str], str]:
        """Exécute la traversée multi-sauts directement en Cypher dans Neo4j."""
        hops = max(1, min(int(max_hops), 5))
        cypher_subgraph = (
            "MATCH (seed:Entity) WHERE seed.name IN $seeds "
            f"MATCH p = (seed)-[*1..{hops}]-(nbr:Entity) "
            "WHERE ALL(n IN nodes(p) WHERE n:Entity) "
            "  AND ALL(n IN tail(nodes(p)) WHERE n.name <> 'NOVATEC') "
            "UNWIND relationships(p) AS r "
            "WITH DISTINCT r, startNode(r) AS a, endNode(r) AS b, min(length(p)) AS hop_dist "
            "WHERE a:Entity AND b:Entity "
            "RETURN a.name AS source, b.name AS target, type(r) AS relation, "
            "       coalesce(r.relations, [type(r)]) AS relations, "
            "       coalesce(r.descriptions, []) AS descriptions, "
            "       coalesce(r.sources, []) AS sources, "
            "       coalesce(r.chunk_ids, []) AS chunk_ids, "
            "       coalesce(r.weight, 1.0) AS weight, "
            "       hop_dist "
            "ORDER BY CASE WHEN type(r) IN "
            "  ['PROVOQUE_RETARD','BLOQUE','REPORTE_A','FOURNI_PAR','DEPEND_DE',"
            "   'ASSEMBLE_SUR','VALIDE_PAR','IMPACTE_FINANCIEREMENT','ATTENUE_PAR'] "
            "  THEN 0 ELSE 1 END, weight DESC, hop_dist ASC "
            "LIMIT $limit_edges"
        )
        edge_rows = self._run(
            cypher_subgraph,
            {"seeds": seed_entities, "limit_edges": limit_edges},
        )

        sub_nodes: set[str] = set(seed_entities)
        for row in edge_rows:
            sub_nodes.add(row["source"])
            sub_nodes.add(row["target"])

        # Extraction des plus courts chemins causaux en Cypher (`shortestPath`)
        cypher_paths = (
            "MATCH (a:Entity) WHERE a.name IN $seeds "
            "MATCH (b:Entity) WHERE b.name IN $nodes AND b.name <> a.name "
            "  AND b.type IN ['EQUIPEMENT','FOURNISSEUR','EVENEMENT','RISQUE','EQUIPE'] "
            f"MATCH p = shortestPath((a)-[*1..{hops}]-(b)) "
            "WHERE ALL(n IN nodes(p) WHERE n:Entity) "
            "  AND ALL(n IN tail(nodes(p)) WHERE n.name <> 'NOVATEC') "
            "RETURN [n IN nodes(p) | n.name] AS node_names, "
            "       [r IN relationships(p) | type(r)] AS rel_types "
            "LIMIT 10"
        )
        path_rows = self._run(
            cypher_paths,
            {"seeds": seed_entities[:3], "nodes": list(sub_nodes)},
        )

        paths_text: list[str] = []
        seen_paths: set[str] = set()
        for pr in path_rows:
            names = pr["node_names"]
            rels = pr["rel_types"]
            if len(names) < 2:
                continue
            chain = " | ".join(
                f"{names[i]} --[{rels[i]}]--> {names[i + 1]}"
                for i in range(len(rels))
            )
            if chain not in seen_paths:
                seen_paths.add(chain)
                paths_text.append(chain)

        return edge_rows, paths_text, sub_nodes, cypher_subgraph
