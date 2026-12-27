# Comparaison RAG Vectoriel (FAISS) vs GraphRAG (Neo4j) — NOVATEC

Projet scolaire comparant deux architectures de génération augmentée par récupération propulsées par **Google Gemini API** (`google-genai`) sur le corpus d'entreprise open-source **NOVATEC SAS (2026)** :
- **RAG Vectoriel** : **FAISS** + embeddings **`gemini-embedding-001`**
- **GraphRAG** : **Neo4j local (Cypher)** + détection de communautés Louvain + génération **`gemini-helium`**

---

## 1. Contexte & Problème concret (NOVATEC)

**NOVATEC**, entreprise française fictive spécialisée dans la fabrication de systèmes de propulsion électrique, prépare en 2026 le lancement de l'**E-Drive 400** dans le cadre du **Projet Alpha**. Le lancement initialement fixé au 15 septembre est reporté au **6 octobre 2026**.

**Aucun document isolé ne contient toute l'explication.** Reconstituer la cause racine oblige à relier 5 documents internes distincts parmi 12 documents :

```mermaid
flowchart LR
    D3["03 — Rapport d'incident<br/>Panne du four F-2"] --> D2["02 — Commande fournisseur<br/>Beta Mécanique → Pièces X47"]
    D2 --> D1["01 — Fiche Projet Alpha<br/>E-Drive 400 dépend des pièces X47"]
    D2 --> D4["04 — CR Production S33<br/>Arrêt cellule d'assemblage A3"]
    D4 --> D5["05 — CR Comité Qualité<br/>Impact équipe Qualité → Report au 6 octobre 2026"]
```

---

## 2. Démarrage rapide (Neo4j Local + Gemini API)

### Étape 1 — Installer les dépendances Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Étape 2 — Démarrer Neo4j local (Docker ou Neo4j Desktop)

**Option A — Avec Docker (1 commande, recommandé) :**
```powershell
docker compose up -d
```
- **Neo4j Browser** : [http://localhost:7474](http://localhost:7474)
- **URI Bolt** : `bolt://localhost:7687`
- **Identifiants par défaut** : `neo4j` / `novatec2026`

**Option B — Avec Neo4j Desktop :** créez une base locale sur `bolt://localhost:7687` et renseignez son mot de passe dans `.env`.

### Étape 3 — Configurer `.env`

```powershell
Copy-Item .env.example .env
```

Renseignez votre clé Gemini ([Google AI Studio](https://aistudio.google.com/apikey)) :

```env
GEMINI_API_KEY=votre_cle_api_ici
GEMINI_MODEL=gemini-helium
GEMINI_EMBEDDING_MODEL=gemini-embedding-001

NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=novatec2026
NEO4J_DATABASE=neo4j
```

---

## 3. Utilisation

### A. Interface Web côte à côte (RAG Vectoriel vs GraphRAG Neo4j)

```powershell
.\.venv\Scripts\python.exe app.py
```

Ouvrez **[http://127.0.0.1:8000](http://127.0.0.1:8000)** :
- **À gauche** : Chatbot **RAG Vectoriel** (FAISS + `gemini-embedding-001`).
- **À droite** : Chatbot **GraphRAG** (**Neo4j Cypher** + communautés + `gemini-helium`), affichant les **chaînes causales** et la **requête Cypher** exécutée.
- **En haut** : barre commune + questions rapides pour envoyer la même question aux deux chatbots en un clic.

### B. Benchmark complet (10 questions + graphiques + rapport)

```powershell
.\.venv\Scripts\python.exe run_benchmark.py --rebuild-graph
```

### C. Démonstration CLI côte à côte

```powershell
.\.venv\Scripts\python.exe main.py --demo
```

---

## 4. Requêtes Cypher à montrer dans Neo4j Browser (`http://localhost:7474`)

Une fois le graphe chargé dans Neo4j, vous pouvez exécuter ces requêtes en direct devant le jury :

```cypher
// 1. Visualiser tout le graphe NOVATEC (entités et relations métier)
MATCH (a:Entity)-[r]->(b:Entity)
RETURN a, r, b
```

```cypher
// 2. Retracer automatiquement le plus court chemin entre la panne du Four F-2 et le report au 6 octobre
MATCH (a:Entity {name: "Four F-2"}), (b:Entity {name: "Report au 6 octobre 2026"}),
      p = shortestPath((a)-[*1..5]-(b))
WHERE ALL(n IN nodes(p) WHERE n:Entity)
RETURN p
```

```cypher
// 3. Lister les communautés Louvain et leurs résumés générés par Gemini
MATCH (c:Community)
RETURN c.id AS communaute, size(c.members) AS nb_entites, c.summary AS resume
ORDER BY c.id
```
