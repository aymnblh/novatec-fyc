# RAG Vectoriel vs GraphRAG — NOVATEC

Projet de comparaison entre deux approches de recherche augmentée par génération (**RAG Vectoriel** vs **GraphRAG**) sur un corpus fictif d'entreprise (**NOVATEC SAS**, 12 documents internes, 64 chunks).

L'objectif : comprendre **qui excelle et dans quel cas** (questions directes, raisonnement multi-sauts, questions globales).

---

## 🛠️ Technologies utilisées

| Composant | Outil / Technologie |
| :--- | :--- |
| **RAG Vectoriel** | `FAISS` (`IndexFlatIP` / similarité cosinus) |
| **GraphRAG** | `Neo4j` (local, requêtes Cypher) + `NetworkX` (communautés Louvain) |
| **LLM & Embeddings** | `Google Gemini API` (`google-genai` : `gemini-helium`, `gemini-embedding-001`) |
| **Interface Web** | `FastAPI` + `Uvicorn` (comparaison côte à côte) |
| **Visualisation** | `Matplotlib`, `PyVis` |
| **Mode hors ligne (benchmark)** | `tfidf-local` + `local_extractive` (sans clé API) |

---

## 📊 Résultats comparatifs

Benchmark réalisé sur **10 questions** réparties en 3 catégories (voir [benchmark_report.md](outputs/benchmark_report.md)).

### Vue globale

| Catégorie | Nb Q. | RAG — Faits contexte | GraphRAG — Faits contexte | RAG — Faits réponse | GraphRAG — Faits réponse |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Factuelles directes (1-hop)** | 3 | 100,0% | **100,0%** | **100,0%** | 88,9% |
| **Multi-sauts / chaîne causale** | 5 | 42,0% | **85,3%** | 42,0% | **63,0%** |
| **Globales / synthèse** | 2 | 66,7% | **100,0%** | 66,7% | **77,1%** |
| **TOTAL** | **10** | **64,3%** | **92,7%** | **64,3%** | **73,6%** |

| Autres métriques | RAG Vectoriel | GraphRAG |
| :--- | :---: | :---: |
| **Couverture des sources** | 63,7% | **88,3%** |
| **Latence récupération** | **1,41 ms** | 11,51 ms |
| **Latence totale moyenne** | **2,0 ms** | 14,34 ms |

![Graphiques comparatifs RAG vs GraphRAG](outputs/benchmark_charts.png)

### Cas phare : le report du Projet Alpha (Q4)

> *Pourquoi le lancement de l'E-Drive 400 (Projet Alpha) est-il reporté au 6 octobre 2026 ?*

Pour répondre complètement, il faut relier **5 documents différents** :
`Four F-2 (panne)` → `Beta Mécanique` → `Pièces X47` → `Cellule d'assemblage A3` → `Équipe Qualité` → `Report au 6 octobre 2026`.

- **RAG Vectoriel** : **17%** des maillons retrouvés (rate le four F-2, Beta Mécanique, les pièces X47, la cellule A3 et l'équipe Qualité).
- **GraphRAG** : **100%** des maillons retrouvés grâce au parcours des relations du graphe.

![Graphe de connaissances NOVATEC](outputs/knowledge_graph.png)

---

## ✅ Qui excelle ?

- **GraphRAG** excelle sur les **questions multi-sauts** et **globales** (meilleure couverture des faits et des sources, chemins causaux explicables).
- **RAG Vectoriel** excelle en **vitesse** (~7× plus rapide), en **simplicité** et sur les **questions factuelles directes (1-hop)**.

---

## 🚀 Lancer le projet rapidement

```powershell
# 1. Installer les dépendances
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configurer l'environnement (optionnel pour le mode Gemini + Neo4j)
Copy-Item .env.example .env

# 3. Démarrer Neo4j local (optionnel, via Docker)
docker compose up -d

# 4. Lancer l'interface web côte à côte
.\.venv\Scripts\python.exe app.py
```

Ouvrez ensuite `http://127.0.0.1:8000` dans votre navigateur.

Pour relancer le benchmark :

```powershell
.\.venv\Scripts\python.exe run_benchmark.py --rebuild-graph
```
