# Comparaison RAG Vectoriel vs GraphRAG — NOVATEC (Google Gemini API)

Projet scolaire comparant deux architectures de génération augmentée par récupération (**RAG Vectoriel FAISS** vs **GraphRAG NetworkX**) propulsées **exclusivement par Google Gemini API** (`google-genai`), sur un corpus d'entreprise open-source réaliste (**NOVATEC SAS**, 2026).

---

## 1. Contexte & Problème concret (NOVATEC)

**NOVATEC**, entreprise française fictive spécialisée dans la fabrication de systèmes de propulsion électrique, prépare en 2026 le lancement de l'**E-Drive 400** dans le cadre du **Projet Alpha**. À quelques semaines du lancement initialement prévu le 15 septembre, le projet est reporté au **6 octobre 2026**.

**Aucun document isolé ne contient toute l'explication.** Reconstituer la cause racine oblige à relier 5 documents internes distincts noyés parmi 12 documents d'entreprise :

```mermaid
flowchart LR
    D3["03 — Rapport d'incident<br/>Panne du four F-2"] --> D2["02 — Commande fournisseur<br/>Beta Mécanique → Pièces X47"]
    D2 --> D1["01 — Fiche Projet Alpha<br/>E-Drive 400 dépend des pièces X47"]
    D2 --> D4["04 — CR Production S33<br/>Arrêt cellule d'assemblage A3"]
    D4 --> D5["05 — CR Comité Qualité<br/>Impact équipe Qualité → Report au 6 octobre 2026"]
```

---

## 2. Stack technique (100 % Google Gemini API)

- **Génération & Extraction structurée JSON** : Google Gemini Interactions API (`google-genai`, modèle par défaut `gemini-helium`, compatible `gemini-3.5-flash-lite`, `gemini-4-neon`, `gemini-4-carbon`)
- **Embeddings** : `gemini-embedding-001` (ou `gemini-embedding-2`)
- **RAG Vectoriel** : `faiss-cpu` (IndexFlatIP / similarité cosinus)
- **GraphRAG** : `networkx` (graphe dirigé, détection de communautés Louvain, traversée multi-sauts, résumés de communautés) + `matplotlib` / `pyvis`
- **Interface Web** : `FastAPI` + interface sobre côte à côte (sans onglets)

---

## 3. Installation & Configuration

### 1. Installer les dépendances

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configurer votre clé Gemini API

Créez `.env` à partir de `.env.example` et renseignez votre clé (gratuite sur [Google AI Studio](https://aistudio.google.com/apikey)) :

```powershell
Copy-Item .env.example .env
```

```env
GEMINI_API_KEY=votre_cle_api_ici
GEMINI_MODEL=gemini-helium
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

---

## 4. Utilisation

### A. Interface Web côte à côte (RAG Vectoriel à gauche, GraphRAG à droite)

```powershell
.\.venv\Scripts\python.exe app.py
```

Ouvrez **http://127.0.0.1:8000** :
- Envoyez la même question aux deux chatbots depuis la barre du haut (ou via les questions rapides `Q1`, `Q4`, `Q5`, `Q6`, `Q7`, `Q9`).
- Ou discutez séparément dans la colonne **RAG Vectoriel** ou la colonne **GraphRAG**.
- Cliquez sur **Clé Gemini / Config** si vous souhaitez saisir votre clé ou changer de modèle Gemini directement depuis l'interface.

### B. Benchmark complet (10 questions + rapport Markdown + graphiques)

```powershell
.\.venv\Scripts\python.exe run_benchmark.py --rebuild-graph
```

Génère dans `outputs/` : `benchmark_report.md`, `benchmark_charts.png`, `benchmark_results.json`, `knowledge_graph.png`, `knowledge_graph.html` et le cache `knowledge_graph.json`.

### C. Démonstration CLI côte à côte

```powershell
.\.venv\Scripts\python.exe main.py --demo
```
