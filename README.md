# Comparaison RAG Vectoriel vs GraphRAG — Cas d'étude NOVATEC

Projet scolaire complet comparant deux architectures de génération augmentée par récupération (**RAG Vectoriel classique** vs **GraphRAG**) sur un corpus d'entreprise open-source réaliste (**NOVATEC SAS**, 2026).

---

## 1. Contexte & Problème concret (NOVATEC)

**NOVATEC**, entreprise française fictive spécialisée dans la fabrication de systèmes de propulsion électrique, prépare en 2026 le lancement de l'**E-Drive 400** dans le cadre du **Projet Alpha**. À quelques semaines du lancement prévu le 15 septembre, le projet est reporté au **6 octobre 2026**.

**Aucun document isolé ne contient toute l'explication.** Reconstituer la cause racine oblige à relier 5 documents internes distincts noyés parmi 12 documents d'entreprise :

```mermaid
flowchart LR
    D3["03 — Rapport d'incident<br/>Panne du four F-2"] --> D2["02 — Commande fournisseur<br/>Beta Mécanique → Pièces X47"]
    D2 --> D1["01 — Fiche Projet Alpha<br/>E-Drive 400 dépend des pièces X47"]
    D2 --> D4["04 — CR Production S33<br/>Arrêt cellule d'assemblage A3"]
    D4 --> D5["05 — CR Comité Qualité<br/>Impact équipe Qualité → Report au 6 octobre 2026"]
```

- **Pourquoi le RAG vectoriel échoue sur cette enquête multi-sauts ?**  
  Lorsqu'on demande *« Pourquoi le lancement de l'E-Drive 400 est-il reporté au 6 octobre 2026 ? »*, la recherche vectorielle `top_k` récupère les extraits contenant *"E-Drive 400"*, *"Projet Alpha"* et *"6 octobre"* (documents `01`, `05`, `12`), mais rate le rapport d'incident du **four F-2** (`03`) et la commande **Beta Mécanique** (`02`) qui ne mentionnent jamais ni le Projet Alpha, ni l'E-Drive 400, ni le 6 octobre.
- **Pourquoi GraphRAG réussit ?**  
  GraphRAG extrait un **graphe de connaissances** reliant les entités inter-documents (`Projet Alpha → Pièces X47 → Beta Mécanique → Four F-2` et `Pièces X47 → Cellule A3 → Équipe Qualité → Report 6 octobre`), détecte des **communautés thématiques** (Louvain) et parcourt le graphe en **multi-sauts** (Local Search) ou synthétise les communautés (Global Search).

---

## 2. Architecture du projet

```text
.
├── .env.example                 # Configuration multi-backend (Gemini, OpenAI, Groq, Ollama, local)
├── requirements.txt             # Dépendances Python
├── main.py                      # Comparateur CLI côte à côte (mode démo ou interactif)
├── run_benchmark.py             # Benchmark 10 questions (1-hop, multi-hop, global) + rapports/graphiques
├── data/
│   ├── novatec/                 # Corpus open-source NOVATEC (12 documents Markdown, CC0 1.0)
│   └── questions_benchmark.json # Jeu d'évaluation structuré avec faits et sources attendus
├── src/
│   ├── config.py                # Chargement typé des variables `.env`
│   ├── document_loader.py       # Chargement Markdown + chunking sémantique par section
│   ├── llm_provider.py          # Client LLM unifié (Gemini/OpenAI/Groq/Ollama/Offline) + Embeddings
│   ├── vector_rag.py            # RAG Vectoriel (FAISS / ChromaDB / NumPy cosinus)
│   ├── graph_rag.py             # GraphRAG (Extraction KG, NetworkX, Louvain, Multi-Hop, Global, Visu)
│   └── evaluator.py             # Métriques (Recall faits contexte/réponse, sources, latence, graphiques)
└── outputs/                     # Artefacts générés (graphe PNG/HTML, rapport Markdown, graphiques)
```

---

## 3. Installation rapide

### 1. Créer un environnement virtuel et installer les dépendances

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configurer le backend via `.env`

Copiez `.env.example` vers `.env` :

```powershell
Copy-Item .env.example .env
```

Puis choisissez l'un des modes suivants dans `.env` :

| Mode | Configuration `.env` | Remarques |
| :--- | :--- | :--- |
| **Ollama (100 % local, gratuit)** | `LLM_PROVIDER=ollama`<br>`LLM_MODEL=llama3.2` (ou `mistral`, `qwen2.5:7b`) | Lancer `ollama pull llama3.2` au préalable |
| **Google Gemini API** | `LLM_PROVIDER=gemini`<br>`GEMINI_API_KEY=...` | Modèle par défaut : `gemini-2.5-flash` |
| **Groq API (très rapide)** | `LLM_PROVIDER=groq`<br>`GROQ_API_KEY=...` | Modèle par défaut : `llama-3.3-70b-versatile` |
| **OpenAI API** | `LLM_PROVIDER=openai`<br>`OPENAI_API_KEY=...` | Modèle par défaut : `gpt-4o-mini` |
| **Mode Démo Hors-Ligne (sans clé)** | `LLM_PROVIDER=local_extractive` | Permet d'exécuter immédiatement le benchmark et les visualisations sans API |

Pour la base vectorielle du RAG classique :
- `VECTOR_STORE=faiss` (par défaut, rapide et léger)
- `VECTOR_STORE=chromadb` (alternative ChromaDB HNSW)

---

## 4. Utilisation

### A. Lancer le benchmark complet (10 questions + graphiques + rapport)

```powershell
python run_benchmark.py
```

Exemples avec surcharge CLI (sans modifier `.env`) :

```powershell
# Exemple avec Gemini + FAISS
python run_benchmark.py --provider gemini --vector-store faiss --rebuild-graph

# Exemple avec Ollama local + ChromaDB
python run_benchmark.py --provider ollama --model llama3.2 --vector-store chromadb

# Exemple rapide hors-ligne (sans clé API)
python run_benchmark.py --provider local_extractive --embedding tfidf
```

Ce script génère automatiquement dans `outputs/` :
- `outputs/benchmark_report.md` : rapport comparatif complet en Markdown
- `outputs/benchmark_charts.png` : graphiques comparatifs (1-hop vs Multi-hop vs Global)
- `outputs/knowledge_graph.png` : image haute résolution du graphe NOVATEC (chaîne causale en rouge)
- `outputs/knowledge_graph.html` : graphe interactif navigable dans votre navigateur
- `outputs/knowledge_graph.json` : graphe sauvegardé en cache (évite de relancer les appels LLM d'extraction)

### B. Démonstration interactive côte à côte (idéale en soutenance)

```powershell
# Question phare sur la chaîne causale du retard du Projet Alpha
python main.py --demo

# Poser une question personnalisée
python main.py -q "Le retard est-il dû au four interne F-1 ou à un fournisseur ?"

# Mode interactif (boucle de questions)
python main.py
```

### C. Lancer l'interface Web dédiée pour chaque chatbot (Recommandé pour la soutenance)

```powershell
.\.venv\Scripts\python.exe app.py
```

Ouvrez ensuite **http://127.0.0.1:8000** dans votre navigateur. L'interface sobre et sans onglets affiche directement les deux chatbots **côte à côte** :
- **À gauche — Chatbot RAG Vectoriel** (FAISS / ChromaDB) avec son propre champ de saisie, ses sources cliquables et ses scores cosinus.
- **À droite — Chatbot GraphRAG** (Graphe de connaissances + Communautés) avec son propre champ de saisie, ses entités, ses chaînes causales multi-sauts et ses sources cliquables.
- **En haut** : une barre commune + questions rapides pour envoyer la même question aux deux chatbots en un clic, ainsi qu'un bouton **Configurer** pour changer de LLM / `.env` à chaud.

---

## 5. Grille de comparaison pédagogique (pour la soutenance)

| Critère | RAG Vectoriel (FAISS / ChromaDB) | GraphRAG (NetworkX + Communautés) |
| :--- | :--- | :--- |
| **Principe** | Similarité cosinus entre la question et des chunks indépendants | Extraction d'entités/relations + traversée multi-sauts + résumés de communautés |
| **Questions 1-hop (Q1–Q3)** | Excellent, très rapide et peu coûteux | Excellent (légèrement plus lent) |
| **Questions Multi-hop (Q4–Q8)** | Limité par le fossé sémantique entre documents disjoints | Très supérieur : relie automatiquement toute la chaîne `Four F-2 → Beta Mécanique → X47 → A3 → Qualité → 6 oct.` |
| **Questions Globales (Q9–Q10)** | Vision locale bornée à `top_k` extraits | Vue d'ensemble via les résumés de communautés Louvain |
| **Coût d'indexation** | Faible (embeddings uniquement) | Plus élevé (appels LLM d'extraction + résumés) — mitigé par le cache JSON |
| **Explicabilité** | Liste de chunks + scores cosinus | Chemins causaux explicites (`A --[REL]--> B`) + graphe visuel navigable |
