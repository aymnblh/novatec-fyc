# Rapport Comparatif — RAG Vectoriel vs GraphRAG (Corpus NOVATEC)

## 1. Configuration expérimentale

- **Corpus** : NOVATEC SAS (`12` documents internes, `64` chunks)
- **LLM** : `local_extractive` (`extractive-offline`)
- **Embeddings** : `tfidf-local`
- **Base Vectorielle (RAG)** : `faiss (IndexFlatIP / cosinus)` (top_k = `4`)
- **Graphe de Connaissances (GraphRAG)** : `35` entités, `82` relations, `7` communautés (`offline_rule_based`)

## 2. Résultats globaux par catégorie

| Catégorie | Nb Q. | RAG — Faits contexte | GraphRAG — Faits contexte | RAG — Faits réponse | GraphRAG — Faits réponse | RAG — Sources | GraphRAG — Sources |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Questions factuelles directes (1-hop) | 3 | 100.0% | **100.0%** | 100.0% | **88.9%** | 100.0% | **100.0%** |
| Raisonnement multi-sauts & chaîne causale (Multi-hop) | 5 | 42.0% | **85.3%** | 42.0% | **63.0%** | 50.7% | **93.3%** |
| Questions globales & synthèse transversale | 2 | 66.7% | **100.0%** | 66.7% | **77.1%** | 41.7% | **58.3%** |
| **TOTAL GLOBAL** | **10** | **64.3%** | **92.7%** | **64.3%** | **73.6%** | **63.7%** | **88.3%** |

### Latence moyenne (récupération / totale)

- **RAG Vectoriel** : récupération `1.41 ms` | totale `2.0 ms`
- **GraphRAG** : récupération `11.51 ms` | totale `14.34 ms`

## 3. Étude de cas phare : l'enquête sur le report du Projet Alpha (Q4)

> **Question Q4** : *Pourquoi le lancement de l'E-Drive 400 (Projet Alpha) est-il reporté au 6 octobre 2026 ? Retracez toute la chaîne causale depuis l'incident technique d'origine jusqu'à la décision finale.*

- **RAG Vectoriel** : `17%` des maillons retrouvés dans le contexte.
  - Faits trouvés : 6 octobre 2026
  - **Maillons manquants** : four F-2, Beta Mécanique, pièces X47, cellule d'assemblage A3, équipe Qualité
  - Sources récupérées : `05_cr_comite_pilotage_qualite.md, 12_note_direction_financiere_q3.md`
- **GraphRAG** : `100%` des maillons retrouvés dans le contexte.
  - Faits trouvés : four F-2, Beta Mécanique, pièces X47, cellule d'assemblage A3, équipe Qualité, 6 octobre 2026
  - Maillons manquants : aucun
  - Sources reliées par le graphe : `01_fiche_projet_alpha.md, 05_cr_comite_pilotage_qualite.md, 06_presentation_entreprise_novatec.md, 08_rapport_fournisseur_electrovolt.md, 10_note_logistique_approvisionnements.md, 12_note_direction_financiere_q3.md, 04_cr_reunion_production_s33.md, 02_commande_fournisseur_BM2026.md, 07_fiche_projet_gamma_edrive200.md, 03_rapport_incident_four_F2.md`

**Chemins causaux extraits par GraphRAG :**

- `E-Drive 400 --[REPORTE_A]--> Projet Alpha`
- `E-Drive 400 --[REPORTE_A]--> Report au 6 octobre 2026`
- `E-Drive 400 --[ASSEMBLE_SUR]--> Cellule d'assemblage A3 | Cellule d'assemblage A3 --[LIE_A]--> E-Drive 200`
- `E-Drive 400 --[ASSEMBLE_SUR]--> Équipe Qualité | Équipe Qualité --[ASSOCIE_A]--> Projet Gamma`
- `E-Drive 400 --[ASSEMBLE_SUR]--> Équipe Qualité | Équipe Qualité --[ASSOCIE_A]--> Projet Gamma | Projet Gamma --[ASSOCIE_A]--> Alpha Fonderie`
- `Projet Alpha --[REPORTE_A]--> Report au 6 octobre 2026`

## 4. Détail complet question par question

| ID | Catégorie | RAG Contexte | GraphRAG Contexte | RAG Réponse | GraphRAG Réponse | Maillons manqués (RAG) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| Q1 | Factuelle directe (1-hop) | 100% | **100%** | 100% | **67%** | — |
| Q2 | Factuelle directe (1-hop) | 100% | **100%** | 100% | **100%** | — |
| Q3 | Factuelle directe (1-hop) | 100% | **100%** | 100% | **100%** | — |
| Q4 | Multi-sauts (Chaîne causale complète) | 17% | **100%** | 17% | **67%** | four F-2, Beta Mécanique, pièces X47, cellule d'assemblage A3, équipe Qualité |
| Q5 | Multi-sauts (Cause racine équipement) | 50% | **100%** | 50% | **75%** | four F-2, Beta Mécanique |
| Q6 | Multi-sauts (Piège sémantique F-1 vs F-2) | 60% | **60%** | 60% | **40%** | sous-traitant, 100 % |
| Q7 | Multi-sauts (Impact financier et client) | 50% | **67%** | 50% | **67%** | 36 500 €, 18 000 €, 7 500 € |
| Q8 | Multi-sauts (Fournisseur & Remédiation) | 33% | **100%** | 33% | **67%** | Beta Mécanique, mono-source, Projet Gamma, double-sourcing |
| Q9 | Globale / Synthèse transversale | 83% | **100%** | 83% | **67%** | 36 500 € |
| Q10 | Globale / Cartographie organisationnelle | 50% | **100%** | 50% | **88%** | Beta Mécanique, Alpha Fonderie, ElectroVolt Systems, équipe Qualité |

## 5. Enseignements clés pour la comparaison RAG vs GraphRAG

1. **Questions factuelles directes (1-hop, Q1–Q3)** : le RAG vectoriel est rapide, simple et très efficace lorsque toute la réponse réside dans un seul document fortement similaire à la question.
2. **Raisonnement multi-sauts (Multi-hop, Q4–Q8)** : le RAG vectoriel souffre du *fossé lexical/sémantique* — la question parle du *report au 6 octobre* et de l'*E-Drive 400*, alors que la cause racine (*panne du four F-2* chez *Beta Mécanique*) ne mentionne jamais ni le Projet Alpha ni le 6 octobre. GraphRAG comble ce fossé en traversant les relations explicites (`Projet Alpha → Pièces X47 → Beta Mécanique → Four F-2` et `Pièces X47 → Cellule A3 → Équipe Qualité → Report 6 octobre`).
3. **Questions globales (Q9–Q10)** : le RAG vectoriel reste limité à une fenêtre locale de `top_k` extraits, tandis que GraphRAG exploite les **résumés de communautés** pour fournir une vue transversale du corpus.
4. **Compromis ingénierie** : GraphRAG demande un coût d'indexation supérieur (extraction d'entités/relations et résumés de communautés) mais offre une explicabilité forte (chemins causaux traçables) et un avantage décisif dès que la connaissance est fragmentée entre plusieurs documents.
