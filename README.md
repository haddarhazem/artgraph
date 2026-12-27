# ArtGraph : un guide de musée multimodal

MVP de projet GenAI. On pose une question en français, éventuellement sur une image de tableau ; un agent choisit ses outils et répond à partir d'un graphe de connaissances. Tout tourne en local, sans clé d'API.

## Architecture

```
Question ──> Agent ReAct (LangGraph + Qwen2.5-1.5B)
                 │  protocole MCP (stdio)
                 ▼
            Serveur MCP
             ├─ identifier_image     CLIP zero-shot
             ├─ rechercher           GraphRAG (embeddings + PageRank personnalisé)
             └─ oeuvres_similaires   GCN
```

| Notion | Fichier | Rôle |
|---|---|---|
| RAG / GraphRAG | `graphrag.py` | Les entités citées (à défaut, les résultats du RAG) servent de départ, un PageRank personnalisé étend la recherche à leurs voisins |
| GCN | `gcn.py` | Deux couches écrites à la main ; prédit le mouvement d'une œuvre et trouve les œuvres proches |
| CLIP | `vision.py` | Reconnaît un tableau en comparant l'image à des descriptions textuelles |
| MCP | `mcp_server.py` | Expose les trois modules comme outils |
| ReAct + LangGraph | `agent.py`, `llm.py` | Boucle raisonner → agir → observer |
| Métriques | `evaluate.py` | Recall@8, MRR, exactitude, choix d'outil, réponses correctes |

Données : `data/art.json` (20 œuvres, 11 artistes, 12 musées, 4 mouvements) et 12 images du domaine public (Wikimedia Commons).

## Installation (Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Les modèles (environ 4 Go) sont téléchargés depuis Hugging Face à la première utilisation. Prévoir environ 8 Go de RAM libre.

## Utilisation

```powershell
.venv\Scripts\python agent.py "Quel artiste a influencé Rembrandt ?"
.venv\Scripts\python agent.py "Qui a peint le tableau de l'image nuit_etoilee.jpg ?"
.venv\Scripts\python agent.py            # mode interactif
.venv\Scripts\python evaluate.py         # toutes les métriques
.venv\Scripts\python evaluate.py gcn     # une seule partie : retrieval, gcn, clip ou agent
```

## Résultats

| Composant | Référence | Notre méthode |
|---|---|---|
| Recherche, Recall@8 (12 questions) | RAG : 0,51 ; avec entités : 0,56 | GraphRAG : 0,81 ; avec entités : **1,00** |
| Recherche, MRR | RAG : 0,64 ; avec entités : 0,71 | GraphRAG : 0,72 ; avec entités : **0,74** |
| Mouvement, leave-one-out (20 œuvres, 3 graines) | MLP sans graphe : 0,22 | GCN : **0,83** |
| CLIP, top-1 (12 images) | hasard : 0,08 | **1,00** (aussi en noir et blanc et recadré) |
| Agent (10 questions) | | bon outil : **10/10**, réponse attendue présente : **10/10**, environ 45 s par question sur CPU |

## Limites

- Les jeux de test sont très petits : ces chiffres illustrent la démarche, ils ne prouvent pas une performance générale.
- Le graphe est construit depuis un JSON écrit à la main, pas extrait de textes par un LLM comme dans le GraphRAG de Microsoft.
- Le GCN profite surtout du fait que les œuvres d'un même artiste sont reliées entre elles.
- CLIP choisit toujours parmi les 12 œuvres connues, même pour une image inconnue. Ces tableaux célèbres étaient probablement dans ses données d'entraînement.
- La métrique de l'agent vérifie seulement qu'un mot attendu est présent. Le petit modèle ajoute parfois des détails faux : il a par exemple situé le Mauritshuis à Rotterdam au lieu de La Haye. Mesurer la fidélité au contexte serait l'étape suivante.
- L'appel d'outil est imposé au premier tour : sans cela, Qwen2.5-1.5B répondait souvent de mémoire et se trompait. La liaison d'entités a été ajoutée après une première évaluation ; 4 des 12 questions de recherche et 5 des 10 questions de l'agent ont été écrites après ce diagnostic.
