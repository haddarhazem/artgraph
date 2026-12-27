"""RAG et GraphRAG sur un petit graphe de connaissances (œuvres, artistes, mouvements, musées)."""
import json
import re
import unicodedata
from pathlib import Path

import networkx as nx
import torch
from transformers import AutoModel, AutoTokenizer, logging

logging.set_verbosity_error()
logging.disable_progress_bar()

RACINE = Path(__file__).parent
DATA = json.loads((RACINE / "data" / "art.json").read_text(encoding="utf-8"))
MODELE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
PHRASES = {"PEINT_PAR": "a été peint par", "EXPOSÉ_À": "est exposé à",
           "APPARTIENT_À": "appartient au mouvement", "INFLUENCÉ_PAR": "a été influencé par"}


def normaliser(texte):
    """Minuscules sans accents, pour comparer des noms."""
    return "".join(c for c in unicodedata.normalize("NFD", texte.lower().replace("’", "'"))
                   if not unicodedata.combining(c))


def construire_graphe():
    """Chaque nœud porte un texte (utilisé par le RAG), chaque arête une relation."""
    g = nx.DiGraph()
    for nom, texte in DATA["mouvements"].items():
        g.add_node(nom, type="mouvement", texte=f"{nom} : {texte}")
    for nom, ville in DATA["musees"].items():
        g.add_node(nom, type="musee", texte=f"{nom} : musée situé à {ville}.")
    for nom, a in DATA["artistes"].items():
        g.add_node(nom, type="artiste", texte=f"{nom} : {a['texte']}")
    for nom, o in DATA["oeuvres"].items():
        texte = f"{nom} de {o['artiste']}, {o['technique']}, {o['annee']}, {o['musee']}. {o['texte']}"
        g.add_node(nom, type="oeuvre", texte=texte)
        g.add_edge(nom, o["artiste"], relation="PEINT_PAR")
        g.add_edge(nom, o["musee"], relation="EXPOSÉ_À")
    for nom, a in DATA["artistes"].items():
        g.add_edge(nom, a["mouvement"], relation="APPARTIENT_À")
        for source in a["influence_par"]:
            g.add_edge(nom, source, relation="INFLUENCÉ_PAR")
    return g


class Encodeur:
    """Embeddings de phrases : moyenne des tokens puis normalisation L2."""

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MODELE)
        self.modele = AutoModel.from_pretrained(MODELE).eval()

    @torch.no_grad()
    def __call__(self, textes):
        x = self.tok(textes, padding=True, truncation=True, return_tensors="pt")
        h = self.modele(**x).last_hidden_state
        masque = x["attention_mask"].unsqueeze(-1)
        return torch.nn.functional.normalize((h * masque).sum(1) / masque.sum(1), dim=1)


class GraphRAG:
    def __init__(self, encodeur=None):
        self.g = construire_graphe()
        self.noeuds = list(self.g.nodes)
        self.encodeur = encodeur or Encodeur()
        self.vecteurs = self.encodeur([self.g.nodes[n]["texte"] for n in self.noeuds])

    def entites(self, question):
        """Liaison d'entités : nœuds dont le nom (ou le nom de famille) est cité dans la question."""
        q = normaliser(question)
        trouves = []
        for n in self.noeuds:
            nom = re.sub(r"^(la |le |les |l'|une |un )", "", normaliser(n))
            formes = [nom] + ([nom.split()[-1]] if self.g.nodes[n]["type"] == "artiste" else [])
            if any(re.search(rf"\b{re.escape(f)}\b", q) for f in formes):
                trouves.append(n)
        return trouves

    def rag(self, question, k=8, lier=False):
        """RAG classique : les k textes les plus proches (cosinus), entités citées en tête si lier."""
        scores = self.vecteurs @ self.encodeur([question])[0]
        if lier:
            for n in self.entites(question):
                scores[self.noeuds.index(n)] += 1
        top = scores.topk(k)
        return [(self.noeuds[i], s) for s, i in zip(top.values.tolist(), top.indices.tolist())]

    def graphrag(self, question, k=8, lier=True, graines=3):
        """GraphRAG : des nœuds de départ, puis un PageRank personnalisé propage dans le graphe.

        Départ = entités citées ; à défaut, les résultats du RAG vectoriel.
        """
        depart = {n: 1 for n in self.entites(question)} if lier else {}
        depart = depart or {n: max(s, 1e-6) for n, s in self.rag(question, graines)}
        scores = nx.pagerank(self.g.to_undirected(), personalization=depart)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

    def contexte(self, question, k=8):
        """Texte donné au LLM : relations entre les nœuds trouvés, puis leurs descriptions."""
        noms = [n for n, _ in self.graphrag(question, k)]
        aretes = sorted(self.g.subgraph(noms).edges(data=True),
                        key=lambda e: noms.index(e[0]) + noms.index(e[1]))
        faits = [f"- {a} {PHRASES[d['relation']]} {b}." for a, b, d in aretes]
        textes = [f"- {self.g.nodes[n]['texte']}" for n in noms]
        return "\n".join(["Relations :", *faits, "Descriptions :", *textes])
