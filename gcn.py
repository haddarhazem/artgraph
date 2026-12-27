"""GCN (Kipf & Welling, 2017) écrit à la main : prédit le mouvement d'une œuvre."""
import torch
import torch.nn.functional as F

from graphrag import DATA


class GCN(torch.nn.Module):
    """Deux couches H' = Â·H·W, avec Â = D^-1/2 (A+I) D^-1/2."""

    def __init__(self, entree, classes, cache=16):
        super().__init__()
        self.w1 = torch.nn.Linear(entree, cache)
        self.w2 = torch.nn.Linear(cache, classes)

    def forward(self, x, a):
        h = F.relu(a @ self.w1(x))
        return a @ self.w2(F.dropout(h, 0.5, self.training)), h


class ClassifieurMouvement:
    def __init__(self, g, encodeur, avec_graphe=True):
        # Les nœuds « mouvement » sont retirés : ils contiennent la réponse à prédire.
        self.noeuds = [n for n, d in g.nodes(data=True) if d["type"] != "mouvement"]
        self.classes = list(DATA["mouvements"])
        self.oeuvres = list(DATA["oeuvres"])
        idx = {n: i for i, n in enumerate(self.noeuds)}
        self.idx_oeuvres = torch.tensor([idx[o] for o in self.oeuvres])

        # Attributs : descriptions seules, sans nom d'artiste ni de musée ajouté.
        brut = {**{n: a["texte"] for n, a in DATA["artistes"].items()},
                **{n: o["texte"] for n, o in DATA["oeuvres"].items()},
                **DATA["musees"]}
        self.x = encodeur([brut[n] for n in self.noeuds]).clone()

        a = torch.eye(len(self.noeuds))
        if avec_graphe:  # sans graphe, le modèle devient un simple MLP (baseline)
            for u, v in g.edges:
                if u in idx and v in idx:
                    a[idx[u], idx[v]] = a[idx[v], idx[u]] = 1
        d = a.sum(1).pow(-0.5)
        self.a = d[:, None] * a * d[None, :]

        self.y = torch.tensor([
            self.classes.index(DATA["artistes"][DATA["oeuvres"][o]["artiste"]]["mouvement"])
            for o in self.oeuvres])

    def entrainer(self, masque, epoques=150, graine=0):
        """Entraîne sur les œuvres du masque ; renvoie probabilités et embeddings des œuvres."""
        torch.manual_seed(graine)
        modele = GCN(self.x.shape[1], len(self.classes))
        opt = torch.optim.Adam(modele.parameters(), lr=0.01, weight_decay=5e-4)
        for _ in range(epoques):
            modele.train()
            opt.zero_grad()
            sortie, _ = modele(self.x, self.a)
            F.cross_entropy(sortie[self.idx_oeuvres][masque], self.y[masque]).backward()
            opt.step()
        modele.eval()
        with torch.no_grad():
            sortie, h = modele(self.x, self.a)
        return sortie[self.idx_oeuvres].softmax(1), h[self.idx_oeuvres]

    def _sans(self, i):
        masque = torch.ones(len(self.oeuvres), dtype=torch.bool)
        masque[i] = False
        return masque

    def analyser(self, oeuvre, k=3):
        """Mouvement prédit (étiquette de l'œuvre cachée) et œuvres voisines dans l'espace GCN."""
        i = self.oeuvres.index(oeuvre)
        probas, h = self.entrainer(self._sans(i))
        sim = F.cosine_similarity(h[i][None], h)
        sim[i] = -1
        c = int(probas[i].argmax())
        return {"oeuvre": oeuvre, "mouvement_predit": self.classes[c],
                "confiance": round(float(probas[i, c]), 2),
                "oeuvres_similaires": [self.oeuvres[j] for j in sim.topk(k).indices.tolist()]}

    def leave_one_out(self, graine=0):
        """Exactitude en validation croisée : chaque œuvre est testée sans son étiquette."""
        bons = [int(self.entrainer(self._sans(i), graine=graine)[0][i].argmax()) == int(self.y[i])
                for i in range(len(self.oeuvres))]
        return sum(bons) / len(bons)
