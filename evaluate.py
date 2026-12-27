"""Métriques d'évaluation. Usage : python evaluate.py [retrieval|gcn|clip|agent]  (tout par défaut)"""
import asyncio
import sys
import time

from graphrag import normaliser

# (question, nœuds qu'il faut retrouver) ; les dernières demandent plusieurs sauts dans le graphe.
RECHERCHE = [
    ("Qui a peint la Joconde ?", ["La Joconde", "Léonard de Vinci"]),
    ("Où est exposée La Nuit étoilée ?", ["La Nuit étoilée", "MoMA"]),
    ("Quel peintre a inventé le pointillisme ?", ["Georges Seurat"]),
    ("À quel mouvement appartient l'auteur de La Laitière ?", ["Johannes Vermeer", "Baroque"]),
    ("Quel artiste a influencé Rembrandt ?", ["Rembrandt", "Le Caravage"]),
    ("Quels artistes ont influencé l'auteur de La Nuit étoilée ?",
     ["Vincent van Gogh", "Rembrandt", "Claude Monet"]),
    ("À quel mouvement appartient le peintre qui a influencé Raphaël ?",
     ["Raphaël", "Léonard de Vinci", "Renaissance"]),
    ("Qui a influencé le peintre du Bal du moulin de la Galette ?", ["Auguste Renoir", "Raphaël"]),
    ("Dans quelle ville peut-on voir Le Souper à Emmaüs ?", ["Le Souper à Emmaüs", "National Gallery"]),
    ("Quel mouvement représente l'auteur des Joueurs de cartes ?",
     ["Paul Cézanne", "Post-impressionnisme"]),
    ("Quelles œuvres de Vermeer sont exposées à Amsterdam ?", ["La Laitière", "Rijksmuseum"]),
    ("Quel tableau montre une dissection ?", ["La Leçon d'anatomie du docteur Tulp"]),
]

# (question, outils attendus, mots dont au moins un doit figurer dans la réponse)
AGENT = [
    ("Qui a peint La Laitière ?", {"rechercher"}, ["vermeer"]),
    ("Quel artiste a influencé Rembrandt ?", {"rechercher"}, ["caravage"]),
    ("Dans quel musée se trouve La Nuit étoilée ?", {"rechercher"}, ["moma"]),
    ("Recommande des œuvres similaires à Coquelicots.", {"oeuvres_similaires"}, ["ombrelle", "impression, soleil", "balancoire", "moulin de la galette"]),
    ("Qui a peint le tableau de l'image nuit_etoilee.jpg ?", {"identifier_image"}, ["van gogh"]),
    ("Qui a peint Le Printemps ?", {"rechercher"}, ["botticelli"]),
    ("Où est exposée La Jeune Fille à la perle ?", {"rechercher"}, ["mauritshuis"]),
    ("À quel mouvement appartient Georges Seurat ?", {"rechercher"}, ["post-impressionnisme"]),
    ("Quel artiste a influencé Raphaël ?", {"rechercher"}, ["vinci"]),
    ("Quel est le tableau dans laitiere.jpg ?", {"identifier_image"}, ["laitiere"]),
]


def eval_retrieval():
    from graphrag import GraphRAG
    moteur = GraphRAG()
    for nom, methode in [("RAG", moteur.rag), ("GraphRAG", moteur.graphrag)]:
        for lier in (False, True):  # avec ou sans liaison d'entités
            rappel = mrr = 0
            for question, attendus in RECHERCHE:
                noms = [n for n, _ in methode(question, 8, lier)]
                rappel += sum(a in noms for a in attendus) / len(attendus)
                mrr += max((1 / (noms.index(a) + 1) for a in attendus if a in noms), default=0)
            n = len(RECHERCHE)
            print(f"{nom + (' + entités' if lier else ''):<19} Recall@8 = {rappel / n:.2f}   "
                  f"MRR = {mrr / n:.2f}   ({n} questions)")


def eval_gcn():
    from gcn import ClassifieurMouvement
    from graphrag import Encodeur, construire_graphe
    g, enc = construire_graphe(), Encodeur()
    for nom, avec in [("MLP (sans graphe)", False), ("GCN", True)]:
        c = ClassifieurMouvement(g, enc, avec)
        scores = [c.leave_one_out(s) for s in range(3)]
        print(f"{nom:<18} exactitude leave-one-out = {sum(scores) / 3:.2f}   (3 graines : "
              f"{', '.join(f'{s:.2f}' for s in scores)})")


def eval_clip():
    from PIL import Image, ImageOps
    from graphrag import DATA
    from vision import IMAGES, Vision
    vision = Vision()

    def recadrer(im):
        l, h = im.size
        return im.crop((l // 4, h // 4, 3 * l // 4, 3 * h // 4))

    variantes = {"originale": lambda im: im, "noir et blanc": ImageOps.grayscale,
                 "recadrée 50 %": recadrer}
    for nom, transformer in variantes.items():
        bons = [vision.identifier(transformer(Image.open(IMAGES / DATA["oeuvres"][o]["image"])
                                              .convert("RGB")))[0][0] == o for o in vision.oeuvres]
        print(f"CLIP {nom:<14} top-1 = {sum(bons) / len(bons):.2f}   ({len(bons)} images)")


async def eval_agent():
    from agent import demander, ouvrir_agent
    outils_ok = reponses_ok = 0
    async with ouvrir_agent() as agent:
        debut = time.time()
        for question, attendus, mots in AGENT:
            reponse, outils = await demander(agent, question, verbeux=False)
            o, r = attendus <= set(outils), any(m in normaliser(reponse) for m in mots)
            outils_ok += o
            reponses_ok += r
            print(f"[outil {'OK' if o else 'KO'} | réponse {'OK' if r else 'KO'}] {question}\n"
                  f"    outils : {outils}\n    réponse : {reponse}", flush=True)
        n = len(AGENT)
        print(f"Agent : choix d'outil = {outils_ok}/{n}   réponses correctes = {reponses_ok}/{n}   "
              f"latence moyenne = {(time.time() - debut) / n:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parties = {"retrieval": eval_retrieval, "gcn": eval_gcn, "clip": eval_clip,
               "agent": lambda: asyncio.run(eval_agent())}
    for nom in sys.argv[1:] or parties:
        print(f"\n=== {nom} ===")
        parties[nom]()
