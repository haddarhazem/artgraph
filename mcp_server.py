"""Serveur MCP (stdio) : expose CLIP, GraphRAG et le GCN comme outils standardisés."""
import difflib
from functools import lru_cache

from mcp.server.fastmcp import FastMCP

from gcn import ClassifieurMouvement
from graphrag import DATA, GraphRAG
from vision import Vision

mcp = FastMCP("artgraph", log_level="WARNING")

# Les modèles sont chargés au premier appel, puis gardés en mémoire.
moteur = lru_cache(GraphRAG)
vision = lru_cache(Vision)


@lru_cache
def classifieur():
    return ClassifieurMouvement(moteur().g, moteur().encodeur)


@mcp.tool()
def identifier_image(chemin: str) -> str:
    """Reconnaît le tableau présent dans un fichier image. À utiliser si la question cite un fichier image."""
    try:
        resultats = vision().identifier(chemin)
    except OSError:
        return f"Image introuvable ou illisible : {chemin}"
    nom, p = resultats[0]
    return f"Œuvre reconnue : {nom} (probabilité {p}). {DATA['oeuvres'][nom]['artiste']}, {DATA['oeuvres'][nom]['musee']}."


@mcp.tool()
def rechercher(question: str) -> str:
    """Cherche des faits sur les œuvres, artistes, musées, mouvements et influences."""
    return moteur().contexte(question)


@mcp.tool()
def oeuvres_similaires(oeuvre: str) -> str:
    """Recommande des œuvres similaires à une œuvre donnée et prédit son mouvement artistique."""
    c = classifieur()
    proche = difflib.get_close_matches(oeuvre, c.oeuvres, n=1, cutoff=0.5)
    if not proche:
        return f"Œuvre inconnue : {oeuvre}. Œuvres disponibles : {', '.join(c.oeuvres)}"
    r = c.analyser(proche[0])
    return (f"Œuvres similaires à {r['oeuvre']} : {', '.join(r['oeuvres_similaires'])}. "
            f"Mouvement prédit : {r['mouvement_predit']} (confiance {r['confiance']}).")


if __name__ == "__main__":
    mcp.run()
