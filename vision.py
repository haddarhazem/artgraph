"""CLIP zero-shot : associe une image à l'œuvre dont la description est la plus proche."""
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from graphrag import DATA, RACINE

MODELE = "openai/clip-vit-base-patch32"
IMAGES = RACINE / "data" / "images"


class Vision:
    def __init__(self):
        self.modele = CLIPModel.from_pretrained(MODELE).eval()
        self.proc = CLIPProcessor.from_pretrained(MODELE)
        # CLIP est entraîné sur des légendes anglaises, d'où le champ « clip » du JSON.
        self.oeuvres = [n for n, o in DATA["oeuvres"].items() if "clip" in o]
        self.legendes = [f"a painting of {DATA['oeuvres'][n]['clip']}" for n in self.oeuvres]

    @torch.no_grad()
    def identifier(self, image, k=3):
        """Renvoie les k œuvres les plus probables : [(nom, probabilité), ...]."""
        if not isinstance(image, Image.Image):
            chemin = Path(image)
            image = Image.open(chemin if chemin.exists() else IMAGES / chemin.name)
        x = self.proc(text=self.legendes, images=image.convert("RGB"),
                      return_tensors="pt", padding=True)
        p = self.modele(**x).logits_per_image[0].softmax(0).topk(k)
        return [(self.oeuvres[i], round(v, 3)) for v, i in zip(p.values.tolist(), p.indices.tolist())]
