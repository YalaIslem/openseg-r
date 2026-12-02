"""Dégradations d'images pour l'étude de robustesse (phase 5).

Aucune dégradation ne modifie la géométrie : les masques de référence restent valables.
Niveaux : 0 = image intacte ; 1 à 4 = intensité croissante.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

LEVELS = {
    "blur": [0.0025, 0.005, 0.01, 0.02],   # écart-type du flou, en fraction du plus grand côté
    "noise": [0.02, 0.05, 0.10, 0.20],     # écart-type du bruit gaussien additif (échelle 0-1)
    "dark": [0.6, 0.4, 0.25, 0.12],        # facteur multiplicatif de la luminosité
    "bright": [1.5, 2.0, 3.0, 5.0],        # facteur multiplicatif, avec saturation à 1
    "contrast": [0.7, 0.5, 0.3, 0.15],     # facteur appliqué autour de la moyenne de l'image
}


def degrade(image: Image.Image, kind: str, level_index: int, seed: int = 0) -> Image.Image:
    """Renvoie l'image dégradée (même taille, RGB). level_index 0 : image inchangée."""
    if kind != "none" and kind not in LEVELS:
        raise ValueError(f"Dégradation inconnue : {kind!r} (disponibles : {list(LEVELS)})")
    if kind == "none" or level_index == 0:
        return image
    if not 1 <= level_index <= len(LEVELS[kind]):
        raise ValueError(f"Niveau {level_index} hors de 0..{len(LEVELS[kind])}")

    p = LEVELS[kind][level_index - 1]
    img = image.convert("RGB")
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=p * max(img.size)))

    x = np.asarray(img, dtype=np.float32) / 255.0
    if kind == "noise":
        rng = np.random.default_rng(seed)
        x = x + rng.normal(0.0, p, x.shape).astype(np.float32)
    elif kind in ("dark", "bright"):
        x = x * p
    elif kind == "contrast":
        m = float(x.mean())
        x = m + p * (x - m)
    x = np.clip(x, 0.0, 1.0)
    return Image.fromarray((x * 255.0 + 0.5).astype(np.uint8))
