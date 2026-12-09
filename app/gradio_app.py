"""Démo interactive OpenSeg-R : image + texte -> boîtes (Grounding DINO) -> masques (SAM 2.1).

Modèles : ceux de configs/final_config.json. Le texte est libre ; les seuils sont réglables.
Différences avec l'évaluation (limites de la démo) : l'image est réduite à 2000 pixels de grand côté et
au plus 50 boîtes (les mieux notées) sont envoyées à SAM 2. L'évaluation de référence utilise la résolution d'origine.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from openseg.render import overlay_image  # noqa: E402

CFG = json.loads((ROOT / "configs" / "final_config.json").read_text(encoding="utf-8"))
MAX_SIDE, MAX_BOXES = 2000, 50
_seg = None


def get_segmenter():
    """Charge les modèles une seule fois."""
    global _seg
    if _seg is None:
        from openseg.pipeline import OpenVocabSegmenter
        _seg = OpenVocabSegmenter(detector_id=CFG["detector"], sam_id=CFG["sam"])
    return _seg


def run(image, text, box_thr, text_thr):
    if image is None:
        return None, "Charge d'abord une image."
    if not text or not text.strip():
        return image, "Écris un texte (en anglais), par exemple `plastic bottle`."
    try:
        import torch
        img = image.convert("RGB")
        W0, H0 = img.size
        if max(img.size) > MAX_SIDE:
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        W, H = img.size

        seg = get_segmenter()
        t0 = time.perf_counter()
        boxes, scores, _ = seg.detect(img, text, float(box_thr), float(text_thr))
        n_found = len(boxes)
        order = np.argsort(-scores)[:MAX_BOXES]
        boxes, scores = boxes[order], scores[order]
        t1 = time.perf_counter()
        masks = seg.segment_boxes(img, boxes)
        t2 = time.perf_counter()
        torch.cuda.empty_cache()

        out = overlay_image(img, boxes, scores, masks)
        lines = [
            "**Paramètres utilisés**",
            "",
            f"- Détecteur : `{CFG['detector']}` ; segmentation : `{CFG['sam']}`",
            f"- Texte : `{text.strip()}` ; seuil de boîte : {float(box_thr):.2f} ; seuil de texte : {float(text_thr):.2f}",
            f"- Image : {W0}x{H0}" + (f" (réduite à {W}x{H} pour la démo)" if (W, H) != (W0, H0) else " (taille d'origine)"),
            f"- Temps : détecteur {t1 - t0:.2f} s, SAM 2 {t2 - t1:.2f} s",
            "",
            f"**{n_found} détection(s)**" + (f", {MAX_BOXES} gardées (les mieux notées)" if n_found > MAX_BOXES else ""),
        ]
        if n_found == 0:
            lines.append("\nAucune boîte au-dessus du seuil : baisse le seuil ou reformule le texte.")
        else:
            lines += ["", "| # | score | boîte (x0, y0, x1, y1) | surface (% de l'image) |", "|---|---|---|---|"]
            for i, (b, s) in enumerate(zip(boxes, scores), 1):
                area = 100 * (b[2] - b[0]) * (b[3] - b[1]) / (W * H)
                lines.append(f"| {i} | {s:.2f} | {b[0]:.0f}, {b[1]:.0f}, {b[2]:.0f}, {b[3]:.0f} | {area:.2f} |")
                lines += ["", "*Un score n'est pas une probabilité : un texte sans rapport peut obtenir une détection si le seuil est bas, "
                      "et l'évaluation a montré des faux positifs à score élevé (0,73 pour un gobelet pris pour un sac).*"]
        return out, "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        return image, f"**Erreur** : `{type(e).__name__}: {e}`"


def build_demo():
    import gradio as gr
    with gr.Blocks(title="OpenSeg-R") as demo:
        gr.Markdown("# OpenSeg-R : segmentation de déchets par texte\n"
                    "Un détecteur trouve des objets à partir d'un texte, puis SAM 2 découpe leur contour. "
                    "Aucun entraînement : modèles pré-entraînés. Écris le texte en anglais.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Image")
                txt = gr.Textbox(label="Texte (en anglais)", value="plastic bottle")
                thr = gr.Slider(0.05, 0.6, value=CFG["box_threshold"], step=0.05, label="Seuil de boîte")
                tthr = gr.Slider(0.05, 0.6, value=CFG["text_threshold"], step=0.05, label="Seuil de texte")
                btn = gr.Button("Segmenter")
            with gr.Column():
                out = gr.Image(type="pil", label="Résultat")
                info = gr.Markdown()
        btn.click(run, inputs=[inp, txt, thr, tthr], outputs=[out, info])
    return demo


if __name__ == "__main__":
    build_demo().launch()
