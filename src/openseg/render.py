"""Rendu d'une détection et d'une segmentation sur une image (démo). Pur numpy et Pillow : testé sans GPU."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
           (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60)]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)   # Pillow récent
    except TypeError:
        return ImageFont.load_default()


def overlay_image(image: Image.Image, boxes, scores, masks, alpha: float = 0.45) -> Image.Image:
    """Image + masques colorés (transparence alpha) + boîtes numérotées avec leur score.
    boxes : (N,4) [x0,y0,x1,y1] ; scores : (N,) ; masks : (N,H,W) booléens."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    out = base.copy()
    for i, m in enumerate(masks):
        color = np.array(PALETTE[i % len(PALETTE)], dtype=np.float32)
        out[m] = (1.0 - alpha) * out[m] + alpha * color
    img = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    width = max(2, round(max(img.size) / 400))
    font = _font(max(12, max(img.size) // 60))
    for i, (b, s) in enumerate(zip(boxes, scores)):
        color = tuple(PALETTE[i % len(PALETTE)])
        x0, y0, x1, y1 = [float(v) for v in b]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=width)
        draw.text((x0 + width + 1, y0 + width + 1), f"{i + 1} : {float(s):.2f}",
                  fill=(255, 255, 255), font=font, stroke_width=1, stroke_fill=(0, 0, 0))
    return img
