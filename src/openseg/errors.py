"""Taxonomie des erreurs (phase 6). Fonctions pures (numpy), testées dans tests/test_errors.py.

Objet de référence non apparié : A boîte juste mais masque raté ; B boîte trop large ;
C trouvé seulement sous le seuil ; D jamais trouvé.
Faux positif : F2 sur un objet du même groupe ; F1 sur un objet d'une autre catégorie annotée ; F3 sinon.
"""
from __future__ import annotations

import numpy as np


def box_overlaps(a, b):
    """Boîtes [x0,y0,x1,y1]. Renvoie (iou, cov_b) de forme (len(a), len(b)) :
    iou = IoU de boîte ; cov_b = surface d'intersection / surface de la boîte b."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    iou = inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)
    cov_b = inter / (area_b[None, :] + 1e-9)
    return iou, cov_b


def classify_miss(gt_box, boxes, boxes_low, iou_thr: float = 0.5, cover_thr: float = 0.8) -> str:
    """Classe un objet de référence NON apparié (règles évaluées dans l'ordre A, B, C, D).
    boxes : boîtes au seuil de la configuration ; boxes_low : boîtes à 0,05."""
    g = np.asarray(gt_box, float).reshape(1, 4)
    if len(boxes):
        iou, cov = box_overlaps(boxes, g)
        if (iou[:, 0] >= iou_thr).any():
            return "A"
        if (cov[:, 0] >= cover_thr).any():
            return "B"
    if len(boxes_low):
        iou, _ = box_overlaps(boxes_low, g)
        if (iou[:, 0] >= iou_thr).any():
            return "C"
    return "D"


def classify_fp(pred_mask, same_group_masks, other_masks_by_name, overlap_thr: float = 0.5):
    """Classe un faux positif. pred_mask (H,W) bool ; same_group_masks (n,H,W) bool ;
    other_masks_by_name {catégorie: masque (H,W) bool}. Renvoie (classe, détail)."""
    area = int(np.count_nonzero(pred_mask))
    if area == 0:
        return "F3", ""
    ov_same = max((np.count_nonzero(pred_mask & m) / area for m in same_group_masks), default=0.0)
    if ov_same >= overlap_thr:
        return "F2", ""
    best_name, best = "", 0.0
    for name, m in other_masks_by_name.items():
        ov = np.count_nonzero(pred_mask & m) / area
        if ov > best:
            best_name, best = name, ov
    if best >= overlap_thr:
        return "F1", best_name
    return "F3", ""
