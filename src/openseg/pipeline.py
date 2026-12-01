"""Pipeline open-vocabulary : texte -> boîtes (détecteur) -> masques (SAM 2).

Détecteurs gérés, choisis d'après l'identifiant :
  - Grounding DINO : "IDEA-Research/grounding-dino-*"
  - OWLv2          : "google/owlv2-*"
"""
from __future__ import annotations

import inspect

import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2Model,
    Sam2Processor,
)


def normalize_prompt(text: str) -> str:
    """Grounding DINO attend du texte en minuscules, avec un point final."""
    text = text.strip().lower()
    if not text.endswith("."):
        text += "."
    return text


class OpenVocabSegmenter:
    def __init__(
        self,
        detector_id: str = "IDEA-Research/grounding-dino-tiny",
        sam_id: str = "facebook/sam2.1-hiera-small",
        device: str | None = None,
        owl_square: bool = True,
        owl_nms_iou: float = 0.5,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.detector_id = detector_id
        self.is_owl = "owlv2" in detector_id.lower()
        # OWLv2 seulement.
        # owl_square=True  : boîtes exprimées dans l'image carrée remplie (padded).
        # owl_square=False : boîtes exprimées dans l'image d'origine.
        # La bonne valeur est déterminée par le contrôle de l'étape 3.
        self.owl_square = owl_square
        self.owl_nms_iou = owl_nms_iou

        if self.is_owl:
            from transformers import Owlv2ForObjectDetection, Owlv2Processor

            self.det_processor = Owlv2Processor.from_pretrained(detector_id)
            self.detector = (
                Owlv2ForObjectDetection.from_pretrained(detector_id).to(self.device).eval()
            )
        else:
            self.det_processor = AutoProcessor.from_pretrained(detector_id)
            self.detector = (
                AutoModelForZeroShotObjectDetection.from_pretrained(detector_id)
                .to(self.device)
                .eval()
            )
            # Le nom du seuil de boîte dépend de la version de transformers
            params = inspect.signature(
                self.det_processor.post_process_grounded_object_detection
            ).parameters
            self._box_key = "threshold" if "threshold" in params else "box_threshold"
            self._has_text_threshold = "text_threshold" in params

        self.sam_processor = Sam2Processor.from_pretrained(sam_id)
        self.sam = Sam2Model.from_pretrained(sam_id).to(self.device).eval()

    @torch.no_grad()
    def detect(self, image: Image.Image, text: str,
               box_threshold: float = 0.3, text_threshold: float = 0.3):
        """Renvoie boîtes (N,4) [x0,y0,x1,y1], scores (N,), labels (liste de str)."""
        if self.is_owl:
            return self._detect_owl(image, text, box_threshold)
        return self._detect_dino(image, text, box_threshold, text_threshold)

    @torch.no_grad()
    def _detect_dino(self, image, text, box_threshold, text_threshold):
        inputs = self.det_processor(
            images=image, text=normalize_prompt(text), return_tensors="pt"
        ).to(self.device)
        outputs = self.detector(**inputs)

        kwargs = {"target_sizes": [image.size[::-1]], self._box_key: box_threshold}
        if self._has_text_threshold:
            kwargs["text_threshold"] = text_threshold

        res = self.det_processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, **kwargs
        )[0]
        boxes = res["boxes"].cpu().numpy()
        scores = res["scores"].cpu().numpy()
        labels = list(res["text_labels"])
        return boxes, scores, labels

    @torch.no_grad()
    def _detect_owl(self, image, text, box_threshold):
        query = text.strip().lower().rstrip(".")  # OWLv2 : pas de point final
        inputs = self.det_processor(
            text=[[query]], images=image, return_tensors="pt"
        ).to(self.device)
        outputs = self.detector(**inputs)

        w, h = image.size
        side = max(w, h)
        sx, sy = (side, side) if self.owl_square else (w, h)

        # Post-traitement écrit ici : l'API du processeur a changé selon les versions.
        # Une boîte et un score par zone de l'image ; une seule requête de texte.
        logits = outputs.logits[0]                              # (n_zones, n_requêtes)
        scores = torch.sigmoid(logits.max(dim=-1).values)       # (n_zones,)
        cx, cy, bw, bh = outputs.pred_boxes[0].unbind(-1)       # centre + taille, dans [0, 1]
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1)
        boxes = boxes * torch.tensor([sx, sy, sx, sy], dtype=boxes.dtype, device=boxes.device)

        keep = scores >= box_threshold
        boxes, scores = boxes[keep], scores[keep]

        # Le remplissage carré peut déborder de l'image : on rogne, puis on écarte
        # les boîtes dégénérées (SAM 2 n'en veut pas).
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
        ok = ((boxes[:, 2] - boxes[:, 0]) >= 1) & ((boxes[:, 3] - boxes[:, 1]) >= 1)
        boxes, scores = boxes[ok], scores[ok]

        # Suppression des doublons (une boîte par zone d'image => beaucoup de quasi-doublons)
        if len(boxes):
            keep = nms(boxes, scores, self.owl_nms_iou)
            boxes, scores = boxes[keep], scores[keep]

        boxes = boxes.float().cpu().numpy().astype(float).reshape(-1, 4)
        scores = scores.float().cpu().numpy().astype(float)
        return boxes, scores, [query] * len(boxes)

    @torch.no_grad()
    def segment_boxes(self, image: Image.Image, boxes: np.ndarray) -> np.ndarray:
        """SAM 2 : renvoie des masques booléens de forme (N, H, W)."""
        w, h = image.size
        if len(boxes) == 0:
            return np.zeros((0, h, w), dtype=bool)

        inputs = self.sam_processor(
            images=image, input_boxes=[boxes.tolist()], return_tensors="pt"
        ).to(self.device)
        outputs = self.sam(**inputs, multimask_output=False)
        masks = self.sam_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )[0]
        masks = masks[:, 0] if masks.ndim == 4 else masks
        if masks.dtype != torch.bool:
            masks = masks > 0
        return masks.numpy()

    def __call__(self, image: Image.Image, text: str,
                 box_threshold: float = 0.3, text_threshold: float = 0.3) -> dict:
        image = image.convert("RGB")
        boxes, scores, labels = self.detect(image, text, box_threshold, text_threshold)
        masks = self.segment_boxes(image, boxes)
        return {"boxes": boxes, "scores": scores, "labels": labels, "masks": masks}
