"""Analyse d'erreurs (phase 6) : configuration finale gelée, aucun réglage modifié (descriptif).

Écrit, dans --outdir, pour le sous-ensemble choisi :
  <sub>_pairs.csv   une ligne par paire (pour contrôler la reproduction des résultats)
  <sub>_objects.csv une ligne par objet de référence : OK, ou classe A/B/C/D
  <sub>_fps.csv     une ligne par faux positif : classe F1/F2/F3 (+ catégorie de l'objet recouvert)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from openseg.errors import box_overlaps, classify_fp, classify_miss  # noqa: E402
from openseg.metrics import evaluate_pair, mask_iou, match_instances  # noqa: E402

PAIR_F = ["subset", "group", "image_id", "file_name", "prompt", "box_threshold",
          "n_gt", "n_pred", "tp", "fp", "fn", "union_iou"]
OBJ_F = ["subset", "group", "image_id", "file_name", "obj_index", "area_frac", "status",
         "best_box_iou", "best_mask_iou"]
FP_F = ["subset", "group", "image_id", "file_name", "pred_index", "score", "area_frac",
        "fp_class", "detail"]


def mask_boxes(masks: np.ndarray) -> np.ndarray:
    """Une boîte [x0,y0,x1,y1] par masque (les masques de référence ne sont jamais vides)."""
    out = []
    for m in masks:
        ys, xs = np.where(m)
        out.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return np.array(out, float).reshape(-1, 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="configs/split_v1.json")
    ap.add_argument("--categories", default="configs/categories.json")
    ap.add_argument("--config", default="configs/final_config.json")
    ap.add_argument("--subset", choices=["dev", "test"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    import torch
    if not torch.cuda.is_available():
        sys.exit("Pas de GPU : l'analyse n'est pas lancée sur CPU.")
    from openseg.data import TacoSubset, ann_to_mask
    from openseg.pipeline import OpenVocabSegmenter

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    by_group_thr = cfg.get("threshold_by_group", {})
    groups_cfg = json.loads(Path(args.categories).read_text(encoding="utf-8"))["groups"]
    group_cats = {g: set(spec["taco_categories"]) for g, spec in groups_cfg.items()}

    coco = json.loads((Path(args.root) / "annotations.json").read_text())
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_image = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_image[a["image_id"]].append(a)

    ds = TacoSubset(args.root, args.split, args.categories, args.subset)
    idx = list(range(len(ds)))
    if args.limit:
        step = max(1, len(ds) // args.limit)
        idx = idx[::step][: args.limit]
    seg = OpenVocabSegmenter(detector_id=cfg["detector"], sam_id=cfg["sam"])

    pairs, objs, fps, errors = [], [], [], []
    for n, i in enumerate(idx, 1):
        row = ds.items[i]
        try:
            s = ds[i]
            image, gt, group = s["image"], s["gt_masks"], s["group"]
            W, H = image.size
            thr = by_group_thr.get(group, cfg["box_threshold"])
            boxes, scores, _ = seg.detect(image, s["prompt"], thr, cfg["text_threshold"])
            boxes_low, _, _ = seg.detect(image, s["prompt"], 0.05, cfg["text_threshold"])
            masks = seg.segment_boxes(image, boxes)
            res = evaluate_pair(masks, gt)
            matches = match_instances(masks, gt, 0.5)
            matched_gt = {j for _, j, _ in matches}
            matched_pred = {p for p, _, _ in matches}
            base = {"subset": args.subset, "group": group, "image_id": s["image_id"], "file_name": s["file_name"]}
            pairs.append({**base, "prompt": s["prompt"], "box_threshold": thr, "n_gt": res["n_gt"],
                          "n_pred": res["n_pred"], "tp": res["tp"], "fp": res["fp"], "fn": res["fn"],
                          "union_iou": f"{res['union_iou']:.6f}"})

            gtb = mask_boxes(gt)
            iou_boxes = box_overlaps(boxes, gtb)[0] if len(boxes) else np.zeros((0, len(gtb)))
            for j in range(len(gt)):
                status = "OK" if j in matched_gt else classify_miss(gtb[j], boxes, boxes_low)
                bw, bh = gtb[j, 2] - gtb[j, 0], gtb[j, 3] - gtb[j, 1]
                objs.append({**base, "obj_index": j, "area_frac": f"{bw * bh / (W * H):.6f}", "status": status,
                             "best_box_iou": f"{iou_boxes[:, j].max() if len(boxes) else 0.0:.4f}",
                             "best_mask_iou": f"{max((mask_iou(m, gt[j]) for m in masks), default=0.0):.4f}"})

            unmatched = [p for p in range(len(masks)) if p not in matched_pred]
            if unmatched:
                others = {}
                for a in anns_by_image[s["image_id"]]:
                    name = cat_name[a["category_id"]]
                    if name in group_cats[group]:
                        continue
                    m = ann_to_mask(a, H, W)
                    others[name] = others[name] | m if name in others else m
                for p in unmatched:
                    cls, detail = classify_fp(masks[p], gt, others)
                    bw, bh = boxes[p, 2] - boxes[p, 0], boxes[p, 3] - boxes[p, 1]
                    fps.append({**base, "pred_index": p, "score": f"{scores[p]:.4f}",
                                "area_frac": f"{bw * bh / (W * H):.6f}", "fp_class": cls, "detail": detail})
        except Exception as e:  # noqa: BLE001
            errors.append({"file_name": row["file_name"], "group": row["group"],
                           "error": f"{type(e).__name__}: {e}"})
            torch.cuda.empty_cache()
        if n % 20 == 0 or n == len(idx):
            print(f"{n}/{len(idx)} paires traitées ({len(errors)} erreur(s))", flush=True)

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for name, fields, data in (("pairs", PAIR_F, pairs), ("objects", OBJ_F, objs), ("fps", FP_F, fps)):
        with open(out / f"{args.subset}_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    if errors:
        (out / f"{args.subset}_errors.json").write_text(json.dumps(errors, indent=1, ensure_ascii=False))
        print("Paires en erreur (exclues) :", errors[:5])
    print(f"{len(pairs)} paires, {len(objs)} objets, {len(fps)} faux positifs -> {out}")


if __name__ == "__main__":
    main()
