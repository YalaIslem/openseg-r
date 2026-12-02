"""Étude de robustesse (phase 5) : configuration finale gelée, dev uniquement, images dégradées.

Pour chaque dégradation et chaque niveau, l'image est dégradée puis passée au pipeline ;
les masques de référence ne changent pas. Le niveau 0 (image intacte) est recalculé dans
la même exécution. Reprise possible : les lignes déjà écrites sont sautées. Une paire en
erreur est consignée dans <out>.errors.json et exclue du CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from openseg.degrade import LEVELS, degrade  # noqa: E402
from openseg.metrics import evaluate_pair  # noqa: E402

FIELDS = ["degradation", "level", "param", "group", "image_id", "file_name",
          "n_gt", "n_pred", "tp", "fp", "fn", "union_iou"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dossier contenant annotations.json et les images")
    ap.add_argument("--split", default="configs/split_v1.json")
    ap.add_argument("--categories", default="configs/categories.json")
    ap.add_argument("--config", default="configs/final_config.json")
    ap.add_argument("--kinds", default=",".join(LEVELS))
    ap.add_argument("--limit", type=int, default=0, help="n paires espacées (test rapide)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    kinds = [k for k in args.kinds.split(",") if k]
    for k in kinds:
        if k not in LEVELS:
            sys.exit(f"Dégradation inconnue : {k!r}")

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    by_group = cfg.get("threshold_by_group", {})
    run_cfg = {"config": cfg, "levels": {k: LEVELS[k] for k in kinds}, "limit": args.limit}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg_path = out.with_suffix(".config.json")
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != run_cfg:
        sys.exit(f"Configuration différente de celle de {out.name} : utilise un autre --out.")
    cfg_path.write_text(json.dumps(run_cfg, indent=1))

    import torch  # importé ici pour que les erreurs d'arguments restent rapides
    if not torch.cuda.is_available():
        sys.exit("Pas de GPU : l'étude n'est pas lancée sur CPU.")
    from openseg.data import TacoSubset
    from openseg.pipeline import OpenVocabSegmenter

    ds = TacoSubset(args.root, args.split, args.categories, "dev")   # dev uniquement
    idx = list(range(len(ds)))
    if args.limit:
        step = max(1, len(ds) // args.limit)
        idx = idx[::step][: args.limit]

    done = set()
    if out.exists() and out.stat().st_size > 0:
        with open(out, newline="", encoding="utf-8") as f:
            done = {(r["degradation"], int(r["level"]), int(r["image_id"]), r["group"])
                    for r in csv.DictReader(f)}
        print(f"Reprise : {len(done)} lignes déjà écrites", flush=True)
    new_file = not out.exists() or out.stat().st_size == 0

    seg = OpenVocabSegmenter(detector_id=cfg["detector"], sam_id=cfg["sam"])
    jobs = [("none", 0)] + [(k, lvl) for k in kinds for lvl in range(1, 5)]
    errors = []

    with open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for kind, level in jobs:
            todo = [i for i in idx
                    if (kind, level, ds.items[i]["image_id"], ds.items[i]["group"]) not in done]
            if not todo:
                print(f"{kind:9s} niveau {level} : déjà fait", flush=True)
                continue
            ious = {}
            for i in todo:
                row = ds.items[i]
                try:
                    s = ds[i]
                    seed = zlib.crc32(f"{s['image_id']}-{kind}-{level}".encode())
                    img = degrade(s["image"], kind, level, seed)
                    thr = by_group.get(s["group"], cfg["box_threshold"])
                    boxes, _, _ = seg.detect(img, s["prompt"], thr, cfg["text_threshold"])
                    masks = seg.segment_boxes(img, boxes)
                    gt = s["gt_masks"]
                    if masks.shape[1:] != gt.shape[1:]:
                        raise ValueError(f"forme des masques {masks.shape[1:]} != référence {gt.shape[1:]}")
                    res = evaluate_pair(masks, gt)
                    w.writerow({
                        "degradation": kind, "level": level,
                        "param": LEVELS[kind][level - 1] if level else 0,
                        "group": s["group"], "image_id": s["image_id"], "file_name": s["file_name"],
                        "n_gt": res["n_gt"], "n_pred": res["n_pred"],
                        "tp": res["tp"], "fp": res["fp"], "fn": res["fn"],
                        "union_iou": f"{res['union_iou']:.6f}",
                    })
                    fh.flush()
                    ious.setdefault(s["group"], []).append(res["union_iou"])
                except Exception as e:  # noqa: BLE001
                    errors.append({"image_id": row["image_id"], "file_name": row["file_name"],
                                   "group": row["group"], "degradation": kind, "level": level,
                                   "error": f"{type(e).__name__}: {e}"})
                    torch.cuda.empty_cache()
            macro = np.mean([np.mean(v) for v in ious.values()]) if ious else float("nan")
            print(f"{kind:9s} niveau {level} : {len(todo)} paires traitées, "
                  f"macro de ces paires {macro:.3f}, erreurs cumulées {len(errors)}", flush=True)

    if errors:
        out.with_suffix(".errors.json").write_text(json.dumps(errors, indent=1, ensure_ascii=False))
        print("\nPaires en erreur (exclues du CSV) :")
        for e in errors[:10]:
            print("  ", e["file_name"], e["group"], e["degradation"], e["level"], "->", e["error"])


if __name__ == "__main__":
    main()
