"""Tests de la taxonomie des erreurs sur des cas dont la réponse est connue."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from openseg.errors import box_overlaps, classify_fp, classify_miss  # noqa: E402

GT = [10, 10, 50, 50]


def mask(r0, r1, c0, c1, h=100, w=100):
    m = np.zeros((h, w), dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


def test_box_overlaps_known_values():
    iou, cov = box_overlaps([[0, 0, 10, 10]], [[0, 0, 10, 20]])
    assert abs(iou[0, 0] - 0.5) < 1e-6 and abs(cov[0, 0] - 0.5) < 1e-6


def test_miss_a_good_box():
    assert classify_miss(GT, [[10, 10, 50, 50]], []) == "A"
    assert classify_miss(GT, [[12, 12, 52, 52]], []) == "A"


def test_miss_b_box_too_large():
    assert classify_miss(GT, [[0, 0, 200, 200]], []) == "B"


def test_miss_c_only_below_threshold():
    assert classify_miss(GT, [], [[12, 12, 52, 52]]) == "C"
    assert classify_miss(GT, [[300, 300, 340, 340]], [[12, 12, 52, 52]]) == "C"


def test_miss_d_never_found():
    assert classify_miss(GT, [], []) == "D"
    assert classify_miss(GT, [[40, 40, 90, 90]], [[300, 300, 340, 340]]) == "D"


def test_miss_order_a_before_c():
    assert classify_miss(GT, [[10, 10, 50, 50]], [[10, 10, 50, 50]]) == "A"


def test_fp_same_group():
    cls, _ = classify_fp(mask(0, 10, 0, 10), np.stack([mask(0, 10, 0, 6)]), {})
    assert cls == "F2"


def test_fp_other_category():
    cls, name = classify_fp(mask(0, 10, 0, 10), np.zeros((0, 100, 100), bool), {"Plastic film": mask(0, 10, 0, 8)})
    assert (cls, name) == ("F1", "Plastic film")


def test_fp_background_and_empty():
    none = np.zeros((0, 100, 100), bool)
    assert classify_fp(mask(50, 60, 50, 60), none, {"Plastic film": mask(0, 10, 0, 10)})[0] == "F3"
    assert classify_fp(np.zeros((100, 100), bool), none, {})[0] == "F3"


def test_fp_same_group_takes_priority():
    cls, _ = classify_fp(mask(0, 10, 0, 10), np.stack([mask(0, 10, 0, 10)]), {"Plastic film": mask(0, 10, 0, 10)})
    assert cls == "F2"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("OK  ", name)
