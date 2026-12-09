"""Tests du rendu des résultats (démo)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from openseg.render import PALETTE, overlay_image  # noqa: E402


def gray(value=100, w=100, h=80):
    return Image.fromarray(np.full((h, w, 3), value, dtype=np.uint8))


def test_no_detection_returns_same_image():
    img = gray()
    out = overlay_image(img, [], [], np.zeros((0, 80, 100), dtype=bool))
    assert out.size == img.size and out.mode == "RGB"
    assert np.array_equal(np.asarray(out), np.asarray(img))


def test_mask_blend_value_and_untouched_outside():
    img = gray(100)
    m = np.zeros((1, 80, 100), dtype=bool)
    m[0, 10:30, 10:30] = True
    out = np.asarray(overlay_image(img, [], [], m, alpha=0.5)).astype(int)
    expected = [round(0.5 * 100 + 0.5 * c) for c in PALETTE[0]]
    assert all(abs(out[20, 20, k] - expected[k]) <= 1 for k in range(3))
    assert np.all(out[50:, 50:] == 100)


def test_mask_outline_is_white():
    img = gray(100)
    m = np.zeros((1, 80, 100), dtype=bool)
    m[0, 10:30, 10:30] = True
    out = np.asarray(overlay_image(img, [], [], m, alpha=0.5)).astype(int)
    assert tuple(out[10, 20]) == (255, 255, 255)
    assert np.all(out[5, 5] == 100)


def test_box_outline_uses_palette_color():
    img = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))
    out = np.asarray(overlay_image(img, [[10, 10, 50, 50]], [0.5], np.zeros((1, 100, 100), dtype=bool)))
    assert tuple(out[30, 10]) == PALETTE[0]


def test_two_masks_get_different_colors():
    img = gray(100)
    m = np.zeros((2, 80, 100), dtype=bool)
    m[0, 0:10, 0:10] = True
    m[1, 40:50, 40:50] = True
    out = np.asarray(overlay_image(img, [], [], m, alpha=0.5)).astype(int)
    assert not np.array_equal(out[5, 5], out[45, 45])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("OK  ", name)
