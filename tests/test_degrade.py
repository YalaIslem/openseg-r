"""Tests des dégradations d'images."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from openseg.degrade import LEVELS, degrade  # noqa: E402

KINDS = tuple(LEVELS)


def random_image(w=300, h=200, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def gray_image(value=128, w=300, h=200):
    return Image.fromarray(np.full((h, w, 3), value, dtype=np.uint8))


def arr(img):
    return np.asarray(img, dtype=float) / 255.0


def test_level_zero_is_identity():
    img = random_image()
    for kind in KINDS + ("none",):
        assert np.array_equal(np.asarray(degrade(img, kind, 0, seed=1)), np.asarray(img))


def test_size_and_mode_preserved():
    img = random_image(w=321, h=187)
    for kind in KINDS:
        for lvl in range(1, 5):
            out = degrade(img, kind, lvl, seed=1)
            assert out.size == img.size and out.mode == "RGB"


def test_dark_decreases_mean_monotonically():
    img = random_image()
    means = [arr(degrade(img, "dark", lvl)).mean() for lvl in range(5)]
    assert all(a > b for a, b in zip(means, means[1:]))


def test_bright_increases_mean_monotonically():
    img = random_image()
    means = [arr(degrade(img, "bright", lvl)).mean() for lvl in range(5)]
    assert all(a < b for a, b in zip(means, means[1:]))


def test_contrast_decreases_std_monotonically():
    img = random_image()
    stds = [arr(degrade(img, "contrast", lvl)).std() for lvl in range(5)]
    assert all(a > b for a, b in zip(stds, stds[1:]))


def test_blur_removes_high_frequencies():
    img = random_image()
    grads = [np.abs(np.diff(arr(degrade(img, "blur", lvl)), axis=1)).mean() for lvl in range(5)]
    assert all(a > b for a, b in zip(grads, grads[1:]))


def test_noise_level_matches_parameter():
    img = gray_image(128)
    for lvl in (1, 2):
        sigma = LEVELS["noise"][lvl - 1]
        diff = arr(degrade(img, "noise", lvl, seed=3)) - arr(img)
        assert abs(diff.std() - sigma) < 0.1 * sigma


def test_noise_is_deterministic_per_seed():
    img = random_image()
    a = np.asarray(degrade(img, "noise", 2, seed=5))
    b = np.asarray(degrade(img, "noise", 2, seed=5))
    c = np.asarray(degrade(img, "noise", 2, seed=6))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_unknown_kind_raises():
    try:
        degrade(random_image(), "inconnu", 1)
    except ValueError:
        return
    raise AssertionError("une dégradation inconnue aurait dû lever ValueError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("OK  ", name)
