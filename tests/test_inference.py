from pathlib import Path

import cv2
import numpy as np
import pytest

from crack_detector.inference import PATCH, CrackDetector, ImageResult, draw, enlarge_if_small, patch_origins

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="session")
def detector():
    return CrackDetector(device="cpu")


def wall(names, columns):
    """Tile sample patches into one larger photo."""
    tiles = [cv2.imread(str(SAMPLES / f"{name}.png")) for name in names]
    return np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])


@pytest.mark.parametrize("path", sorted(SAMPLES.glob("*.png")), ids=lambda p: p.stem)
def test_published_weights_classify_the_samples(detector, path):
    assert detector.detect_file(path).is_cracked == path.stem.startswith("cracked")


def test_cracked_patches_are_located(detector):
    photo = wall(["intact_1", "cracked_1", "intact_2", "cracked_2", "intact_3", "cracked_3"], columns=3)
    result = detector.detect(photo)
    assert result.cracked_boxes == [(PATCH, 0), (0, PATCH), (2 * PATCH, PATCH)]


@pytest.mark.parametrize("length", [224, 225, 447, 448, 449, 1000, 4800])
def test_patches_cover_the_whole_length_without_overhang(length):
    starts = patch_origins(length)
    covered = np.zeros(length, dtype=bool)
    for start in starts:
        assert 0 <= start <= length - PATCH
        covered[start : start + PATCH] = True
    assert covered.all()


def test_small_images_are_enlarged_to_one_patch():
    assert min(enlarge_if_small(np.zeros((50, 120, 3), np.uint8)).shape[:2]) == PATCH
    big = np.zeros((300, 400, 3), np.uint8)
    assert enlarge_if_small(big) is big


@pytest.mark.parametrize(
    ("patches", "cracked", "expected"),
    [(330, 3, False), (330, 4, True), (6, 1, False), (6, 2, True), (1, 1, True), (1, 0, False)],
)
def test_verdict_rule(patches, cracked, expected):
    scores = [0.9] * cracked + [0.1] * (patches - cracked)
    result = ImageResult(np.zeros((1, 1, 3)), [(0, 0)] * patches, scores, threshold=0.5, min_patches=4)
    assert result.is_cracked is expected


def test_drawing_leaves_the_input_untouched(detector):
    photo = wall(["cracked_1", "intact_1"], columns=2)
    before = photo.copy()
    result = detector.detect(photo)
    assert not np.array_equal(draw(photo, result), photo)
    assert np.array_equal(photo, before)
