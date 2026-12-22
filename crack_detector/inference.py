"""Split a photo or video frame into patches, classify each one, and combine the results."""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import CLASSES, DEFAULT_WEIGHTS, load_model

PATCH = 224
MEAN = (0.485, 0.456, 0.406)  # ImageNet statistics, as used in training
STD = (0.229, 0.224, 0.225)
POSITIVE = CLASSES.index("Positive")
RED = (0, 0, 220)  # BGR


@dataclass
class ImageResult:
    """What the detector found in one image."""

    image: np.ndarray  # the BGR image that was analysed
    boxes: list[tuple[int, int]]  # top-left corner of every patch
    scores: list[float]  # crack probability of every patch
    threshold: float
    min_patches: int

    @property
    def cracked_boxes(self) -> list[tuple[int, int]]:
        return [box for box, score in zip(self.boxes, self.scores, strict=True) if score >= self.threshold]

    @property
    def is_cracked(self) -> bool:
        # `min_patches` suits large photos. Small ones have few patches, so a quarter of them is enough.
        return len(self.cracked_boxes) >= min(self.min_patches, math.ceil(len(self.boxes) / 4))

    def summary(self) -> str:
        verdict = "Cracked" if self.is_cracked else "Not cracked"
        return f"{verdict} ({len(self.cracked_boxes)} of {len(self.boxes)} patches show a crack)"


def enlarge_if_small(image: np.ndarray) -> np.ndarray:
    """Scale an image up so its shorter side holds at least one patch."""
    height, width = image.shape[:2]
    scale = PATCH / min(height, width)
    if scale <= 1:
        return image
    size = (max(PATCH, round(width * scale)), max(PATCH, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)


def patch_origins(length: int) -> list[int]:
    """Start positions that cover `length` pixels. The last patch overlaps rather than overhangs."""
    starts = list(range(0, max(length - PATCH, 0) + 1, PATCH))
    if starts[-1] + PATCH < length:
        starts.append(length - PATCH)
    return starts


def draw(image: np.ndarray, result: ImageResult) -> np.ndarray:
    """Return a copy of `image` with cracked patches tinted red and the verdict in the corner."""
    overlay = image.copy()
    for x, y in result.cracked_boxes:
        cv2.rectangle(overlay, (x, y), (x + PATCH, y + PATCH), RED, thickness=-1)
    drawn = cv2.addWeighted(overlay, 0.25, image, 0.75, 0)
    for x, y in result.cracked_boxes:
        cv2.rectangle(drawn, (x, y), (x + PATCH, y + PATCH), RED, thickness=2)
    text, font = "Cracked" if result.is_cracked else "Not cracked", cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.6, image.shape[1] / 1600)
    thickness, pad = max(1, round(2 * scale)), round(12 * scale)
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(drawn, (0, 0), (width + 2 * pad, height + baseline + 2 * pad), (0, 0, 0), thickness=-1)
    cv2.putText(drawn, text, (pad, height + pad), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return drawn


class CrackDetector:
    """Loads the model once and runs it on images or video."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        device: str | None = None,
        threshold: float = 0.5,
        min_patches: int = 4,
        batch_size: int = 32,
    ):
        self.model = load_model(weights, device)
        self.device = next(self.model.parameters()).device
        self.threshold = threshold
        self.min_patches = min_patches
        self.batch_size = batch_size
        self._mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def detect(self, image_bgr: np.ndarray) -> ImageResult:
        """Classify every patch of an OpenCV (BGR) image."""
        image = enlarge_if_small(image_bgr)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV loads BGR; the network was trained on RGB
        height, width = rgb.shape[:2]
        boxes = [(x, y) for y in patch_origins(height) for x in patch_origins(width)]
        scores: list[float] = []
        for start in range(0, len(boxes), self.batch_size):
            crops = [rgb[y : y + PATCH, x : x + PATCH] for x, y in boxes[start : start + self.batch_size]]
            batch = torch.from_numpy(np.stack(crops)).to(self.device).permute(0, 3, 1, 2).float() / 255
            probabilities = self.model((batch - self._mean) / self._std).softmax(dim=1)
            scores.extend(probabilities[:, POSITIVE].cpu().tolist())
        return ImageResult(image, boxes, scores, self.threshold, self.min_patches)

    def detect_file(self, path: str | Path) -> ImageResult:
        """Analyse an image file."""
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read an image from {path}")
        return self.detect(image)

    def detect_video(
        self, path: str | Path, output: str | Path | None = None, every_seconds: float = 1.0
    ) -> Iterator[tuple[float, ImageResult]]:
        """Analyse one frame every `every_seconds`, yielding (time in seconds, result).

        With `output`, also write a copy of the video with the most recent result drawn on each frame.
        """
        video = cv2.VideoCapture(str(path))
        if not video.isOpened():
            raise ValueError(f"Could not open a video from {path}")
        fps = video.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(fps * every_seconds))
        writer, index = None, 0
        try:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                frame = enlarge_if_small(frame)
                if index % step == 0:
                    result = self.detect(frame)
                    yield index / fps, result
                if output:
                    if writer is None:
                        size = (frame.shape[1], frame.shape[0])
                        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    writer.write(draw(frame, result))
                index += 1
        finally:
            video.release()
            if writer is not None:
                writer.release()
