"""Find cracks in photos and videos of concrete with a fine-tuned ResNet-50."""

from .inference import CrackDetector, ImageResult
from .model import load_model

__all__ = ["CrackDetector", "ImageResult", "load_model"]
