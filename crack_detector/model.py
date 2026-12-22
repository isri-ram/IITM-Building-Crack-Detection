"""The network and its trained weights."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torchvision import models

# Index 0 / 1 of the network output, in the order ImageFolder assigned them during training.
CLASSES = ("Negative", "Positive")

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "crack_resnet50.safetensors"


class CrackPredictorModel(nn.Module):
    """ResNet-50 with its final layer replaced by a small two-class head."""

    def __init__(self, n_classes: int = len(CLASSES), pretrained_backbone: bool = False):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained_backbone else None
        self.backbone = models.resnet50(weights=weights)
        self.backbone.fc = nn.Sequential(
            nn.Linear(2048, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def freeze_backbone(self) -> None:
        """Leave only the new head trainable."""
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad = name.startswith("fc.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def pick_device(name: str | None = None) -> torch.device:
    """Use the requested device, or the best one this machine has."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(weights: str | Path = DEFAULT_WEIGHTS, device: str | None = None) -> CrackPredictorModel:
    """Load trained weights, ready for prediction."""
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    state = {k: v.float() if v.is_floating_point() else v for k, v in load_file(weights).items()}
    model = CrackPredictorModel()
    model.load_state_dict(state)
    return model.to(pick_device(device)).eval()


def save_model(model: CrackPredictorModel, path: str | Path) -> None:
    """Save weights as safetensors.

    Convolution and linear weights are stored in half precision, which halves the file. Biases and
    batch-norm statistics stay in full precision because they are tiny and sensitive to rounding.
    """
    state = {
        k: (v.half() if v.is_floating_point() and v.ndim > 1 else v).detach().cpu().contiguous().clone()
        for k, v in model.state_dict().items()
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file(state, path, metadata={"format": "pt", "classes": ",".join(CLASSES)})
