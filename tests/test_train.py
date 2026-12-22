import shutil
from pathlib import Path

import torch

from crack_detector import load_model
from crack_detector.model import DEFAULT_WEIGHTS
from crack_detector.train import main

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_fine_tuning_updates_only_the_head(tmp_path):
    for split in ("train", "test"):
        for prefix, label in (("intact", "Negative"), ("cracked", "Positive")):
            folder = tmp_path / split / label
            folder.mkdir(parents=True)
            for sample in SAMPLES.glob(f"{prefix}_*.png"):
                shutil.copy(sample, folder)
    output = tmp_path / "new.safetensors"
    main(
        ["--data", str(tmp_path), "--output", str(output), "--start-from", str(DEFAULT_WEIGHTS)]
        + ["--epochs", "1", "--batch-size", "2", "--workers", "0", "--device", "cpu"]
    )
    before, after = load_model(device="cpu").state_dict(), load_model(output, device="cpu").state_dict()
    assert not torch.equal(before["backbone.fc.0.weight"], after["backbone.fc.0.weight"])
    assert torch.equal(before["backbone.layer4.2.conv3.weight"], after["backbone.layer4.2.conv3.weight"])
