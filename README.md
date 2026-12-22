# Building Crack Detection

Finds cracks in photos and videos of concrete, using a ResNet-50 fine-tuned on close-up concrete images. Built for the IIT Madras Shaastra hackathon.

<img src="https://user-images.githubusercontent.com/81284513/213268087-e0521485-def3-4b5a-8602-1baff377bfca.png" width="420" alt="Concrete surface that the model classified as cracked">

*Prediction for this photo: Cracked*

## Quick start

You need Python 3.11 or newer. The trained weights are included, so there is nothing else to download.

```bash
git clone https://github.com/isri-ram/IITM-Building-Crack-Detection.git
cd IITM-Building-Crack-Detection
pip install -r requirements.txt
python -m crack_detector samples/cracked_1.png --output annotated.png
```

```
Cracked (1 of 1 patches show a crack)
Saved annotated.png
```

It works the same way on a video. One frame per second is analysed by default:

```bash
python -m crack_detector inspection.mp4 --output annotated.mp4 --every 0.5
```

Run `python -m crack_detector --help` for all options, including the crack threshold and which device to use. A GPU or Apple Silicon is used automatically when there is one.

You can also use it from Python:

```python
from crack_detector import CrackDetector

result = CrackDetector().detect_file("wall.jpg")
print(result.is_cracked, result.cracked_boxes)
```

## How it works

1. The photo is split into 224×224 patches, so fine cracks in a large photo are not lost by shrinking it.
2. A ResNet-50 classifies each patch as cracked or not. Its ImageNet backbone is frozen, and the final layer is replaced by a small head (2048 → 128 → 2).
3. The photo is called cracked when at least 4 patches show a crack. Photos with fewer than 16 patches need a quarter of them, rounded up.

## Results

From the training run recorded in [`notebooks/2_training.ipynb`](notebooks/2_training.ipynb), measured per patch:

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Training, epoch 10 | 99.7% | 99.7% | 99.7% | |
| Test (about 200 patches) | 99.2% | 100% | 98.4% | 99.2% |

![Metrics of the trained model](https://user-images.githubusercontent.com/81284513/213842582-88ab274f-1aa4-4e95-8dca-710115909517.png)

The test set is small and comes from the same dataset as the training images, so expect lower accuracy on surfaces that look different. The mistakes in that test were all missed cracks, not false alarms.

## Train on your own photos

Arrange the images like this. The original data is the [Surface Crack dataset](https://www.kaggle.com/datasets/xinzone/surface-crack) on Kaggle.

```
dataset/
├── train/
│   ├── Negative/
│   └── Positive/
└── test/
    ├── Negative/
    └── Positive/
```

```bash
python -m crack_detector.train --data dataset
python -m crack_detector wall.jpg --weights models/retrained.safetensors
```

Add `--start-from models/crack_resnet50.safetensors` to continue from the included weights instead of starting from ImageNet. That needs far fewer images. Flips, small rotations and brightness changes are applied while training.

## Project layout

| Path | What it is |
|---|---|
| `crack_detector/` | The detector, its command line and the training script |
| `models/` | Trained weights |
| `samples/` | Patches to try, recovered from the training notebook's figures |
| `notebooks/` | The original hackathon notebooks, kept as the record of the training run |
| `tests/` | Run them with `pip install -r requirements-dev.txt` and then `pytest` |
