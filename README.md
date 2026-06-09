# 😷 Face Mask Detection

Real-time face mask detection using Faster R-CNN with MobileNetV3-Large FPN backbone. Detects and classifies faces into three categories with bounding boxes.

[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-blue)](https://huggingface.co/spaces/GuninM/face-mask-detection)

**Dataset:** [Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) — 853 images, 4,072 annotated faces

---

## Classes

| Label | Color | Meaning |
|-------|-------|---------|
| `with_mask` | 🟢 Green | Mask worn correctly |
| `without_mask` | 🔴 Red | No mask |
| `mask_weared_incorrect` | 🟠 Orange | Mask worn incorrectly |

---

## Architecture

**Faster R-CNN** (two-stage object detector):
1. **Backbone:** MobileNetV3-Large + FPN — extracts multi-scale features, pretrained on ImageNet
2. **RPN (Region Proposal Network):** proposes candidate bounding boxes
3. **RoI Align:** extracts fixed-size feature maps per proposal
4. **Box Head:** classifies each proposal (4 classes) + refines box coordinates

Why Faster R-CNN over YOLO? Built into torchvision with no extra dependencies, strong pretrained weights from COCO, and the two-stage architecture is well-understood and easy to explain.

---

## Results

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| with_mask | 0.945 | 0.870 | 0.906 |
| without_mask | 0.860 | 0.494 | 0.628 |
| mask_weared_incorrect | 0.400 | 0.364 | 0.381 |
| **Best Mean F1** | **0.922** | **0.792** | **0.679** |

*Evaluated at IoU=0.5, confidence threshold=0.5*  
*mask_weared_incorrect is hardest — visually similar to with_mask and 8:1 class imbalance*

## Sample Predictions
![predictions](results/pred_maksssksksss150.png)

## EigenCAM Explainability
EigenCAM visualizes which regions of the image the backbone focuses on when making predictions. 
Hot regions (red/yellow) indicate areas with strongest feature activations.

![eigencam](results/cam_maksssksksss150.png)

## EDA
![class balance](results/eda_class_balance.png)
---

## Project Structure

```
face-mask-detection/
├── src/
│   ├── dataset.py   # XML parser, FaceMaskDataset, augmentations
│   ├── model.py     # Faster R-CNN with MobileNetV3 backbone
│   ├── train.py     # Training loop, evaluation, checkpointing
│   └── predict.py   # Inference, bounding box visualization
├── notebooks/
│   └── eda.py       # Class balance, box size analysis, sample viz
├── results/         # Output plots and prediction images
└── requirements.txt
```

---

## Setup & Running

```bash
# 1. Download dataset (no competition rules needed — it's a dataset not a competition)
kaggle datasets download -d andrewmvd/face-mask-detection
unzip face-mask-detection.zip -d data/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run EDA
cd notebooks && python eda.py

# 4. Train
cd src && python train.py
```

---

## Key Implementation Details

- **Pascal VOC XML parsing** — custom parser handles multi-object annotations
- **Albumentations bbox augmentation** — transforms applied consistently to both image and boxes
- **Balanced evaluation** — per-class precision, recall, F1 at IoU=0.5
- **MobileNetV3 backbone** — 5.5M parameters, fast inference, good accuracy tradeoff

---

## Tech Stack

`PyTorch` · `torchvision` · `albumentations` · `NumPy` · `Pandas` · `Matplotlib`
