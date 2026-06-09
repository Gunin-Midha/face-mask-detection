"""
model.py
────────
Faster R-CNN with MobileNetV3-Large FPN backbone for face mask detection.

Why Faster R-CNN over YOLO?
- Built into torchvision, zero extra installs
- Pretrained on COCO, transfers well to face detection
- Easier to explain in interviews (two-stage detector)
- MobileNetV3 backbone is lightweight — trains fast on Colab

Architecture:
    Input Image
        ↓
    MobileNetV3-Large (backbone, pretrained ImageNet)
        ↓
    Feature Pyramid Network (FPN) — multi-scale features
        ↓
    Region Proposal Network (RPN) — proposes candidate boxes
        ↓
    RoI Align — extracts fixed-size features per proposal
        ↓
    Box Head — classifies each proposal + refines box coords
        ↓
    Output: boxes, labels, scores per image
"""

import torchvision
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torch


NUM_CLASSES = 4   # 0=background, 1=with_mask, 2=without_mask, 3=mask_incorrect


def get_model(num_classes=NUM_CLASSES, pretrained=True):
    """
    Load Faster R-CNN with MobileNetV3 backbone pretrained on COCO.
    Replace the classifier head for our 4-class problem.
    
    The pretrained backbone already knows how to detect faces and people
    from COCO training — we just fine-tune the classification head.
    """
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if pretrained else None
    model   = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)

    # Replace the box predictor head
    # in_features: size of the feature vector fed into the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def get_model_info(model):
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    return total, trainable


if __name__ == '__main__':
    import torch
    model = get_model()
    get_model_info(model)

    # Sanity check — forward pass with dummy data
    model.eval()
    dummy_images = [torch.randn(3, 512, 512)]
    with torch.no_grad():
        output = model(dummy_images)
    print(f"\nSample output keys: {output[0].keys()}")
    print(f"boxes shape:  {output[0]['boxes'].shape}")
    print(f"labels shape: {output[0]['labels'].shape}")
    print(f"scores shape: {output[0]['scores'].shape}")
    print("Sanity check passed.")
