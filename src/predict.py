"""
predict.py
──────────
Inference and visualization for face mask detection.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from dataset import IDX2LABEL, LABEL_COLORS


# ─────────────────────────────────────────────
#  Inference
# ─────────────────────────────────────────────

def load_model(checkpoint_path, device='cpu'):
    from model import get_model
    model = get_model(pretrained=False)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device).eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}")
    print(f"Metrics at save: {ckpt['metrics']['overall']}")
    return model


def predict(model, image_path, img_size=512, score_threshold=0.5, device='cpu'):
    """
    Run inference on a single image.

    Returns:
        image_np:  original image numpy array (H, W, 3)
        boxes:     numpy array (N, 4) [xmin, ymin, xmax, ymax] scaled to original size
        labels:    numpy array (N,) integer class indices
        scores:    numpy array (N,) confidence scores
    """
    transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    image_np  = np.array(Image.open(image_path).convert('RGB'))
    orig_h, orig_w = image_np.shape[:2]

    augmented    = transform(image=image_np)
    image_tensor = augmented['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)[0]

    keep   = output['scores'].cpu().numpy() >= score_threshold
    boxes  = output['boxes'].cpu().numpy()[keep]
    labels = output['labels'].cpu().numpy()[keep]
    scores = output['scores'].cpu().numpy()[keep]

    # Scale boxes back to original image size
    scale_x = orig_w / img_size
    scale_y = orig_h / img_size
    if len(boxes) > 0:
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

    return image_np, boxes, labels, scores


# ─────────────────────────────────────────────
#  Visualization
# ─────────────────────────────────────────────

LABEL_DISPLAY = {
    1: ('With Mask',    '#00ff88'),
    2: ('No Mask',      '#ff4444'),
    3: ('Incorrect',    '#ff9f43'),
}


def draw_boxes(image_np, boxes, labels, scores, save_path=None, title='Predictions'):
    """
    Draw bounding boxes with labels and confidence scores on image.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    ax.imshow(image_np)

    for box, label, score in zip(boxes, labels, scores):
        xmin, ymin, xmax, ymax = box
        w = xmax - xmin
        h = ymax - ymin

        display_name, color = LABEL_DISPLAY.get(label, ('Unknown', '#ffffff'))

        # Draw rectangle
        rect = patches.Rectangle(
            (xmin, ymin), w, h,
            linewidth=2.5,
            edgecolor=color,
            facecolor='none',
        )
        ax.add_patch(rect)

        # Label background
        label_text = f'{display_name} {score:.2f}'
        ax.text(
            xmin, ymin - 6,
            label_text,
            color='white',
            fontsize=9,
            fontweight='bold',
            bbox=dict(facecolor=color, alpha=0.8, pad=2, edgecolor='none'),
        )

    # Legend
    legend_elements = [
        patches.Patch(facecolor='#00ff88', label='With Mask'),
        patches.Patch(facecolor='#ff4444', label='No Mask'),
        patches.Patch(facecolor='#ff9f43', label='Incorrect'),
    ]
    ax.legend(handles=legend_elements, loc='upper right',
              facecolor='#1e2130', labelcolor='white', fontsize=9)

    n_with    = sum(1 for l in labels if l == 1)
    n_without = sum(1 for l in labels if l == 2)
    n_wrong   = sum(1 for l in labels if l == 3)

    ax.set_title(
        f'{title}  |  ✅ {n_with} masked  ❌ {n_without} unmasked  ⚠️ {n_wrong} incorrect',
        color='white', fontsize=11, fontweight='bold', pad=10
    )
    ax.axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f"Saved to {save_path}")
    plt.show()
    return fig


def visualize_batch(model, dataset, device, n=6, score_threshold=0.5,
                    img_dir='', save_path=None):
    """
    Visualize predictions vs ground truth for n random validation images.
    Shows side-by-side: left=GT, right=Prediction.
    """
    import random
    import os

    indices = random.sample(range(len(dataset)), min(n, len(dataset)))

    fig, axes = plt.subplots(n, 2, figsize=(16, 5 * n))
    fig.patch.set_facecolor('#1a1a2e')
    fig.suptitle('Ground Truth (left) vs Predictions (right)',
                 color='white', fontsize=14, fontweight='bold', y=1.01)

    model.eval()

    for row, idx in enumerate(indices):
        image_tensor, target = dataset[idx]
        image_id = dataset.image_ids[idx]
        img_path = os.path.join(img_dir, image_id)

        # Original image for display
        image_np = np.array(Image.open(img_path).convert('RGB'))
        orig_h, orig_w = image_np.shape[:2]

        # ── Ground truth ──
        ax_gt = axes[row, 0]
        ax_gt.set_facecolor('#1a1a2e')
        ax_gt.imshow(image_np)

        gt_boxes  = target['boxes'].numpy()
        gt_labels = target['labels'].numpy()
        for box, label in zip(gt_boxes, gt_labels):
            # GT boxes are in 512x512 space — scale back
            xmin = box[0] * orig_w / 512
            ymin = box[1] * orig_h / 512
            xmax = box[2] * orig_w / 512
            ymax = box[3] * orig_h / 512
            _, color = LABEL_DISPLAY.get(label, ('', '#fff'))
            rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                                      linewidth=2, edgecolor=color, facecolor='none')
            ax_gt.add_patch(rect)
            ax_gt.text(xmin, ymin - 5, IDX2LABEL.get(label, '?'),
                       color='white', fontsize=7,
                       bbox=dict(facecolor=color, alpha=0.7, pad=1, edgecolor='none'))
        ax_gt.set_title(f'GT: {image_id[:20]}', color='#aaa', fontsize=8)
        ax_gt.axis('off')

        # ── Prediction ──
        ax_pr = axes[row, 1]
        ax_pr.set_facecolor('#1a1a2e')
        _, pred_boxes, pred_labels, pred_scores = predict(
            model, img_path, score_threshold=score_threshold, device=device
        )
        ax_pr.imshow(image_np)
        for box, label, score in zip(pred_boxes, pred_labels, pred_scores):
            _, color = LABEL_DISPLAY.get(label, ('', '#fff'))
            xmin, ymin, xmax, ymax = box
            rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                                      linewidth=2, edgecolor=color, facecolor='none')
            ax_pr.add_patch(rect)
            ax_pr.text(xmin, ymin - 5, f'{IDX2LABEL.get(label,"?")} {score:.2f}',
                       color='white', fontsize=7,
                       bbox=dict(facecolor=color, alpha=0.7, pad=1, edgecolor='none'))
        ax_pr.set_title(f'Pred: {len(pred_boxes)} detections', color='#aaa', fontsize=8)
        ax_pr.axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f"Saved to {save_path}")
    plt.show()


def plot_training_history(history, save_path=None):
    """Plot loss and F1 curves from training history."""
    epochs     = [h['epoch']      for h in history]
    losses     = [h['train_loss'] for h in history]
    mean_f1    = [h['mean_f1']    for h in history]
    wm_f1      = [h.get('with_mask_f1', 0)            for h in history]
    nom_f1     = [h.get('without_mask_f1', 0)          for h in history]
    inc_f1     = [h.get('mask_weared_incorrect_f1', 0) for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#1a1a2e')

    for ax in [ax1, ax2]:
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444')

    ax1.plot(epochs, losses, 'o-', color='#e94560', linewidth=2, label='Train Loss')
    ax1.set_xlabel('Epoch', color='white')
    ax1.set_ylabel('Loss', color='white')
    ax1.set_title('Training Loss', color='white', fontweight='bold')
    ax1.legend(facecolor='#16213e', labelcolor='white')

    ax2.plot(epochs, mean_f1, 'o-', color='#00d4ff', linewidth=2.5, label='Mean F1')
    ax2.plot(epochs, wm_f1,   's--', color='#00ff88', linewidth=1.5, label='With Mask F1')
    ax2.plot(epochs, nom_f1,  's--', color='#ff4444', linewidth=1.5, label='No Mask F1')
    ax2.plot(epochs, inc_f1,  's--', color='#ff9f43', linewidth=1.5, label='Incorrect F1')
    ax2.set_xlabel('Epoch', color='white')
    ax2.set_ylabel('F1 Score', color='white')
    ax2.set_title('Validation F1 by Class', color='white', fontweight='bold')
    ax2.legend(facecolor='#16213e', labelcolor='white', fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
    plt.show()
