"""
train.py
────────
Full training loop for face mask detection.

Faster R-CNN loss is computed internally by the model during training:
    - rpn_cls_loss:  RPN objectness (is there an object here?)
    - rpn_box_loss:  RPN box regression
    - cls_loss:      classification (which class?)
    - box_loss:      final box regression

We just sum all four and backprop.
"""

import os
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

from dataset import (
    FaceMaskDataset, collate_fn,
    get_train_transforms, get_val_transforms,
    prepare_splits, IDX2LABEL,
)
from model import get_model

# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────

CONFIG = {
    # Paths — update these before running
    'img_dir':    '../data/images',
    'ann_dir':    '../data/annotations',
    'checkpoint': '../checkpoints/best_model.pth',

    # Training
    'img_size':    512,
    'batch_size':  4,       # reduce to 2 if OOM
    'num_workers': 2,
    'epochs':      15,
    'lr':          5e-4,
    'weight_decay': 1e-4,
    'val_split':   0.15,

    # Misc
    'seed':   42,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}


# ─────────────────────────────────────────────
#  mAP calculation (simple IoU-based)
# ─────────────────────────────────────────────

def compute_iou(box1, box2):
    """Compute IoU between two boxes [xmin, ymin, xmax, ymax]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


@torch.no_grad()
def evaluate(model, loader, device, iou_threshold=0.5, score_threshold=0.5):
    """
    Simple precision/recall evaluation.
    For each image: match predicted boxes to GT boxes by IoU.
    
    Returns dict with per-class and overall metrics.
    """
    model.eval()

    all_tp = {1: 0, 2: 0, 3: 0}
    all_fp = {1: 0, 2: 0, 3: 0}
    all_fn = {1: 0, 2: 0, 3: 0}

    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for target, output in zip(targets, outputs):
            gt_boxes  = target['boxes'].cpu().numpy()
            gt_labels = target['labels'].cpu().numpy()

            # Filter by score threshold
            keep = output['scores'].cpu().numpy() >= score_threshold
            pred_boxes  = output['boxes'].cpu().numpy()[keep]
            pred_labels = output['labels'].cpu().numpy()[keep]

            matched_gt = set()

            for pb, pl in zip(pred_boxes, pred_labels):
                best_iou   = 0
                best_gt_idx = -1

                for gi, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
                    if gl != pl or gi in matched_gt:
                        continue
                    iou = compute_iou(pb, gb)
                    if iou > best_iou:
                        best_iou    = iou
                        best_gt_idx = gi

                if best_iou >= iou_threshold and best_gt_idx >= 0:
                    all_tp[pl] = all_tp.get(pl, 0) + 1
                    matched_gt.add(best_gt_idx)
                else:
                    all_fp[pl] = all_fp.get(pl, 0) + 1

            for gi, gl in enumerate(gt_labels):
                if gi not in matched_gt:
                    all_fn[gl] = all_fn.get(gl, 0) + 1

    # Compute precision/recall per class
    results = {}
    for cls_idx in [1, 2, 3]:
        tp = all_tp.get(cls_idx, 0)
        fp = all_fp.get(cls_idx, 0)
        fn = all_fn.get(cls_idx, 0)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0)
        results[IDX2LABEL[cls_idx]] = {
            'precision': round(precision, 4),
            'recall':    round(recall,    4),
            'f1':        round(f1,        4),
            'tp': tp, 'fp': fp, 'fn': fn,
        }

    # Overall
    total_tp = sum(all_tp.values())
    total_fp = sum(all_fp.values())
    total_fn = sum(all_fn.values())
    overall_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    overall_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    results['overall'] = {
        'precision': round(overall_p, 4),
        'recall':    round(overall_r, 4),
    }

    return results


# ─────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────

def train(cfg=CONFIG):
    device = torch.device(cfg['device'])
    print(f"Using device: {device}")

    # ── Data ──────────────────────────────────
    train_ids, val_ids = prepare_splits(
        cfg['img_dir'], cfg['ann_dir'],
        val_split=cfg['val_split'], seed=cfg['seed']
    )

    train_ds = FaceMaskDataset(
        train_ids, cfg['img_dir'], cfg['ann_dir'],
        transforms=get_train_transforms(cfg['img_size'])
    )
    val_ds = FaceMaskDataset(
        val_ids, cfg['img_dir'], cfg['ann_dir'],
        transforms=get_val_transforms(cfg['img_size'])
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg['batch_size'],
        shuffle=True, num_workers=cfg['num_workers'],
        collate_fn=collate_fn, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg['batch_size'],
        shuffle=False, num_workers=cfg['num_workers'],
        collate_fn=collate_fn
    )

    # ── Model ──────────────────────────────────
    model = get_model(pretrained=True).to(device)
    print(f"Model loaded — {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable params")

    # ── Optimizer ──────────────────────────────
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg['lr'],
        weight_decay=cfg['weight_decay']
    )
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    os.makedirs(os.path.dirname(cfg['checkpoint']), exist_ok=True)

    best_f1     = 0.0
    history     = []

    print("\n" + "="*60)
    print("Starting training")
    print("="*60)

    for epoch in range(1, cfg['epochs'] + 1):
        # ── Train ─────────────────────────────
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for batch_idx, (images, targets) in enumerate(train_loader):
            images  = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Faster R-CNN returns a dict of losses during training
            loss_dict = model(images, targets)
            losses    = sum(loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += losses.item()

            if (batch_idx + 1) % 20 == 0:
                print(f"  Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {losses.item():.4f} "
                      f"({' | '.join(f'{k}: {v.item():.3f}' for k,v in loss_dict.items())})")

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        # ── Validate ──────────────────────────
        metrics = evaluate(model, val_loader, device)
        overall_f1 = (
            metrics['with_mask']['f1'] +
            metrics['without_mask']['f1'] +
            metrics['mask_weared_incorrect']['f1']
        ) / 3

        elapsed = time.time() - t0
        print(f"\nEpoch {epoch:02d}/{cfg['epochs']} ({elapsed:.0f}s) | "
              f"Train Loss: {avg_loss:.4f} | "
              f"Overall P: {metrics['overall']['precision']:.4f} | "
              f"Overall R: {metrics['overall']['recall']:.4f} | "
              f"Mean F1: {overall_f1:.4f}")

        for cls_name, m in metrics.items():
            if cls_name != 'overall':
                print(f"  {cls_name:<25} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")

        history.append({
            'epoch': epoch,
            'train_loss': avg_loss,
            'mean_f1': overall_f1,
            **{f"{k}_f1": v['f1'] for k, v in metrics.items() if k != 'overall'}
        })

        # Save best
        if overall_f1 > best_f1:
            best_f1 = overall_f1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics,
                'config': cfg,
            }, cfg['checkpoint'])
            print(f"  ✓ Best model saved (Mean F1: {best_f1:.4f})")

    print(f"\nTraining complete. Best Mean F1: {best_f1:.4f}")
    return model, history


if __name__ == '__main__':
    model, history = train()
