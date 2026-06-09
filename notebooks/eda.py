"""
eda.py
──────
Exploratory Data Analysis for the Face Mask Detection dataset.
Run this before training to understand the data.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from collections import Counter

sys.path.append('../src')
from dataset import parse_annotation, LABEL2IDX, IDX2LABEL, LABEL_COLORS

# ── CONFIG ────────────────────────────────────────────────────────────────────
IMG_DIR = '../data/images'
ANN_DIR = '../data/annotations'
DARK_BG = '#1a1a2e'
# ─────────────────────────────────────────────────────────────────────────────


def load_all_annotations(ann_dir):
    """Parse all XML files and collect stats."""
    records = []
    xml_files = [f for f in os.listdir(ann_dir) if f.endswith('.xml')]
    print(f"Found {len(xml_files)} annotation files")

    for xml_file in xml_files:
        xml_path = os.path.join(ann_dir, xml_file)
        boxes, labels = parse_annotation(xml_path)
        img_name = xml_file.replace('.xml', '.png')
        img_path = os.path.join(IMG_DIR, img_name)

        for box, label in zip(boxes, labels):
            w = box[2] - box[0]
            h = box[3] - box[1]
            records.append({
                'image_id': img_name,
                'label':    IDX2LABEL[label],
                'label_idx': label,
                'xmin': box[0], 'ymin': box[1],
                'xmax': box[2], 'ymax': box[3],
                'width': w, 'height': h,
                'area': w * h,
            })

    return pd.DataFrame(records)


def analyse_class_balance(df):
    print("\n── Class Distribution ───────────────────────────────────")
    counts = df['label'].value_counts()
    total  = len(df)
    for label, count in counts.items():
        print(f"  {label:<25} {count:>5} ({100*count/total:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(DARK_BG)

    # Bar chart
    ax = axes[0]
    ax.set_facecolor('#16213e')
    colors = ['#00ff88', '#ff4444', '#ff9f43']
    bars = ax.bar(counts.index, counts.values, color=colors[:len(counts)], edgecolor='#444')
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                str(val), ha='center', color='white', fontsize=11, fontweight='bold')
    ax.set_title('Face Detections by Class', color='white', fontsize=13, fontweight='bold')
    ax.set_ylabel('Count', color='white')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444')

    # Pie chart
    ax = axes[1]
    ax.set_facecolor(DARK_BG)
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index,
        colors=colors[:len(counts)], autopct='%1.1f%%',
        textprops={'color': 'white'}, startangle=90
    )
    ax.set_title('Class Balance', color='white', fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig('../results/eda_class_balance.png', dpi=150,
                bbox_inches='tight', facecolor=DARK_BG)
    plt.show()


def analyse_box_sizes(df):
    print("\n── Bounding Box Size Analysis ───────────────────────────")
    print(df[['width', 'height', 'area']].describe().round(1))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor(DARK_BG)

    for ax, col, color, title in zip(
        axes,
        ['width', 'height', 'area'],
        ['#00bfff', '#00ff88', '#ffd700'],
        ['Box Width (px)', 'Box Height (px)', 'Box Area (px²)']
    ):
        ax.set_facecolor('#16213e')
        data = df[col]
        ax.hist(data, bins=40, color=color, edgecolor='#444', alpha=0.85)
        ax.axvline(data.median(), color='white', linestyle='--', linewidth=1.5,
                   label=f'Median: {data.median():.0f}')
        ax.set_title(title, color='white', fontsize=11, fontweight='bold')
        ax.set_xlabel('Pixels', color='white')
        ax.set_ylabel('Count', color='white')
        ax.tick_params(colors='white')
        ax.legend(facecolor='#16213e', labelcolor='white', fontsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#444')

    plt.tight_layout()
    plt.savefig('../results/eda_box_sizes.png', dpi=150,
                bbox_inches='tight', facecolor=DARK_BG)
    plt.show()


def visualize_samples(df, n=8):
    """Show sample images with GT bounding boxes drawn."""
    print(f"\n── Sample Images ────────────────────────────────────────")

    sample_ids = df['image_id'].drop_duplicates().sample(n, random_state=42).tolist()

    fig, axes = plt.subplots(2, n//2, figsize=(4 * (n//2), 9))
    fig.patch.set_facecolor(DARK_BG)
    axes = axes.flatten()

    COLORS = {'with_mask': '#00ff88', 'without_mask': '#ff4444',
              'mask_weared_incorrect': '#ff9f43'}

    for ax, img_id in zip(axes, sample_ids):
        img_path = os.path.join(IMG_DIR, img_id)
        if not os.path.exists(img_path):
            continue

        image = np.array(Image.open(img_path).convert('RGB'))
        ax.imshow(image)
        ax.set_facecolor(DARK_BG)

        img_df = df[df['image_id'] == img_id]
        for _, row in img_df.iterrows():
            color = COLORS.get(row['label'], '#ffffff')
            rect = patches.Rectangle(
                (row['xmin'], row['ymin']),
                row['width'], row['height'],
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)

        n_faces = len(img_df)
        ax.set_title(f'{n_faces} face(s)', color='white', fontsize=8)
        ax.axis('off')

    plt.suptitle('Sample Images with Ground Truth Annotations',
                 color='white', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('../results/eda_samples.png', dpi=150,
                bbox_inches='tight', facecolor=DARK_BG)
    plt.show()


def analyse_faces_per_image(df):
    faces_per_img = df.groupby('image_id').size()
    print(f"\n── Faces per Image ──────────────────────────────────────")
    print(f"  Min: {faces_per_img.min()} | Max: {faces_per_img.max()} | "
          f"Mean: {faces_per_img.mean():.1f} | Median: {faces_per_img.median():.0f}")


if __name__ == '__main__':
    os.makedirs('../results', exist_ok=True)
    df = load_all_annotations(ANN_DIR)
    print(f"\nTotal bounding boxes: {len(df):,}")
    print(f"Unique images:        {df['image_id'].nunique():,}")

    analyse_class_balance(df)
    analyse_box_sizes(df)
    analyse_faces_per_image(df)
    visualize_samples(df, n=8)
    print("\nEDA complete. Plots saved to ../results/")
