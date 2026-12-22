import os
import json
import numpy as np
import matplotlib.pyplot as plt
from skimage.segmentation import mark_boundaries

from dataset_utils import load_image, load_ground_truths
from clustering import METHODS, get_features, run_clustering, to_k_regions


def overlay(img, seg): #draw predicted boundaries on the original image
    return mark_boundaries(img, seg, color=(1, 1, 0))


def load_best_params(path="best_params.json"):
    with open(path) as f:
        params = json.load(f)
    return int(params["k"]), float(params["lambda"])

#create a 3x3 comparison grid: original, ground truth, and all methods
def create_comparison_figure(img_name, k, lambda_weight, split="test", out_dir="images"): 
    img = load_image(split, img_name)
    gts = load_ground_truths(split, img_name)
    h, w, _ = img.shape
   
    gt_display = gts[0]  #show one human annotation (the first one) for visualization

    results = {
        "Original": img,
        "Ground Truth": overlay(img, gt_display),
    }

    for method in METHODS:
        # Color-Only
        features_co, lab_co = get_features(img, lambda_weight=None)
        raw_co = run_clustering(features_co, method, k).reshape((h, w))
        seg_co = to_k_regions(raw_co, lab_co, k)
        results[f"{method}\n(Color-Only)"] = overlay(img, seg_co)

        # Color+Spatial
        features_sp, lab_sp = get_features(img, lambda_weight=lambda_weight)
        raw_sp = run_clustering(features_sp, method, k).reshape((h, w))
        seg_sp = to_k_regions(raw_sp, lab_sp, k)
        results[f"{method}\n(Color+Spatial)"] = overlay(img, seg_sp)

        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()

    panels = [
        ("Original Image", results["Original"]),
        ("Human Ground Truth (Borders)", results["Ground Truth"]),
    ]
    for method in METHODS:
        panels.append((f"{method} (Color-Only)", results[f"{method}\n(Color-Only)"]))
        panels.append((f"{method} (Color+Spatial)", results[f"{method}\n(Color+Spatial)"]))

    for ax, (title, image) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=14)
        ax.axis("off")

    for ax in axes[len(panels):]:
        ax.axis("off")

    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    filename = os.path.join(out_dir, f"figure_{img_name.replace('.jpg', '')}.png")
    plt.savefig(filename, dpi=300)
    #plt.close(fig)
    print(f"Saved: {filename}")


if __name__ == "__main__":
    k_val, lambda_val = load_best_params() #use the parameters selected on the validation set

    image_names = ["100007.jpg", "100039.jpg", "15062.jpg"]  #three images with different characteristics (for error analysis)

    for name in image_names:
        create_comparison_figure(name, k=k_val, lambda_weight=lambda_val, split="test", out_dir="images")