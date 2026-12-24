"""Figures for the report: solidity per letter, and each step on one mask."""
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage import morphology

HERE = os.path.dirname(os.path.abspath(__file__))
data = np.load(os.path.join(HERE, "shape_features.npz"))
X, y = data["X_train"], data["y_train"]
names = list(data["feature_names"])
valid = X.any(axis=1)
letters = sorted(set(y))

plt.figure(figsize=(12, 4))
column = names.index("solidity")
plt.boxplot([X[valid & (y == l), column] for l in letters], tick_labels=letters)
plt.title("Solidity per letter (train)")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "solidity_per_letter.png"), dpi=150)
plt.close()

examples = ["B", "C", "F", "V"]
fig, axes = plt.subplots(len(examples), 4, figsize=(10, 10))
for row, letter in zip(axes, examples):
    path = sorted(glob.glob(os.path.join(HERE, "segmentation_masks", "test", letter, "*.png")))[5]
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 127
    hull = morphology.convex_hull_image(mask)
    images = [mask, hull & ~mask, ndimage.binary_fill_holes(mask) & ~mask,
              morphology.dilation(morphology.skeletonize(mask), morphology.disk(1))]
    for axis, image, title in zip(row, images, ["mask", "convex difference", "holes", "skeleton"]):
        axis.imshow(image, cmap="gray")
        axis.set_title(f"{letter}: {title}")
        axis.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "feature_steps.png"), dpi=150)
print("saved solidity_per_letter.png and feature_steps.png")
