"""Run shape_features on every mask and save shape_features.npz for Person 5."""
import glob
import os
import zipfile

import cv2
import numpy as np

from features import FEATURE_NAMES, shape_features

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(HERE, "segmentation_masks_train_test.zip")
MASK_DIR = os.path.join(HERE, "segmentation_masks")


def load_split(split):
    paths = sorted(glob.glob(os.path.join(MASK_DIR, split, "*", "*_mask.png")))
    if not paths:
        raise SystemExit(f"No masks found for '{split}' in {MASK_DIR}")
    X, y, names = [], [], []
    for i, path in enumerate(paths, 1):
        X.append(shape_features(cv2.imread(path, cv2.IMREAD_GRAYSCALE)))
        y.append(os.path.basename(os.path.dirname(path)))
        names.append(os.path.basename(path))
        if i % 2000 == 0:
            print(f"{split}: {i}/{len(paths)}")
    return np.array(X), np.array(y), np.array(names)


if __name__ == "__main__":
    if not os.path.isdir(MASK_DIR):
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(MASK_DIR)
    data = {"feature_names": np.array(FEATURE_NAMES)}
    for split in ("train", "test"):
        X, y, names = load_split(split)
        data.update({f"X_{split}": X, f"y_{split}": y, f"names_{split}": names})
        print(split, X.shape, "| empty masks:", int((~X.any(axis=1)).sum()))
    np.savez_compressed(os.path.join(HERE, "shape_features.npz"), **data)
    print("saved shape_features.npz")
