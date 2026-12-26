"""Sobel vs Prewitt vs Canny (Week 8): accuracy table + example figure."""
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
METHODS = ["sobel", "prewitt", "canny"]


def prepare(mask, gray):
    """Same crop, square padding, 64x64 and blur as the grid features."""
    binary = (mask > 127).astype(np.uint8) * 255
    if cv2.countNonZero(binary) < 50:
        return np.zeros((64, 64), np.uint8)
    x, y, w, h = cv2.boundingRect(binary)
    hand = cv2.bitwise_and(gray, gray, mask=binary)[y:y + h, x:x + w]
    side = max(w, h)
    top, left = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(hand, top, side - h - top, left, side - w - left,
                                cv2.BORDER_CONSTANT, value=0)
    square = cv2.resize(square, (64, 64), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(square, (3, 3), 0)


def edges(image, method):
    """Returns edge strength and edge direction (0-180 degrees)."""
    if method == "prewitt":
        gx = cv2.filter2D(image, cv2.CV_32F, PREWITT_X)
        gy = cv2.filter2D(image, cv2.CV_32F, PREWITT_X.T)
    else:
        gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    strength = np.hypot(gx, gy)
    if method == "canny":            # thin yes/no edges instead of strength
        strength = (cv2.Canny(image, 50, 150) > 0).astype(np.float32)
    return strength, np.degrees(np.arctan2(gy, gx)) % 180


def features(image, method):
    strength, angle = edges(image, method)
    out = []
    for r in range(0, 64, 16):
        for c in range(0, 64, 16):
            out.extend(np.histogram(angle[r:r + 16, c:c + 16], bins=8, range=(0, 180),
                                    weights=strength[r:r + 16, c:c + 16])[0])
    out = np.array(out, np.float32)
    return out / (np.linalg.norm(out) + 1e-9)


shape = np.load(os.path.join(HERE, "shape_features.npz"))
S, y, names = shape["X_train"], shape["y_train"], shape["names_train"]
images = {os.path.splitext(os.path.basename(p))[0]: p
          for p in glob.glob(os.path.join(HERE, "images_train", "**", "*.jpg"), recursive=True)}

X = {m: [] for m in METHODS}
examples = {}
for i, (name, letter) in enumerate(zip(names, y), 1):
    mask = cv2.imread(os.path.join(HERE, "segmentation_masks", "train", letter, name),
                      cv2.IMREAD_GRAYSCALE)
    gray = cv2.imread(images[name[:-len("_mask.png")]], cv2.IMREAD_GRAYSCALE)
    image = prepare(mask, gray)
    if letter in ("A", "L", "M") and letter not in examples and image.any():
        examples[letter] = image
    for m in METHODS:
        X[m].append(features(image, m))
    if i % 2000 == 0:
        print(f"{i}/{len(names)}", flush=True)

# example figure for the report
fig, axes = plt.subplots(len(examples), 4, figsize=(10, 2.6 * len(examples)), squeeze=False)
for row, (letter, image) in zip(axes, sorted(examples.items())):
    shown = [image] + [edges(image, m)[0] for m in METHODS]
    for axis, picture, title in zip(row, shown, [letter] + METHODS):
        axis.imshow(picture, cmap="gray")
        axis.set_title(title)
        axis.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "edge_comparison.png"), dpi=150)

valid = S.any(axis=1)
base = np.array([n.replace("_mask.png", "").split("_")[0] for n in names])
folds = list(GroupKFold(n_splits=5).split(S, y, base))
with open(os.path.join(HERE, "edge_results.csv"), "w") as out:
    out.write("features,mean_accuracy,std\n")
    for m in METHODS:
        for label, data in ((m, np.array(X[m])), ("shape+" + m, np.hstack([S, X[m]]))):
            scores = []
            for train, val in folds:
                train = train[valid[train]]
                scaler = StandardScaler().fit(data[train])
                model = SVC(C=10, cache_size=1000).fit(scaler.transform(data[train]), y[train])
                scores.append(model.score(scaler.transform(data[val]), y[val]))
            line = f"{label},{np.mean(scores):.4f},{np.std(scores):.4f}"
            print(line, flush=True)
            out.write(line + "\n")
