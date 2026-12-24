"""Person 4 features: chain code, GLCM, fingers, gradient grid -> contour_features.npz"""
import glob
import os
import zipfile

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

HERE = os.path.dirname(os.path.abspath(__file__))
MASK_DIR = os.path.join(HERE, "segmentation_masks")

# Week 9-10: direction of each step along the boundary
direction_to_code = {(1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3,
                     (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7}

GROUPS = {"chain_abs": 8, "chain_diff": 8, "glcm": 12, "fingers": 4, "grid": 128}
FEATURE_NAMES = [f"{g}_{i}" for g, n in GROUPS.items() for i in range(n)]


# ---------- Week 9-10: chain code ----------
def eight_direction_chain_code(contour):
    points = contour[:, 0, :]
    if cv2.contourArea(contour, oriented=True) < 0:
        points = points[::-1]
    closed_points = np.vstack([points, points[:1]])
    steps = np.diff(closed_points, axis=0)
    return [direction_to_code[tuple(step)] for step in steps]


def differential_chain_code(code, connectivity=8):
    return [(code[i] - code[i - 1]) % connectivity for i in range(len(code))]


def code_histogram(code):
    # fixed length (8) whatever the size of the hand
    return np.bincount(code, minlength=8) / max(len(code), 1)


# ---------- Week 9-10: GLCM ----------
def glcm_entropy(glcm):
    safe = np.where(glcm > 0, glcm, 1)
    return -np.sum(glcm * np.log(safe), axis=(0, 1))


def glcm_features(gray, mask):
    # hand pixels -> levels 1..8, background -> 0 (removed afterwards)
    q = np.where(mask > 0, gray // 32 + 1, 0).astype(np.uint8)
    angles = [0, -np.pi / 4, -np.pi / 2, -3 * np.pi / 4]
    g = graycomatrix(q, distances=[1], angles=angles, levels=9,
                     symmetric=True, normed=False)
    g = g[1:, 1:].astype(float)
    g /= np.maximum(g.sum(axis=(0, 1), keepdims=True), 1)
    return np.hstack([graycoprops(g, "contrast")[0],
                      graycoprops(g, "homogeneity")[0],
                      glcm_entropy(g)[0]])


# ---------- Week 5: distance transform, opening, components ----------
def finger_features(mask):
    padded = np.pad(mask, 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    _, radius, _, centre = cv2.minMaxLoc(distance)     # palm centre
    area = cv2.countNonZero(padded)

    # opening with a big ellipse keeps the palm; what is left are the fingers
    size = max(3, int(radius) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    palm = cv2.morphologyEx(padded, cv2.MORPH_OPEN, kernel)
    rest = cv2.subtract(padded, palm)
    _, _, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    parts = stats[1:, cv2.CC_STAT_AREA]
    parts = parts[parts > 0.02 * area]                 # ignore small pieces

    # circle around the palm: how many parts of the hand does it cross?
    ring = np.zeros_like(padded)
    cv2.circle(ring, centre, int(1.7 * radius), 255, 2)
    crossings = cv2.connectedComponentsWithStats(cv2.bitwise_and(ring, padded))[0] - 1

    return np.array([len(parts), parts.sum() / area,
                     parts.max() / area if len(parts) else 0, crossings])


# ---------- Week 8 (Sobel) + Week 11 (orientation histogram) ----------
def grid_features(gray, mask):
    hand = np.where(mask > 0, gray, 0).astype(np.uint8)
    h, w = hand.shape
    side = max(h, w)                                    # pad to square
    square = np.zeros((side, side), np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = hand
    square = cv2.resize(square, (64, 64), interpolation=cv2.INTER_AREA)
    square = cv2.GaussianBlur(square, (3, 3), 0)

    gx = cv2.Sobel(square, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(square, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180

    features = []
    for row in range(0, 64, 16):                        # 4 x 4 cells
        for col in range(0, 64, 16):
            histogram, _ = np.histogram(angle[row:row + 16, col:col + 16], bins=8,
                                        range=(0, 180),
                                        weights=magnitude[row:row + 16, col:col + 16])
            features.extend(histogram)
    features = np.array(features)
    return features / (np.linalg.norm(features) + 1e-9)


def contour_texture_features(mask, gray):
    """mask: 0/255, gray: same size. Returns a fixed-length float32 vector."""
    binary = (mask > 127).astype(np.uint8) * 255
    if cv2.countNonZero(binary) < 50:                   # same rule as Person 3
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    x, y, w, h = cv2.boundingRect(binary)
    binary, gray = binary[y:y + h, x:x + w], gray[y:y + h, x:x + w]
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    code = eight_direction_chain_code(max(contours, key=cv2.contourArea))
    return np.hstack([code_histogram(code),
                      code_histogram(differential_chain_code(code)),
                      glcm_features(gray, binary), finger_features(binary),
                      grid_features(gray, binary)]).astype(np.float32)


def load_split(split):
    images = {os.path.splitext(os.path.basename(p))[0]: p
              for p in glob.glob(os.path.join(HERE, f"images_{split}", "**", "*.jpg"),
                                 recursive=True)}
    paths = sorted(glob.glob(os.path.join(MASK_DIR, split, "*", "*_mask.png")))
    if not paths or not images:
        raise SystemExit(f"{split}: {len(paths)} masks, {len(images)} images found")
    X, y, names = [], [], []
    for i, path in enumerate(paths, 1):
        name = os.path.basename(path)
        stem = name[:-len("_mask.png")]
        if stem not in images:
            raise SystemExit(f"No image for mask {name}")
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        gray = cv2.imread(images[stem], cv2.IMREAD_GRAYSCALE)
        if gray.shape != mask.shape:
            raise SystemExit(f"Size mismatch: {name} {mask.shape} vs {gray.shape}")
        X.append(contour_texture_features(mask, gray))
        y.append(os.path.basename(os.path.dirname(path)))
        names.append(name)
        if i % 2000 == 0:
            print(f"{split}: {i}/{len(paths)}")
    return np.array(X), np.array(y), np.array(names)


if __name__ == "__main__":
    if not os.path.isdir(MASK_DIR):
        with zipfile.ZipFile(os.path.join(HERE, "segmentation_masks_train_test.zip")) as z:
            z.extractall(MASK_DIR)
    data = {"feature_names": np.array(FEATURE_NAMES)}
    for split in ("train", "test"):
        X, y, names = load_split(split)
        data.update({f"X_{split}": X, f"y_{split}": y, f"names_{split}": names})
        print(split, X.shape, "| empty masks:", int((~X.any(axis=1)).sum()))
    np.savez_compressed(os.path.join(HERE, "contour_features.npz"), **data)
    print("saved contour_features.npz")