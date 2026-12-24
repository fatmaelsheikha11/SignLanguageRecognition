"""Person 4: ORB (Week 11) + Bag of Visual Words -> orb_features.npz"""
import glob
import os

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = 100
# smaller borders/patches than the defaults, because our hands are small
orb = cv2.ORB_create(nfeatures=200, edgeThreshold=8, patchSize=15, fastThreshold=10)


def orb_descriptors(mask, gray):
    binary = (mask > 127).astype(np.uint8) * 255
    none = np.zeros((0, 32), np.uint8)
    if cv2.countNonZero(binary) < 50:
        return none
    x, y, w, h = cv2.boundingRect(binary)
    hand = cv2.bitwise_and(gray, gray, mask=binary)[y:y + h, x:x + w]
    scale = 160 / max(w, h)
    hand = cv2.resize(hand, None, fx=scale, fy=scale)
    hand = cv2.copyMakeBorder(hand, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=0)
    _, descriptors = orb.detectAndCompute(hand, None)
    return none if descriptors is None else descriptors


def load_split(split):
    images = {os.path.splitext(os.path.basename(p))[0]: p
              for p in glob.glob(os.path.join(HERE, f"images_{split}", "**", "*.jpg"),
                                 recursive=True)}
    paths = sorted(glob.glob(os.path.join(HERE, "segmentation_masks", split, "*", "*_mask.png")))
    descriptors, y, names = [], [], []
    for i, path in enumerate(paths, 1):
        name = os.path.basename(path)
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        gray = cv2.imread(images[name[:-len("_mask.png")]], cv2.IMREAD_GRAYSCALE)
        descriptors.append(orb_descriptors(mask, gray))
        y.append(os.path.basename(os.path.dirname(path)))
        names.append(name)
        if i % 2000 == 0:
            print(f"{split}: {i}/{len(paths)}", flush=True)
    return descriptors, np.array(y), np.array(names)


def bits(descriptors):
    return np.unpackbits(descriptors, axis=1).astype(np.float32)   # 32 bytes -> 256 bits


def build_vocabulary(descriptors):
    stacked = np.vstack(descriptors)
    rng = np.random.default_rng(42)
    pick = rng.choice(len(stacked), min(len(stacked), 100_000), replace=False)
    return MiniBatchKMeans(n_clusters=min(WORDS, len(pick)), batch_size=2048,
                           n_init=3, random_state=42).fit(bits(stacked[pick]))


def histograms(descriptors, kmeans):
    H = np.zeros((len(descriptors), WORDS), np.float32)
    for i, d in enumerate(descriptors):
        if len(d):
            H[i] = np.bincount(kmeans.predict(bits(d)), minlength=WORDS) / len(d)
    return H


if __name__ == "__main__":
    train_d, y_train, names_train = load_split("train")
    test_d, y_test, names_test = load_split("test")
    print("median keypoints per image:", np.median([len(d) for d in train_d]))

    shape = np.load(os.path.join(HERE, "shape_features.npz"))
    assert (shape["names_train"] == names_train).all(), "row order differs"
    S = shape["X_train"]
    valid = S.any(axis=1)
    base = np.array([n.replace("_mask.png", "").split("_")[0] for n in names_train])

    # ablation on TRAIN only; the vocabulary is rebuilt inside every fold
    scores = {"orb": [], "shape+orb": []}
    for train, val in GroupKFold(n_splits=5).split(S, y_train, base):
        train = train[valid[train]]
        kmeans = build_vocabulary([train_d[i] for i in train])
        A = histograms([train_d[i] for i in train], kmeans)
        B = histograms([train_d[i] for i in val], kmeans)
        for name, (a, b) in {"orb": (A, B),
                             "shape+orb": (np.hstack([S[train], A]),
                                           np.hstack([S[val], B]))}.items():
            scaler = StandardScaler().fit(a)
            model = SVC(C=10, cache_size=1000).fit(scaler.transform(a), y_train[train])
            scores[name].append(model.score(scaler.transform(b), y_train[val]))
        print("fold done", flush=True)
    for name, values in scores.items():
        print(f"{name:12s} {np.mean(values):.4f} +- {np.std(values):.4f}")

    # final file: vocabulary from all training images, never from test
    kmeans = build_vocabulary([d for d, ok in zip(train_d, valid) if ok])
    np.savez_compressed(
        os.path.join(HERE, "orb_features.npz"),
        feature_names=np.array([f"orb_{i}" for i in range(WORDS)]),
        X_train=histograms(train_d, kmeans), y_train=y_train, names_train=names_train,
        X_test=histograms(test_d, kmeans), y_test=y_test, names_test=names_test)
    print("saved orb_features.npz")
