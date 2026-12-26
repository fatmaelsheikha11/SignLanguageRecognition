"""Ablation on the TRAIN split only (GroupKFold on base image name)."""
import os

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
shape = np.load(os.path.join(HERE, "shape_features.npz"))
mine = np.load(os.path.join(HERE, "contour_features.npz"))
assert (shape["names_train"] == mine["names_train"]).all(), "row order differs"

X, S, y = mine["X_train"], shape["X_train"], shape["y_train"]
group_names = np.array([n.rsplit("_", 1)[0] for n in mine["feature_names"]])
base = np.array([n.replace("_mask.png", "").split("_")[0] for n in mine["names_train"]])
valid = S.any(axis=1)                  # empty masks are never used for training
folds = list(GroupKFold(n_splits=5).split(X, y, base))


def evaluate(parts):
    scores = []
    for train, val in folds:
        train = train[valid[train]]
        A, B = [], []
        for part in parts:
            data = S if part == "shape" else X[:, group_names == part]
            prep = StandardScaler()          # fitted on train only
            A.append(prep.fit_transform(data[train]))
            B.append(prep.transform(data[val]))
        A, B = np.hstack(A), np.hstack(B)
        model = SVC(C=10, cache_size=1000).fit(A, y[train])
        scores.append(model.score(B, y[val]))
    return np.mean(scores), np.std(scores)


mine_all = ["chain_abs", "chain_diff", "glcm", "fingers", "grid"]
experiments = ([[p] for p in ["shape"] + mine_all]
               + [["shape", p] for p in mine_all]
               + [["shape", "grid", "fingers"], ["shape"] + mine_all])

with open(os.path.join(HERE, "ablation_results.csv"), "w") as out:
    out.write("features,mean_accuracy,std\n")
    for parts in experiments:
        mean, std = evaluate(parts)
        name = "+".join(parts)
        print(f"{name:45s} {mean:.4f} +- {std:.4f}", flush=True)
        out.write(f"{name},{mean:.4f},{std:.4f}\n")
        out.flush()