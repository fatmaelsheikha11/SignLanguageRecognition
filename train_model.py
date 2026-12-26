import os

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))


def load(split):
    blocks, names, labels = [], None, None
    for file in ("shape_features.npz", "contour_features.npz"):
        data = np.load(os.path.join(HERE, file))
        if names is not None:
            assert np.array_equal(names, data[f"names_{split}"]), "row order differs"
        names, labels = data[f"names_{split}"], data[f"y_{split}"]
        blocks.append(np.nan_to_num(data[f"X_{split}"], posinf=0.0, neginf=0.0))
    return np.hstack(blocks), labels


if __name__ == "__main__":
    X_train, y_train = load("train")
    X_test, y_test = load("test")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=50, gamma=0.001, cache_size=1000)),
    ])
    model.fit(X_train, y_train)

    print(f"Test accuracy: {accuracy_score(y_test, model.predict(X_test)) * 100:.2f}%")
    joblib.dump(model, os.path.join(HERE, "model.joblib"), compress=3)
    print("Saved model.joblib")
