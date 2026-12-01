"""
Digit AI v2: MNIST edition (28x28 pixels, 70,000 images)
--------------------------------------------------------
Run:        python train_mnist.py
Needs internet the FIRST time (downloads MNIST, ~15 MB, then caches it).
Takes a few minutes to train. Creates app_mnist.html, model_mnist.json,
confusion_matrix_mnist.png.

Offline check of the pipeline (uses fake 28x28 data, NOT real MNIST):
            python train_mnist.py --smoke-test
"""
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

SMOKE = "--smoke-test" in sys.argv


def load_data():
    if SMOKE:
        # Stand-in data: upscale the small digits dataset to 28x28 (for testing code only)
        from sklearn.datasets import load_digits
        from scipy.ndimage import zoom
        d = load_digits()
        X = np.array([zoom(img, 3.5, order=1)[:28, :28] for img in d.images]) / 16 * 255
        X = X.reshape(len(X), -1)
        y = d.target
        n = int(len(X) * 0.75)
        return X[:n], y[:n], X[n:], y[n:]
    from sklearn.datasets import fetch_openml
    print("Loading MNIST (first run downloads it, please wait)...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    X, y = mnist.data, mnist.target.astype(int)
    return X[:60000], y[:60000], X[60000:], y[60000:]   # standard MNIST split


def main():
    X_train, y_train, X_test, y_test = load_data()
    print(f"Train: {len(X_train)} images   Test: {len(X_test)} images   Pixels per image: {X_train.shape[1]}")
    Xtr, Xte = X_train / 255.0, X_test / 255.0

    model = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                          alpha=1e-4, max_iter=20 if SMOKE else 30,
                          early_stopping=True, n_iter_no_change=4,
                          random_state=42, verbose=True)
    model.fit(Xtr, y_train)

    pred = model.predict(Xte)
    acc = accuracy_score(y_test, pred)
    print(f"\nTest accuracy: {acc:.4f}\n")
    print(classification_report(y_test, pred, digits=3))

    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"MNIST confusion matrix (test accuracy {acc:.1%})")
    fig.tight_layout()
    fig.savefig("confusion_matrix_mnist.png", dpi=130)

    weights = {
        "W": [w.round(4).tolist() for w in model.coefs_],
        "b": [b.round(4).tolist() for b in model.intercepts_],
    }
    with open("model_mnist.json", "w") as f:
        json.dump(weights, f)

    with open("app_mnist_template.html") as f:
        html = f.read()
    html = html.replace("__MODEL_JSON__", json.dumps(weights))
    html = html.replace("__ACC__", f"{acc:.1%}")
    out = "app_mnist_SMOKETEST.html" if SMOKE else "app_mnist.html"
    with open(out, "w") as f:
        f.write(html)
    print(f"Saved: {out}, model_mnist.json, confusion_matrix_mnist.png")


if __name__ == "__main__":
    main()