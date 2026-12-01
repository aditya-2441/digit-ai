"""
Handwritten Digit Recognizer
----------------------------
1. Loads the 8x8 handwritten digits dataset (1,797 samples).
2. Augments the training set (random shifts / zooms / noise) so the model
   copes with real, messy hand-drawn input and not only the tidy dataset.
3. Trains a small neural network (MLP) with scikit-learn.
4. Evaluates on a held-out test set and saves a confusion matrix.
5. Exports the trained weights into a single self-contained HTML app
   (app.html) where you draw digits and the network predicts live.

Run:  python train.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import shift, zoom
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

RNG = np.random.default_rng(42)


def augment(img):
    """Randomly zoom, shift and add noise to one 8x8 image (values 0..16)."""
    out = img.copy()
    z = RNG.uniform(0.8, 1.15)
    zoomed = zoom(out, z, order=1)
    canvas = np.zeros((8, 8))
    h, w = zoomed.shape
    if h >= 8:  # crop centre
        o = (h - 8) // 2
        canvas = zoomed[o:o + 8, o:o + 8]
    else:       # pad centre
        o = (8 - h) // 2
        canvas[o:o + h, o:o + w] = zoomed
    canvas = shift(canvas, RNG.integers(-1, 2, size=2), order=0, mode="constant")
    canvas = canvas + RNG.normal(0, 0.7, canvas.shape)
    return np.clip(canvas, 0, 16)


def main():
    digits = load_digits()
    X, y = digits.images, digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    # Augment training data only (never the test set!)
    aug = [augment(img) for img in X_train for _ in range(6)]
    aug_y = np.repeat(y_train, 6)
    Xtr = np.concatenate([X_train, np.array(aug)]).reshape(-1, 64) / 16.0
    ytr = np.concatenate([y_train, aug_y])
    Xte = X_test.reshape(-1, 64) / 16.0

    print(f"Training samples (after augmentation): {len(Xtr)}")
    model = MLPClassifier(hidden_layer_sizes=(96, 48), activation="relu",
                          alpha=1e-3, max_iter=300, early_stopping=True,
                          random_state=42)
    model.fit(Xtr, ytr)

    pred = model.predict(Xte)
    acc = accuracy_score(y_test, pred)
    print(f"\nTest accuracy: {acc:.4f}\n")
    print(classification_report(y_test, pred, digits=3))

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, cmap="Blues",
                                            colorbar=False)
    ax.set_title(f"Confusion matrix (test accuracy {acc:.1%})")
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=130)

    # Sample predictions
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
    for ax, img, t, p in zip(axes.ravel(), X_test, y_test, pred):
        ax.imshow(img, cmap="gray_r")
        ax.set_title(f"pred {p}", color="green" if p == t else "red", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("sample_predictions.png", dpi=130)

    # Export weights for the browser
    weights = {
        "W": [w.round(5).tolist() for w in model.coefs_],
        "b": [b.round(5).tolist() for b in model.intercepts_],
        "accuracy": round(float(acc), 4),
    }
    with open("model.json", "w") as f:
        json.dump(weights, f)

    with open("app_template.html") as f:
        html = f.read()
    html = html.replace("__MODEL_JSON__", json.dumps(weights))
    html = html.replace("__ACC__", f"{acc:.1%}")
    with open("app.html", "w") as f:
        f.write(html)
    print("Saved: model.json, app.html, confusion_matrix.png, sample_predictions.png")


if __name__ == "__main__":
    main()
