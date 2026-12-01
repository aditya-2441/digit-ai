"""
explore.py - show the training data and watch the model learn.
Run:  python explore.py
Close each chart window to move on to the next one.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

digits = load_digits()
X, y = digits.images, digits.target

# ---------- 1. The raw data ----------
print("=" * 50)
print("THE DATASET")
print("=" * 50)
print(f"Number of images : {len(X)}")
print(f"Image size       : {X.shape[1]} x {X.shape[2]} pixels (= {X.shape[1] * X.shape[2]} numbers)")
print(f"Classes          : {[int(c) for c in sorted(set(y))]}")
print(f"Images per digit : {np.bincount(y).tolist()}")
print("\nWhat ONE image looks like to the computer (a handwritten", y[0], "):")
print(X[0].astype(int))
print("\nEach number is pixel darkness, 0 (white) to 16 (black).")

# ---------- 2. Picture grid of training examples ----------
fig, axes = plt.subplots(4, 10, figsize=(12, 5.5))
for digit in range(10):
    idx = np.where(y == digit)[0][:4]
    for row, i in enumerate(idx):
        axes[row, digit].imshow(X[i], cmap="gray_r")
        axes[row, digit].axis("off")
        if row == 0:
            axes[row, digit].set_title(f"label {digit}")
fig.suptitle("Training data: 4 examples of every digit (each is only 8x8 pixels)")
fig.tight_layout()
plt.show()

# ---------- 3. How it was trained ----------
X_train, X_test, y_train, y_test = train_test_split(
    X.reshape(-1, 64) / 16.0, y, test_size=0.25, stratify=y, random_state=42)
print("\n" + "=" * 50)
print("TRAINING")
print("=" * 50)
print(f"Training images: {len(X_train)}   Test images (hidden from model): {len(X_test)}")
print("Watch the loss (error) go DOWN as the model learns:\n")

model = MLPClassifier(hidden_layer_sizes=(96, 48), alpha=1e-3, max_iter=60,
                      random_state=42, verbose=True)
model.fit(X_train, y_train)

print(f"\nTrain accuracy: {model.score(X_train, y_train):.1%}")
print(f"Test accuracy : {model.score(X_test, y_test):.1%}  <- the number that matters")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(model.loss_curve_)
ax.set_xlabel("Training iteration (epoch)")
ax.set_ylabel("Loss (error)")
ax.set_title("Learning curve: error falls as the network learns")
fig.tight_layout()
plt.show()