# Digit AI: draw a number, a neural network reads it

A complete ML project: data → augmentation → training → evaluation → deployment as a browser app.

## Quick start
```bash
pip install scikit-learn scipy matplotlib numpy
python train.py        # trains, evaluates, regenerates app.html
```
Then open `app.html` in any browser (no server, no internet needed) and draw a digit.

## How it works
| Step | What happens |
|------|--------------|
| Data | scikit-learn's 8×8 handwritten digits (1,797 images) |
| Split | 75% train / 25% test, stratified. Test set is never augmented. |
| Augmentation | Random zoom (0.8–1.15×), ±1 px shifts and Gaussian noise, 6 variants per image. This is what makes the model tolerate messy, off-center drawings. |
| Model | MLP: 64 → 96 → 48 → 10 (ReLU, L2 regularization, early stopping) |
| Result | **97.1% test accuracy** (see `confusion_matrix.png`) |
| Deployment | Weights exported to JSON and embedded in `app.html`; the forward pass is ~20 lines of JavaScript |

The browser preprocessing mirrors the dataset: it crops your drawing to its bounding box, fits it into a 6×6 region centered in an 8×8 grid, and stretches contrast. The "what the network sees" box shows the result.

## Files
- `train.py`: the full ML pipeline
- `app_template.html`: UI + JS inference (weights are injected by `train.py`)
- `app.html`: the finished standalone app
- `model.json`: exported weights
- `confusion_matrix.png`, `sample_predictions.png`: evaluation visuals

## Ideas to extend
- Swap in MNIST (28×28) with a small CNN for higher accuracy on real handwriting
- Add a "teach it" button: collect your own drawings and retrain
- Compare against SVM / Random Forest / k-NN on the same split
