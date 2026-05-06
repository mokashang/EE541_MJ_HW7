# MLP on MNIST (NumPy from scratch)

A two-hidden-layer multilayer perceptron implemented end-to-end in NumPy —
no PyTorch, no TensorFlow, no scikit-learn. Forward pass, backprop,
softmax + cross-entropy, He / Xavier initialization, mini-batch SGD with
step-decayed learning rate, and the full training loop are all hand-rolled
so the implementation reads as a reference for what those frameworks
ultimately do.

## Architecture

| Layer    | Units | Activation       |
|----------|------:|------------------|
| Input    | 784   | —                |
| Hidden 1 | 256   | ReLU or Tanh     |
| Hidden 2 | 128   | ReLU or Tanh     |
| Output   |  10   | Softmax          |

## Training setup

| Setting | Value |
|---|---|
| Batch size | 100 |
| Epochs | 50 |
| Learning-rate schedule | ÷2 at epochs 20 and 40 |
| Initializer | He (ReLU) / Xavier (Tanh) |
| Regularization | None |
| Loss | Cross-entropy |

The notebook sweeps **2 activations × 3 initial learning rates** (six
configurations total), reports validation accuracy curves for each, then
retrains the best configuration on the full 60 000-sample training set
before reporting test-set accuracy.

## Headline result

**ReLU, initial LR = 0.10**, retrained on all 60 000 examples →
**test accuracy 98.04%** on the held-out 10 000 examples.

## Layout

```
data/
  mnist_traindata.hdf5    # (60000, 784) features + (60000, 10) one-hot labels
  mnist_testdata.hdf5     # (10000, 784) features + (10000, 10) one-hot labels

notebook/
  mlp_mnist.ipynb         # full implementation + sweeps + plots
  plots/                  # accuracy curves and sample-image figure
    sample_images.png
    relu_lr0.1_accuracy.png
    relu_lr0.05_accuracy.png
    relu_lr0.01_accuracy.png
    tanh_lr0.1_accuracy.png
    tanh_lr0.05_accuracy.png
    tanh_lr0.01_accuracy.png
    final_model_retraining.png
```

## Running

```bash
pip install numpy h5py matplotlib jupyter
jupyter notebook notebook/mlp_mnist.ipynb
```

Python 3.8+ is sufficient.
