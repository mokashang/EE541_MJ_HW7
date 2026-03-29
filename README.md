# EE541 Homework 7

**Name:** Mengjia Shang
**Student ID:** 7338151449

## Description

Implementation of a multilayer perceptron (MLP) trained from scratch using NumPy only (no PyTorch, scikit-learn, or other ML frameworks) for MNIST digit classification.

## Dependencies

- Python 3.8+
- numpy
- h5py
- matplotlib

## Repository Structure

```
README.md
mnist_traindata.hdf5
mnist_testdata.hdf5
q1/
    mlp_mnist.ipynb          # main notebook: implementation + training + plots
    plots/
        sample_images.png
        relu_lr0.1_accuracy.png
        relu_lr0.05_accuracy.png
        relu_lr0.01_accuracy.png
        tanh_lr0.1_accuracy.png
        tanh_lr0.05_accuracy.png
        tanh_lr0.01_accuracy.png
        final_model_retraining.png
```

## Problem 1 – MLP from Scratch

### Network Architecture

| Layer    | Units | Activation |
|----------|-------|------------|
| Input    | 784   | —          |
| Hidden 1 | 256   | ReLU / Tanh |
| Hidden 2 | 128   | ReLU / Tanh |
| Output   | 10    | Softmax    |

### Hyperparameters

| Setting | Value |
|---------|-------|
| Batch size | 100 |
| Epochs | 50 |
| Learning rate decay | ÷2 at epochs 20 and 40 |
| Initializer | He (ReLU) / Xavier (Tanh) |
| Regularization | None |

### Configurations Trained

6 configurations total (2 activations × 3 initial learning rates):

| Activation | Initial LR | Best Val Acc |
|---|---|---|
| ReLU | 0.10 | see notebook |
| ReLU | 0.05 | see notebook |
| ReLU | 0.01 | see notebook |
| Tanh | 0.10 | see notebook |
| Tanh | 0.05 | see notebook |
| Tanh | 0.01 | see notebook |

### Final Test Accuracy

Best configuration: **ReLU, lr = 0.10**
Retrained on all 60,000 samples → **Test accuracy: 98.04%**
