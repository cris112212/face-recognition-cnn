# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""
Evaluation utilities for CNN face recognition on LFW dataset.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


def plot_training_history(history, save_path=None):
    """
    Plot training and validation accuracy/loss curves.

    Args:
        history: Keras History object returned by model.fit().
        save_path: Optional file path to save the figure. If None, displays interactively.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy curves
    ax1.plot(history.history["accuracy"], label="Train")
    ax1.plot(history.history["val_accuracy"], label="Validation")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss curves
    ax2.plot(history.history["loss"], label="Train")
    ax2.plot(history.history["val_loss"], label="Validation")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curves saved to {save_path}")
    else:
        plt.show()


def plot_confusion_matrix(y_true, y_pred, target_names, save_path=None):
    """
    Plot a confusion matrix heatmap.

    Args:
        y_true: Array of true labels (integer-encoded).
        y_pred: Array of predicted labels (integer-encoded).
        target_names: List of class names for axis labels.
        save_path: Optional file path to save the figure.
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="BuPu",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()

    # Print summary statistics
    total = cm.sum()
    correct = np.trace(cm)
    errors = total - correct
    print(f"\nTotal predictions: {total}")
    print(f"Correct: {correct} | Errors: {errors}")
    print(f"Accuracy: {correct / total:.4f}")

    return cm


def classification_report_summary(y_true, y_pred, target_names):
    """
    Print a full classification report with per-class precision, recall, and F1-score.

    Args:
        y_true: Array of true labels (integer-encoded).
        y_pred: Array of predicted labels (integer-encoded).
        target_names: List of class names.

    Returns:
        The classification report as a string.
    """
    report = classification_report(y_true, y_pred, target_names=target_names)
    print("Classification Report")
    print("=" * 70)
    print(report)
    return report


def show_sample_predictions(images, y_true, y_pred, target_names, n_samples=16):
    """
    Display a grid of sample predictions showing correct and incorrect classifications.

    Args:
        images: Array of test images with shape (n, height, width, 1).
        y_true: True labels (integer-encoded).
        y_pred: Predicted labels (integer-encoded).
        target_names: List of class names.
        n_samples: Number of samples to display.
    """
    n_cols = 4
    n_rows = (n_samples + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))

    indices = np.random.choice(len(y_true), size=n_samples, replace=False)

    for i, (ax, idx) in enumerate(zip(axes.flat, indices)):
        img = images[idx].squeeze()
        true_label = target_names[y_true[idx]]
        pred_label = target_names[y_pred[idx]]
        is_correct = y_true[idx] == y_pred[idx]

        ax.imshow(img, cmap="gray")
        color = "green" if is_correct else "red"
        ax.set_title(f"True: {true_label}\nPred: {pred_label}", fontsize=7, color=color)
        ax.axis("off")

    # Hide any unused subplots
    for ax in axes.flat[n_samples:]:
        ax.axis("off")

    plt.suptitle("Sample Predictions (green=correct, red=incorrect)", fontsize=12)
    plt.tight_layout()
    plt.show()