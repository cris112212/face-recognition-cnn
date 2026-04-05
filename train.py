# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""
Training script for CNN face recognition on the Labeled Faces in the Wild (LFW) dataset.

Supports two experimental setups:
  1. Minimum 25 examples per class (imbalanced, ~2588 images, 42 identities)
  2. Exactly 25 examples per class (balanced, 1050 images, 42 identities)

Each setup trains models with and without data augmentation.

Usage:
    python train.py                          # Run both setups
    python train.py --setup min25            # Only minimum-25 setup
    python train.py --setup exact25          # Only exactly-25 setup
    python train.py --no-augmentation        # Skip augmented training
"""

import argparse
import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from keras.utils import to_categorical
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split

from model import build_face_cnn, build_face_cnn_augmented, get_augmentation_generator
from evaluate import plot_training_history, plot_confusion_matrix, classification_report_summary


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_lfw_min25():
    """
    Load LFW dataset with at least 25 images per person (imbalanced).

    Returns:
        X, y, target_names, h, w
    """
    lfw = fetch_lfw_people(min_faces_per_person=25, resize=0.4)
    n_samples, h, w = lfw.images.shape

    print(f"[min25] Loaded {n_samples} images, {lfw.target_names.shape[0]} classes")
    print(f"  Image size: {h} x {w}")

    return lfw.data, lfw.target, lfw.target_names, h, w


def load_lfw_exact25():
    """
    Load LFW dataset with exactly 25 images per person (balanced).

    Returns:
        X, y, target_names, h, w
    """
    lfw = fetch_lfw_people(min_faces_per_person=25, resize=0.4)
    unique_labels = np.unique(lfw.target)

    selected_images = []
    selected_labels = []

    for label in unique_labels:
        label_indices = np.where(lfw.target == label)[0]
        selected_indices = label_indices[:25]
        selected_images.extend(lfw.images[selected_indices])
        selected_labels.extend(lfw.target[selected_indices])

    selected_images = np.array(selected_images)
    selected_labels = np.array(selected_labels)

    n_samples, h, w = selected_images.shape
    X = selected_images.reshape((n_samples, -1))

    print(f"[exact25] Loaded {n_samples} images, {lfw.target_names.shape[0]} classes")
    print(f"  Image size: {h} x {w}")

    return X, selected_labels, lfw.target_names, h, w


def prepare_splits(X, y, h, w):
    """
    Split data into train/validation/test sets and reshape for CNN input.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    X_trainval = X_trainval.reshape((len(X_trainval), h, w, 1))
    X_test = X_test.reshape((len(X_test), h, w, 1))

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=42
    )

    print(f"  Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# Training routines
# ---------------------------------------------------------------------------

def train_baseline(X_train, X_val, X_test, y_train, y_val, y_test,
                   target_names, num_classes, dropout_rate=0.75,
                   model_path="model_baseline.h5"):
    """
    Train the baseline CNN without data augmentation.
    """
    print(f"\n{'='*60}")
    print(f"Training baseline CNN (dropout={dropout_rate})")
    print(f"{'='*60}")

    input_shape = X_train.shape[1:]
    model = build_face_cnn(input_shape, num_classes, dropout_rate=dropout_rate)
    model.summary()

    y_train_cat = to_categorical(y_train, num_classes=num_classes)
    y_val_cat = to_categorical(y_val, num_classes=num_classes)

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=30, restore_best_weights=True
    )
    checkpoint = keras.callbacks.ModelCheckpoint(
        model_path, monitor="val_loss", save_best_only=True
    )

    history = model.fit(
        X_train, y_train_cat,
        epochs=300,
        batch_size=64,
        validation_data=(X_val, y_val_cat),
        callbacks=[early_stop, checkpoint],
    )

    # Evaluate
    model = keras.models.load_model(model_path)
    pred = model.predict(X_test)
    y_pred = np.argmax(pred, axis=1)

    plot_training_history(history)
    plot_confusion_matrix(y_test, y_pred, target_names)
    classification_report_summary(y_test, y_pred, target_names)

    return model, history


def train_with_augmentation(X_train, X_val, X_test, y_train, y_val, y_test,
                            target_names, num_classes, dropout_rate=0.2,
                            model_path="model_augmented.h5"):
    """
    Train the CNN with data augmentation.
    """
    print(f"\n{'='*60}")
    print(f"Training CNN with data augmentation (dropout={dropout_rate})")
    print(f"{'='*60}")

    input_shape = X_train.shape[1:]
    model = build_face_cnn_augmented(input_shape, num_classes, dropout_rate=dropout_rate)
    model.summary()

    y_train_cat = to_categorical(y_train, num_classes=num_classes)
    y_val_cat = to_categorical(y_val, num_classes=num_classes)

    # Create augmented data generators
    aug_gen = get_augmentation_generator()
    batch_size = 50

    train_gen = aug_gen.flow(X_train, y_train_cat, batch_size=batch_size)
    val_gen = aug_gen.flow(X_val, y_val_cat, batch_size=batch_size)

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=30, restore_best_weights=True
    )
    checkpoint = keras.callbacks.ModelCheckpoint(
        model_path, monitor="val_loss", save_best_only=True
    )

    steps_per_epoch = max(1, len(X_train) // batch_size)
    validation_steps = max(1, len(X_val) // batch_size)

    history = model.fit(
        train_gen,
        epochs=1000,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        callbacks=[early_stop, checkpoint],
    )

    # Evaluate
    model = keras.models.load_model(model_path)
    pred = model.predict(X_test)
    y_pred = np.argmax(pred, axis=1)

    plot_training_history(history)
    plot_confusion_matrix(y_test, y_pred, target_names)
    classification_report_summary(y_test, y_pred, target_names)

    return model, history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_setup(setup_name, load_fn, args):
    """Run all training experiments for a given data setup."""
    print(f"\n{'#'*60}")
    print(f"  Setup: {setup_name}")
    print(f"{'#'*60}")

    X, y, target_names, h, w = load_fn()
    num_classes = len(target_names)
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_splits(X, y, h, w)

    # Baseline (no augmentation)
    train_baseline(
        X_train, X_val, X_test, y_train, y_val, y_test,
        target_names, num_classes,
        model_path=f"model_{setup_name}_baseline.h5",
    )

    # With data augmentation
    if not args.no_augmentation:
        train_with_augmentation(
            X_train, X_val, X_test, y_train, y_val, y_test,
            target_names, num_classes,
            model_path=f"model_{setup_name}_augmented.h5",
        )


def main():
    parser = argparse.ArgumentParser(
        description="Train CNN face recognition models on LFW dataset"
    )
    parser.add_argument(
        "--setup",
        choices=["min25", "exact25", "both"],
        default="both",
        help="Which data setup to run (default: both)",
    )
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Skip data augmentation experiments",
    )
    args = parser.parse_args()

    # Configure GPU memory growth if available
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU(s) available: {[g.name for g in gpus]}")
    else:
        print("No GPU detected, training on CPU")

    if args.setup in ("min25", "both"):
        run_setup("min25", load_lfw_min25, args)

    if args.setup in ("exact25", "both"):
        run_setup("exact25", load_lfw_exact25, args)

    print("\nTraining complete.")


if __name__ == "__main__":
    main()