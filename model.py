# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""
Model architecture definitions for CNN face recognition on LFW dataset.
"""

import tensorflow.keras as keras
from keras.preprocessing.image import ImageDataGenerator


def build_face_cnn(input_shape=(50, 37, 1), num_classes=42, dropout_rate=0.75):
    """
    Build a custom CNN for face recognition using the Keras Sequential API.

    Architecture:
        - 4 convolutional layers (32 and 64 filters) with ReLU activation
        - 2 average pooling layers for spatial downsampling
        - Flatten layer followed by dropout regularization
        - Dense hidden layer (500 units) with dropout
        - Softmax output layer for multi-class classification

    Args:
        input_shape: Tuple specifying input dimensions (height, width, channels).
                     Default is (50, 37, 1) for grayscale LFW images at 0.4 resize.
        num_classes: Number of output classes (identities to recognize).
        dropout_rate: Fraction of units to drop during training. Higher values
                      (e.g. 0.75) help with small datasets; lower values (e.g. 0.2)
                      are better when using data augmentation.

    Returns:
        Compiled Keras Sequential model.
    """
    model = keras.models.Sequential([
        # Block 1: two conv layers followed by average pooling
        keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.AveragePooling2D((2, 2)),

        # Block 2: two conv layers followed by average pooling
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.AveragePooling2D((2, 2)),

        # Classifier head
        keras.layers.Flatten(),
        keras.layers.Dropout(dropout_rate),
        keras.layers.Dense(500, activation="relu"),
        keras.layers.Dropout(dropout_rate),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="nadam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def build_face_cnn_augmented(input_shape=(50, 37, 1), num_classes=42, dropout_rate=0.2):
    """
    Build a CNN variant optimized for use with data augmentation.

    Uses lower dropout rates and an additional intermediate dense layer,
    since augmentation itself acts as a regularizer.

    Args:
        input_shape: Tuple specifying input dimensions.
        num_classes: Number of output classes.
        dropout_rate: Dropout fraction (lower than the non-augmented variant).

    Returns:
        Compiled Keras Sequential model.
    """
    model = keras.models.Sequential([
        # Block 1
        keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.AveragePooling2D((2, 2)),

        # Block 2
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.AveragePooling2D((2, 2)),

        # Classifier head with extra dense layer
        keras.layers.Flatten(),
        keras.layers.Dropout(dropout_rate),
        keras.layers.Dense(500, activation="relu"),
        keras.layers.Dropout(dropout_rate),
        keras.layers.Dense(20, activation="relu"),
        keras.layers.Dropout(dropout_rate),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="nadam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def get_augmentation_generator():
    """
    Create an ImageDataGenerator with data augmentation transformations.

    Augmentation strategy:
        - Rotation up to 30 degrees
        - Width and height shifts up to 20%
        - Shear transformation up to 20%
        - Zoom up to 20%
        - Random horizontal flips
        - Nearest-neighbor fill for new pixels

    Returns:
        Configured ImageDataGenerator instance.
    """
    return ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )