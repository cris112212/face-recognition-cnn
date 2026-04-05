# Face Recognition CNN on Labeled Faces in the Wild

Multi-class face recognition system using a custom Convolutional Neural Network built from scratch with Keras/TensorFlow. The model identifies 42 individuals from the [Labeled Faces in the Wild (LFW)](http://vis-www.cs.umass.edu/lfw/) dataset.

## Problem

Classifying face images across 42 identities is challenging due to limited training samples per person, high intra-class variation (lighting, pose, expression), and class imbalance. The project explores how data augmentation and dropout regularization address these challenges.

## CNN Architecture

Custom Sequential CNN built from scratch (no transfer learning):

```
Input (50 x 37 x 1, grayscale)
  -> Conv2D(32, 3x3, ReLU) -> Conv2D(32, 3x3, ReLU) -> AveragePooling2D(2x2)
  -> Conv2D(64, 3x3, ReLU) -> Conv2D(64, 3x3, ReLU) -> AveragePooling2D(2x2)
  -> Flatten -> Dropout -> Dense(500, ReLU) -> Dropout -> Dense(42, Softmax)
```

- Optimizer: Nadam
- Loss: Categorical cross-entropy
- Regularization: Dropout (0.75 without augmentation, 0.2 with augmentation)
- Callbacks: EarlyStopping (patience=30) and ModelCheckpoint

## Data Augmentation Strategy

Applied via Keras `ImageDataGenerator` to increase training set diversity:

| Transformation    | Range  |
|-------------------|--------|
| Rotation          | +/- 30 degrees |
| Width shift       | +/- 20% |
| Height shift      | +/- 20% |
| Shear             | 20%    |
| Zoom              | +/- 20% |
| Horizontal flip   | Yes    |
| Fill mode         | Nearest |

## Experimental Setups

### Setup 1: Minimum 25 images per class (imbalanced)

~2588 images across 42 identities with natural class imbalance.

| Model                        | Test Accuracy |
|------------------------------|---------------|
| CNN (no dropout)             | ~46%          |
| CNN + Dropout (0.5)          | ~46%          |
| CNN + Dropout (0.75)         | ~77%          |
| CNN + Augmentation + Dropout | **~80%**      |

### Setup 2: Exactly 25 images per class (balanced)

1050 images (25 per identity), testing with severely limited data.

| Model                        | Test Accuracy |
|------------------------------|---------------|
| CNN (no dropout)             | ~34%          |
| CNN + Dropout (0.65)         | ~50%          |
| CNN + Augmentation + Dropout | **~56%**      |

Data augmentation consistently improved generalization in both setups. With more training data (Setup 1), the model reached ~80% accuracy. The balanced but smaller dataset (Setup 2) was significantly harder, highlighting the importance of training set size for deep learning.

## Project Structure

```
face-recognition-cnn/
  model.py          - CNN architecture definitions and augmentation config
  train.py          - Training script with CLI for both experimental setups
  evaluate.py       - Evaluation utilities (plots, confusion matrix, reports)
  requirements.txt  - Python dependencies
  notebooks/        - Original exploration notebook
```

## How to Run

The LFW dataset downloads automatically via scikit-learn on first run.

```bash
# Install dependencies
pip install -r requirements.txt

# Run both experimental setups (min 25 and exactly 25 per class)
python train.py

# Run only the imbalanced setup
python train.py --setup min25

# Run only the balanced setup
python train.py --setup exact25

# Skip data augmentation experiments
python train.py --no-augmentation
```

## Tech Stack

- **TensorFlow / Keras** - CNN model building and training
- **scikit-learn** - Dataset loading, train/test splitting, evaluation metrics
- **NumPy** - Array operations and data manipulation
- **Matplotlib / Seaborn** - Training curves and confusion matrix visualization
