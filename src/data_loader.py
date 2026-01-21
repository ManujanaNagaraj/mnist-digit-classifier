"""Data loader module for MNIST dataset."""

import os
import numpy as np
from tensorflow import keras


def load_mnist_data(data_path="data"):
    """
    Load MNIST dataset from TensorFlow/Keras.
    
    Args:
        data_path (str): Path to store dataset. Default: 'data'
    
    Returns:
        tuple: (X_train, y_train), (X_test, y_test)
            - X_train: Training images (60,000, 28, 28)
            - y_train: Training labels (60,000,)
            - X_test: Test images (10,000, 28, 28)
            - y_test: Test labels (10,000,)
    """
    # Create data directory if it doesn't exist
    os.makedirs(data_path, exist_ok=True)
    
    # Load dataset from Keras
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    
    print(f"Dataset loaded successfully!")
    print(f"Training set: {X_train.shape} images with labels shape {y_train.shape}")
    print(f"Test set: {X_test.shape} images with labels shape {y_test.shape}")
    print(f"Number of classes: {len(np.unique(y_train))}")
    print(f"Pixel value range: [{X_train.min()}, {X_train.max()}]")
    
    return (X_train, y_train), (X_test, y_test)


if __name__ == "__main__":
    # Test data loader
    (X_train, y_train), (X_test, y_test) = load_mnist_data()
