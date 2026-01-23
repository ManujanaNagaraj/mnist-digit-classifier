"""Data loader module for MNIST dataset using Scikit-Learn built-in digits."""

import os
import numpy as np
from sklearn.datasets import load_digits


def load_mnist_data(data_path="data"):
    """
    Load small digits dataset from Scikit-Learn.
    
    This is a built-in dataset (1797 samples of 8x8 digits) that 
    doesn't require a network connection to download.
    
    Args:
        data_path (str): Path to store dataset metadata. Default: 'data'
    
    Returns:
        tuple: (X_train, y_train), (X_test, y_test)
            - X_train: Training images (N, 8, 8)
            - y_train: Training labels (N,)
            - X_test: Test images (M, 8, 8)
            - y_test: Test labels (M,)
    """
    # Create data directory if it doesn't exist
    os.makedirs(data_path, exist_ok=True)
    
    print("Loading built-in digits dataset...")
    digits = load_digits()
    
    X, y = digits.images, digits.target
    
    # Split into 80/20 train/test
    num_samples = len(X)
    split_idx = int(num_samples * 0.8)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Dataset loaded successfully!")
    print(f"Training set: {X_train.shape} images")
    print(f"Test set: {X_test.shape} images")
    print(f"Number of classes: {len(np.unique(y_train))}")
    
    return (X_train, y_train), (X_test, y_test)


if __name__ == "__main__":
    # Test data loader
    (X_train, y_train), (X_test, y_test) = load_mnist_data()
