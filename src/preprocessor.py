"""Preprocessing module for data normalization and reshaping."""

import numpy as np
from sklearn.model_selection import train_test_split


def preprocess_data(X_train, y_train, X_test, y_test, test_size=0.2, random_state=42):
    """
    Preprocess MNIST data: normalize pixel values and flatten images.
    
    Args:
        X_train (np.array): Training images (N, 28, 28)
        y_train (np.array): Training labels (N,)
        X_test (np.array): Test images (M, 28, 28)
        y_test (np.array): Test labels (M,)
        test_size (float): Proportion of data for validation. Default: 0.2
        random_state (int): Random seed for reproducibility. Default: 42
    
    Returns:
        dict: Preprocessed data with keys:
            - 'X_train': Flattened normalized training images
            - 'y_train': Training labels
            - 'X_val': Flattened normalized validation images
            - 'y_val': Validation labels
            - 'X_test': Flattened normalized test images
            - 'y_test': Test labels
    """
    # Step 1: Normalize pixel values from [0, 255] to [0, 1]
    X_train_norm = X_train.astype(np.float32) / 255.0
    X_test_norm = X_test.astype(np.float32) / 255.0
    
    # Step 2: Flatten images from (N, 28, 28) to (N, 784)
    X_train_flat = X_train_norm.reshape(X_train_norm.shape[0], -1)
    X_test_flat = X_test_norm.reshape(X_test_norm.shape[0], -1)
    
    # Step 3: Split training data into train and validation sets
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train_flat, y_train, test_size=test_size, random_state=random_state
    )
    
    print(f"Data preprocessing completed!")
    print(f"Training set: {X_train_split.shape} (was {X_train.shape})")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test_flat.shape} (was {X_test.shape})")
    print(f"Pixel values normalized: [0, 255] -> [0, 1]")
    print(f"Images flattened: (28, 28) -> (784,)")
    
    return {
        'X_train': X_train_split,
        'y_train': y_train_split,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test_flat,
        'y_test': y_test
    }


if __name__ == "__main__":
    # Test preprocessor
    from data_loader import load_mnist_data
    
    (X_train, y_train), (X_test, y_test) = load_mnist_data()
    data = preprocess_data(X_train, y_train, X_test, y_test)
