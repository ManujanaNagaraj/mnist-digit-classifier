"""Model training module using baseline Logistic Regression."""

import joblib
from sklearn.linear_model import LogisticRegression


def train_model(X_train, y_train, max_iter=100, random_state=42):
    """
    Train a Logistic Regression classifier on MNIST data.
    
    This is a baseline model that works well for simple classification
    tasks and provides a good balance between speed and performance.
    
    Args:
        X_train (np.array): Training features (N, 784) - flattened images
        y_train (np.array): Training labels (N,)
        max_iter (int): Maximum number of iterations. Default: 100
        random_state (int): Random seed for reproducibility. Default: 42
    
    Returns:
        sklearn.linear_model.LogisticRegression: Trained model
    """
    print(f"Training Logistic Regression classifier (max_iter={max_iter})...")
    
    # Initialize model
    model = LogisticRegression(
        max_iter=max_iter,
        multi_class='multinomial',
        solver='lbfgs',
        random_state=random_state,
        n_jobs=1,  # Avoid multi-processing to bypass potential Windows issues
        verbose=1
    )
    
    # Train model
    model.fit(X_train, y_train)
    
    print(f"✓ Model training completed!")
    print(f"  - Classes: {model.classes_}")
    print(f"  - Number of features: {model.n_features_in_}")
    
    return model


def save_model(model, filepath='data/mnist_model.pkl'):
    """
    Save trained model to disk using joblib.
    
    Args:
        model: Trained sklearn model
        filepath (str): Path to save model. Default: 'data/mnist_model.pkl'
    """
    joblib.dump(model, filepath)
    print(f"✓ Model saved to {filepath}")


def load_model(filepath='data/mnist_model.pkl'):
    """
    Load trained model from disk.
    
    Args:
        filepath (str): Path to model file. Default: 'data/mnist_model.pkl'
    
    Returns:
        sklearn model: Loaded trained model
    """
    model = joblib.load(filepath)
    print(f"✓ Model loaded from {filepath}")
    return model


if __name__ == "__main__":
    # Test model training
    from data_loader import load_mnist_data
    from preprocessor import preprocess_data
    
    (X_train, y_train), (X_test, y_test) = load_mnist_data()
    data = preprocess_data(X_train, y_train, X_test, y_test)
    
    model = train_model(data['X_train'], data['y_train'])
    save_model(model)
