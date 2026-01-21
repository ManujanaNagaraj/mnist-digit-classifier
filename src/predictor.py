"""Prediction module for classifying new digit images."""

import numpy as np
import matplotlib.pyplot as plt


def predict_digit(model, image):
    """
    Predict the digit class for a single image.
    
    Args:
        model: Trained sklearn model
        image (np.array): Single digit image (28, 28) or flattened (784,)
    
    Returns:
        tuple: (predicted_digit, confidence_scores)
            - predicted_digit: Predicted class (0-9)
            - confidence_scores: Prediction probability for each class
    """
    # Handle both 2D and 1D input
    if image.ndim == 2:
        image_flat = image.reshape(1, -1)
    else:
        image_flat = image.reshape(1, -1)
    
    # Normalize pixel values if needed
    if image_flat.max() > 1.0:
        image_flat = image_flat.astype(np.float32) / 255.0
    
    # Get prediction and probability
    prediction = model.predict(image_flat)[0]
    
    # Get probability estimates (confidence)
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(image_flat)[0]
    else:
        # For models without predict_proba, create confidence array
        probabilities = np.zeros(10)
        probabilities[prediction] = 1.0
    
    return int(prediction), probabilities


def predict_batch(model, images):
    """
    Predict digits for a batch of images.
    
    Args:
        model: Trained sklearn model
        images (np.array): Batch of images (N, 28, 28) or (N, 784)
    
    Returns:
        tuple: (predictions, probabilities)
            - predictions: Array of predicted digits
            - probabilities: Probability array (N, 10)
    """
    # Flatten if needed
    if images.ndim == 3:
        images_flat = images.reshape(images.shape[0], -1)
    else:
        images_flat = images
    
    # Normalize if needed
    if images_flat.max() > 1.0:
        images_flat = images_flat.astype(np.float32) / 255.0
    
    predictions = model.predict(images_flat)
    
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(images_flat)
    else:
        probabilities = np.zeros((images_flat.shape[0], 10))
        for i, pred in enumerate(predictions):
            probabilities[i, pred] = 1.0
    
    return predictions, probabilities


def visualize_prediction(image, predicted_digit, probabilities, true_digit=None):
    """
    Visualize a prediction with confidence scores.
    
    Args:
        image (np.array): Input image (28, 28)
        predicted_digit (int): Predicted class
        probabilities (np.array): Confidence scores for each class
        true_digit (int, optional): True label if known
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    # Display image
    axes[0].imshow(image.reshape(28, 28), cmap='gray')
    axes[0].set_title('Input Image', fontsize=12, weight='bold')
    axes[0].axis('off')
    
    # Add prediction text
    if true_digit is not None:
        title_text = f'Predicted: {predicted_digit}'
        if predicted_digit == true_digit:
            axes[0].text(14, -2, title_text + ' ✓', ha='center', fontsize=11, 
                        color='green', weight='bold')
        else:
            axes[0].text(14, -2, title_text + f' (True: {true_digit}) ✗', ha='center',
                        fontsize=11, color='red', weight='bold')
    else:
        axes[0].text(14, -2, f'Predicted: {predicted_digit}', ha='center',
                    fontsize=11, weight='bold')
    
    # Display confidence scores
    colors = ['green' if i == predicted_digit else 'skyblue' for i in range(10)]
    axes[1].barh(range(10), probabilities, color=colors, edgecolor='black')
    axes[1].set_yticks(range(10))
    axes[1].set_xlabel('Confidence', fontsize=11, weight='bold')
    axes[1].set_ylabel('Digit', fontsize=11, weight='bold')
    axes[1].set_title('Prediction Confidence', fontsize=12, weight='bold')
    axes[1].set_xlim([0, 1])
    axes[1].invert_yaxis()
    
    # Add value labels
    for i, prob in enumerate(probabilities):
        axes[1].text(prob, i, f' {prob:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    return fig


def visualize_batch_predictions(images, predictions, probabilities, true_labels=None, num_display=10):
    """
    Visualize predictions for a batch of images.
    
    Args:
        images (np.array): Batch of images (N, 28, 28)
        predictions (np.array): Predicted digits (N,)
        probabilities (np.array): Confidence scores (N, 10)
        true_labels (np.array, optional): True labels
        num_display (int): Number of images to display
    """
    num_display = min(num_display, len(images))
    fig, axes = plt.subplots(num_display, 2, figsize=(8, 4*num_display))
    
    if num_display == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_display):
        image = images[idx]
        pred = predictions[idx]
        probs = probabilities[idx]
        
        # Display image
        axes[idx, 0].imshow(image.reshape(28, 28), cmap='gray')
        
        if true_labels is not None:
            true_label = true_labels[idx]
            is_correct = pred == true_label
            axes[idx, 0].set_title(
                f'Pred: {pred}, True: {true_label} {"✓" if is_correct else "✗"}',
                fontsize=10, color='green' if is_correct else 'red', weight='bold'
            )
        else:
            axes[idx, 0].set_title(f'Predicted: {pred}', fontsize=10, weight='bold')
        
        axes[idx, 0].axis('off')
        
        # Display confidence
        colors = ['green' if i == pred else 'skyblue' for i in range(10)]
        axes[idx, 1].barh(range(10), probs, color=colors, edgecolor='black')
        axes[idx, 1].set_yticks(range(10))
        axes[idx, 1].set_xlim([0, 1])
        axes[idx, 1].set_xlabel('Confidence', fontsize=9)
        axes[idx, 1].invert_yaxis()
    
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    # Test predictor
    from data_loader import load_mnist_data
    from preprocessor import preprocess_data
    from model import load_model
    
    (X_train, y_train), (X_test, y_test) = load_mnist_data()
    data = preprocess_data(X_train, y_train, X_test, y_test)
    
    model = load_model()
    
    # Test single prediction
    image = X_test[0].reshape(28, 28)
    pred, probs = predict_digit(model, image)
    print(f"Prediction: {pred}")
    print(f"Confidence: {probs}")
    
    # Test batch prediction
    predictions, probabilities = predict_batch(model, X_test[:5])
    print(f"Batch predictions: {predictions}")
