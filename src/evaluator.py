"""Model evaluation module with metrics and analysis."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance on test data.
    
    Args:
        model: Trained sklearn model
        X_test (np.array): Test features (M, 784)
        y_test (np.array): Test labels (M,)
    
    Returns:
        dict: Evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Print summary
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("="*50 + "\n")
    
    return {
        'y_pred': y_pred,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def print_classification_report(y_test, y_pred):
    """
    Print detailed classification report for each digit.
    
    Args:
        y_test (np.array): True labels
        y_pred (np.array): Predicted labels
    """
    print("\nCLASSIFICATION REPORT (per digit):")
    print("-" * 50)
    report = classification_report(y_test, y_pred, digits=4)
    print(report)


def plot_confusion_matrix(y_test, y_pred):
    """
    Plot and save confusion matrix heatmap.
    
    Args:
        y_test (np.array): True labels
        y_pred (np.array): Predicted labels
    """
    cm = confusion_matrix(y_test, y_pred)
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Raw counts
    im1 = axes[0].imshow(cm, cmap='Blues', aspect='auto')
    axes[0].set_xlabel('Predicted', fontsize=11, weight='bold')
    axes[0].set_ylabel('True', fontsize=11, weight='bold')
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=12, weight='bold')
    axes[0].set_xticks(range(10))
    axes[0].set_yticks(range(10))
    plt.colorbar(im1, ax=axes[0])
    
    # Normalized
    im2 = axes[1].imshow(cm_normalized, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    axes[1].set_xlabel('Predicted', fontsize=11, weight='bold')
    axes[1].set_ylabel('True', fontsize=11, weight='bold')
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=12, weight='bold')
    axes[1].set_xticks(range(10))
    axes[1].set_yticks(range(10))
    plt.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig('data/confusion_matrix.png', dpi=100, bbox_inches='tight')
    print("✓ Confusion matrix saved: data/confusion_matrix.png")
    plt.close()


def plot_accuracy_per_digit(y_test, y_pred):
    """
    Plot accuracy for each digit class.
    
    Args:
        y_test (np.array): True labels
        y_pred (np.array): Predicted labels
    """
    # Calculate per-class accuracy
    accuracies = []
    for digit in range(10):
        mask = y_test == digit
        if mask.sum() > 0:
            digit_accuracy = accuracy_score(y_test[mask], y_pred[mask])
            accuracies.append(digit_accuracy)
        else:
            accuracies.append(0)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['green' if acc >= 0.95 else 'orange' if acc >= 0.85 else 'red' 
              for acc in accuracies]
    bars = ax.bar(range(10), accuracies, color=colors, edgecolor='black', alpha=0.7)
    
    ax.set_xlabel('Digit', fontsize=11, weight='bold')
    ax.set_ylabel('Accuracy', fontsize=11, weight='bold')
    ax.set_title('Classification Accuracy per Digit', fontsize=12, weight='bold')
    ax.set_xticks(range(10))
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=np.mean(accuracies), color='blue', linestyle='--', 
               linewidth=2, label=f'Mean: {np.mean(accuracies):.4f}')
    ax.legend()
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('data/accuracy_per_digit.png', dpi=100, bbox_inches='tight')
    print("✓ Accuracy per digit plot saved: data/accuracy_per_digit.png")
    plt.close()


def generate_evaluation_report(model, X_test, y_test):
    """
    Generate comprehensive evaluation report with all visualizations.
    
    Args:
        model: Trained sklearn model
        X_test (np.array): Test features
        y_test (np.array): Test labels
    
    Returns:
        dict: Evaluation metrics
    """
    print("\n" + "="*50)
    print("EVALUATING MODEL")
    print("="*50)
    
    # Evaluate
    results = evaluate_model(model, X_test, y_test)
    y_pred = results['y_pred']
    
    # Print reports
    print_classification_report(y_test, y_pred)
    
    # Generate visualizations
    print("\nGenerating evaluation visualizations...")
    plot_confusion_matrix(y_test, y_pred)
    plot_accuracy_per_digit(y_test, y_pred)
    print("✓ Evaluation visualizations completed!\n")
    
    return results


if __name__ == "__main__":
    # Test evaluator
    from data_loader import load_mnist_data
    from preprocessor import preprocess_data
    from model import load_model
    
    (X_train, y_train), (X_test, y_test) = load_mnist_data()
    data = preprocess_data(X_train, y_train, X_test, y_test)
    
    model = load_model()
    generate_evaluation_report(model, data['X_test'], data['y_test'])
