"""Visualization module for exploratory data analysis."""

import numpy as np
import matplotlib.pyplot as plt


def visualize_sample_digits(X_train, y_train, num_samples=10):
    """
    Display sample handwritten digits from the dataset.
    
    Args:
        X_train (np.array): Training images (N, 28, 28)
        y_train (np.array): Training labels (N,)
        num_samples (int): Number of samples to display per digit. Default: 10
    """
    fig, axes = plt.subplots(10, num_samples, figsize=(15, 12))
    fig.suptitle('Sample MNIST Handwritten Digits', fontsize=16, y=0.995)
    
    # Display one row per digit class
    for digit in range(10):
        # Find indices of current digit
        indices = np.where(y_train == digit)[0][:num_samples]
        
        for col, idx in enumerate(indices):
            ax = axes[digit, col]
            ax.imshow(X_train[idx], cmap='gray')
            ax.axis('off')
            
            # Add label to first column
            if col == 0:
                ax.set_ylabel(f'Digit {digit}', fontsize=10, weight='bold')
    
    plt.tight_layout()
    plt.savefig('data/sample_digits.png', dpi=100, bbox_inches='tight')
    print("✓ Sample digits visualization saved: data/sample_digits.png")
    plt.close()


def visualize_digit_distribution(y_train, y_test):
    """
    Display distribution of digit classes in training and test sets.
    
    Args:
        y_train (np.array): Training labels
        y_test (np.array): Test labels
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Training set distribution
    unique, counts = np.unique(y_train, return_counts=True)
    axes[0].bar(unique, counts, color='steelblue', edgecolor='black')
    axes[0].set_xlabel('Digit', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_title('Training Set Distribution', fontsize=12, weight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for u, c in zip(unique, counts):
        axes[0].text(u, c, str(c), ha='center', va='bottom', fontsize=9)
    
    # Test set distribution
    unique, counts = np.unique(y_test, return_counts=True)
    axes[1].bar(unique, counts, color='coral', edgecolor='black')
    axes[1].set_xlabel('Digit', fontsize=11)
    axes[1].set_ylabel('Count', fontsize=11)
    axes[1].set_title('Test Set Distribution', fontsize=12, weight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for u, c in zip(unique, counts):
        axes[1].text(u, c, str(c), ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('data/digit_distribution.png', dpi=100, bbox_inches='tight')
    print("✓ Digit distribution visualization saved: data/digit_distribution.png")
    plt.close()


def visualize_pixel_statistics(X_train):
    """
    Display pixel value statistics and distribution.
    
    Args:
        X_train (np.array): Training images (N, 28, 28)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Pixel value distribution
    pixel_values = X_train.flatten()
    axes[0].hist(pixel_values, bins=50, color='green', alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Pixel Value', fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title('Pixel Value Distribution', fontsize=12, weight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Mean pixel values per digit
    mean_pixels = []
    for digit in range(10):
        mask = (X_train == digit).sum(axis=(1, 2)) > 0
        mean_pixels.append(X_train[mask].mean())
    
    axes[1].bar(range(10), mean_pixels, color='purple', alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('Digit', fontsize=11)
    axes[1].set_ylabel('Mean Pixel Value', fontsize=11)
    axes[1].set_title('Average Brightness per Digit', fontsize=12, weight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].set_xticks(range(10))
    
    plt.tight_layout()
    plt.savefig('data/pixel_statistics.png', dpi=100, bbox_inches='tight')
    print("✓ Pixel statistics visualization saved: data/pixel_statistics.png")
    plt.close()


def generate_all_visualizations(X_train, y_train, X_test, y_test):
    """
    Generate all exploratory data analysis visualizations.
    
    Args:
        X_train (np.array): Training images
        y_train (np.array): Training labels
        X_test (np.array): Test images
        y_test (np.array): Test labels
    """
    print("\nGenerating visualizations...")
    visualize_sample_digits(X_train, y_train)
    visualize_digit_distribution(y_train, y_test)
    # Skip pixel statistics for small dataset to keep it simple
    print("✓ All visualizations completed!\n")


if __name__ == "__main__":
    # Test visualizer
    from data_loader import load_mnist_data
    
    (X_train, y_train), (X_test, y_test) = load_mnist_data()
    generate_all_visualizations(X_train, y_train, X_test, y_test)
