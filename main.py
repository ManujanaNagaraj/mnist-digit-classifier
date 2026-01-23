"""Main script to orchestrate the complete MNIST classification pipeline."""

import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_mnist_data
from preprocessor import preprocess_data
from visualizer import generate_all_visualizations
from model import train_model, save_model
from evaluator import generate_evaluation_report
from predictor import predict_batch


def run_full_pipeline():
    """
    Execute the complete MNIST classification pipeline.
    
    Steps:
    1. Load dataset
    2. Preprocess data
    3. Generate visualizations
    4. Train model
    5. Evaluate model
    6. Make sample predictions
    """
    print("\n" + "="*60)
    print("MNIST HANDWRITTEN DIGIT CLASSIFICATION - FULL PIPELINE")
    print("="*60)
    
    # Step 1: Load data
    print("\n[1/6] Loading MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = load_mnist_data()
    
    # Step 2: Preprocess data
    print("\n[2/6] Preprocessing data...")
    data = preprocess_data(X_train, y_train, X_test, y_test)
    
    # Step 3: Generate visualizations
    print("\n[3/6] Generating exploratory visualizations...")
    generate_all_visualizations(X_train, y_train, X_test, y_test)
    
    # Step 4: Train model
    print("\n[4/6] Training Logistic Regression model...")
    # Using small max_iter for speed in demonstration
    model = train_model(data['X_train'], data['y_train'], max_iter=50)
    save_model(model)
    
    # Step 5: Evaluate model
    print("\n[5/6] Evaluating model performance...")
    results = generate_evaluation_report(model, data['X_test'], data['y_test'])
    
    # Step 6: Make sample predictions
    print("\n[6/6] Making sample predictions...")
    print("-" * 60)
    
    # Predict on first 5 test samples
    test_images = X_test[:5].reshape(5, 8, 8)
    predictions, probabilities = predict_batch(model, test_images)
    
    print("\nSample Predictions:")
    for i in range(5):
        pred = predictions[i]
        true = y_test[i]
        confidence = probabilities[i, pred]
        match = "✓" if pred == true else "✗"
        print(f"  Sample {i+1}: Predicted={pred}, True={true}, Confidence={confidence:.4f} {match}")
    
    # Summary
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\n📊 Results Summary:")
    print(f"  • Accuracy:  {results['accuracy']:.4f}")
    print(f"  • Precision: {results['precision']:.4f}")
    print(f"  • Recall:    {results['recall']:.4f}")
    print(f"  • F1-Score:  {results['f1']:.4f}")
    print(f"\n📁 Output Files:")
    print(f"  • Model: data/mnist_model.pkl")
    print(f"  • Visualizations: data/*.png")
    print(f"\n✨ Ready for predictions and further analysis!\n")


if __name__ == "__main__":
    run_full_pipeline()
