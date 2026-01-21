# MNIST Handwritten Digit Classification

A beginner-friendly machine learning project for classifying handwritten digits using the MNIST dataset.

## Overview

This project implements a baseline machine learning pipeline to classify handwritten digits (0-9) from the MNIST dataset. It demonstrates core ML concepts including data loading, preprocessing, visualization, model training, evaluation, and prediction.

## Features

- **Dataset**: MNIST handwritten digits (70,000 images, 28×28 pixels)
- **Preprocessing**: Data normalization and train-test splitting
- **Visualization**: Exploratory data analysis with sample digits and distributions
- **Model**: Baseline Random Forest classifier
- **Evaluation**: Accuracy metrics and classification reports
- **Prediction**: Single digit prediction function

## Project Structure

```
MNIST/
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Load MNIST dataset
│   ├── preprocessor.py      # Data normalization and splitting
│   ├── visualizer.py        # EDA and visualization
│   ├── model.py             # Train baseline model
│   ├── evaluator.py         # Model evaluation
│   └── predictor.py         # Prediction function
├── data/                    # Data storage (auto-created)
├── requirements.txt         # Python dependencies
├── main.py                  # Pipeline orchestration
└── README.md               # This file
```

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd MNIST
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the full pipeline:
```bash
python main.py
```

This will:
- Load the MNIST dataset
- Preprocess the data
- Generate visualizations
- Train the model
- Evaluate performance
- Save predictions

## Results

(Results will be updated after model training)

## Dataset Information

- **Source**: MNIST (Modified National Institute of Standards and Technology)
- **Images**: 70,000 total (60,000 training, 10,000 testing)
- **Format**: Grayscale 28×28 pixel images
- **Classes**: 10 (digits 0-9)
- **Pixel Values**: 0-255 (normalized to 0-1)

## Technologies

- **Python 3.8+**
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation
- **Matplotlib**: Visualization
- **Scikit-learn**: Machine learning
- **TensorFlow/Keras**: Dataset loading

## Author

Machine Learning Developer

## License

MIT License
