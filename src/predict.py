import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import sys

# Import neural network classes from external module
from network import MultilayerPerceptron
 
def load_test_data(filepath):
    """Load test data from CSV file (handles both raw and processed formats)."""
    try:
        # Try to load with pandas first to detect format
        data = pd.read_csv(filepath, header=None)
        
        # Check if this is raw data format (with ID and diagnosis columns)
        # Raw format: ID, Diagnosis(M/B), Features...
        # Processed format: Features..., Label(0/1)
        
        first_col = data.iloc[:, 0].values
        second_col = data.iloc[:, 1].values
        
        # Detect raw format: first column is numeric ID, second column is 'M' or 'B'
        is_raw_format = False
        if isinstance(second_col[0], str) and second_col[0] in ['M', 'B']:
            is_raw_format = True
        
        if is_raw_format:
            print("Detected raw data format (with ID and M/B labels)")
            # Extract features (columns 2-31) and labels (column 1)
            features = data.iloc[:, 2:].values
            labels_str = data.iloc[:, 1].values
            
            # Normalize features using min-max normalization
            features_normalized = (features - features.min(axis=0)) / (features.max(axis=0) - features.min(axis=0))
            
            # Convert labels to binary: M=1 (malignant), B=0 (benign)
            labels = np.where(labels_str == 'M', 1, 0)
            
            return features_normalized, labels
        else:
            print("Detected processed data format (normalized features)")
            # Processed format: features + optional label at the end
            data_array = data.values
            if data_array.ndim == 1:
                data_array = data_array.reshape(1, -1)
            
            # Check if data has labels (last column)
            if data_array.shape[1] == 31:  # 30 features + 1 label
                x = data_array[:, :-1]  # Features
                y = data_array[:, -1]   # Labels
                return x, y
            else:  # Only features
                return data_array, None
                
    except Exception as e:
        print(f"Error loading test data: {e}")
        sys.exit(1)


def evaluate_predictions(y_true, y_pred, y_proba):
    """Evaluate predictions using binary cross-entropy and accuracy."""
    # Binary cross-entropy
    y_proba_clipped = np.clip(y_proba, 1e-15, 1 - 1e-15)
    binary_crossentropy = -np.mean(
        y_true * np.log(y_proba_clipped) + (1 - y_true) * np.log(1 - y_proba_clipped)
    )
    
    # Accuracy
    accuracy = np.mean(y_pred == y_true)
    
    return binary_crossentropy, accuracy


def plot_prediction_analysis(y_true, y_pred, y_proba):
    """Plot simple prediction analysis."""
    if y_true is None:
        return
    
    plt.figure(figsize=(12, 4))
    
    # Plot 1: Simple probability histogram
    plt.subplot(1, 2, 1)
    benign_probs = y_proba[y_true == 0]
    malignant_probs = y_proba[y_true == 1]
    
    plt.hist(benign_probs, bins=15, alpha=0.7, label='Benign', color='blue')
    plt.hist(malignant_probs, bins=15, alpha=0.7, label='Malignant', color='red')
    plt.axvline(x=0.5, color='black', linestyle='--')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Count')
    plt.title('Predictions Distribution')
    plt.legend()
    
    # Plot 2: Simple accuracy visualization
    plt.subplot(1, 2, 2)
    correct = (y_pred == y_true)
    incorrect = (y_pred != y_true)
    
    plt.scatter(range(len(y_true)), y_true, c='green', marker='o', alpha=0.6, label='True', s=30)
    plt.scatter(np.where(correct)[0], y_pred[correct], c='blue', marker='x', s=50, label='Correct Pred')
    plt.scatter(np.where(incorrect)[0], y_pred[incorrect], c='red', marker='x', s=50, label='Wrong Pred')
    
    plt.xlabel('Sample Index')
    plt.ylabel('Class (0=Benign, 1=Malignant)')
    plt.title('Predictions vs True Labels')
    plt.legend()
    plt.ylim(-0.1, 1.1)
    
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Make predictions with trained multilayer perceptron')
    parser.add_argument('--dataset', required=True, help='Path to test dataset CSV file')
    parser.add_argument('--model', required=True, help='Path to trained model file')
    parser.add_argument('--output', default='./data/predictions.csv', help='Output file for predictions')
    
    args = parser.parse_args()
    
    # Load the trained model
    print(f"Loading model from '{args.model}'...")
    try:
        model = MultilayerPerceptron.load_model(args.model)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Load test data
    print("Loading test data...")
    x_test, y_test = load_test_data(args.dataset)
    print(f"Test data shape: {x_test.shape}")
    
    # Make predictions
    print("Making predictions...")
    y_proba = model.predict_proba(x_test)
    
    if y_proba.shape[1] == 2:
        # For softmax output, take the probability of the positive class
        y_proba = y_proba[:, 1]
    else:
        # For sigmoid output
        y_proba = y_proba.flatten()
    
    y_pred = (y_proba > 0.5).astype(int)
    
    # Evaluate predictions if true labels are available
    if y_test is not None:
        print("\nEvaluating predictions...")
        loss, accuracy = evaluate_predictions(y_test, y_pred, y_proba)
        
        print(f"Binary Cross-Entropy Loss: {loss:.4f}")
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Always show plots when labels are available
        print("\nDisplaying prediction analysis...")
        plot_prediction_analysis(y_test, y_pred, y_proba)
    
    # Save predictions
    print(f"Saving predictions to '{args.output}'...")
    predictions_data = np.column_stack((y_test, y_pred, y_proba))
    np.savetxt(args.output, predictions_data, delimiter=',', 
               fmt='%d,%d,%.6f', header='true_label,prediction,probability', comments='')
    
    print("Prediction completed successfully!")


if __name__ == "__main__":
    main()
