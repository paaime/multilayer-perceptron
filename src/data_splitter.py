#!/usr/bin/env python3
"""
Data splitter for the multilayer perceptron project.
Splits the dataset into training and validation sets.
"""

import numpy as np
import pandas as pd
import argparse
import sys


def load_data(filepath):
    """Load the CSV data and return features and labels."""
    try:
        # Read CSV without headers since the data doesn't have column names
        data = pd.read_csv(filepath, header=None)
        
        # Extract features (columns 2-31, 0-indexed) and labels (column 1)
        features = data.iloc[:, 2:].values  # All columns except ID and diagnosis
        labels = data.iloc[:, 1].values     # Diagnosis column
        
        return features, labels
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)


def preprocess_data(features, labels):
    """Preprocess the data: normalize features and encode labels."""
    # Normalize features using min-max normalization
    features_normalized = (features - features.min(axis=0)) / (features.max(axis=0) - features.min(axis=0))
    
    # Convert labels to binary: M=1 (malignant), B=0 (benign)
    labels_encoded = np.where(labels == 'M', 1, 0)
    
    return features_normalized, labels_encoded


def split_data(features, labels, train_ratio=0.8, random_seed=42):
    """Split data into training and validation sets."""
    np.random.seed(random_seed)
    
    # Get indices and shuffle them
    indices = np.arange(len(features))
    np.random.shuffle(indices)
    
    # Calculate split point
    split_point = int(len(features) * train_ratio)
    
    # Split indices
    train_indices = indices[:split_point]
    val_indices = indices[split_point:]
    
    # Split data
    x_train = features[train_indices]
    y_train = labels[train_indices]
    x_val = features[val_indices]
    y_val = labels[val_indices]
    
    return x_train, y_train, x_val, y_val


def save_data(x_train, y_train, x_val, y_val, output_dir="./data"):
    """Save the split data to files."""
    # Combine features and labels for saving
    train_data = np.column_stack((x_train, y_train))
    val_data = np.column_stack((x_val, y_val))
    
    # Save to CSV files
    np.savetxt(f"{output_dir}/data_training.csv", train_data, delimiter=',', fmt='%.6f')
    np.savetxt(f"{output_dir}/data_validation.csv", val_data, delimiter=',', fmt='%.6f')
    
    print(f"Training data saved to {output_dir}/data_training.csv")
    print(f"Validation data saved to {output_dir}/data_validation.csv")
    print(f"Training set: {x_train.shape[0]} samples")
    print(f"Validation set: {x_val.shape[0]} samples")


def main():
    parser = argparse.ArgumentParser(description='Split dataset into training and validation sets')
    parser.add_argument('--dataset', required=True, help='Path to the dataset CSV file')
    parser.add_argument('--train_ratio', type=float, default=0.8, help='Ratio of training data (default: 0.8)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducible splits (default: 42)')
    parser.add_argument('--output_dir', default='./data', help='Output directory for split files (default: ./data)')
    
    args = parser.parse_args()
    
    print("Loading dataset...")
    features, labels = load_data(args.dataset)
    
    print("Preprocessing data...")
    features_processed, labels_processed = preprocess_data(features, labels)
    
    print("Splitting data...")
    x_train, y_train, x_val, y_val = split_data(
        features_processed, labels_processed, 
        train_ratio=args.train_ratio, 
        random_seed=args.seed
    )
    
    print("Saving split data...")
    save_data(x_train, y_train, x_val, y_val, args.output_dir)
    
    print("Data splitting completed successfully!")


if __name__ == "__main__":
    main()
