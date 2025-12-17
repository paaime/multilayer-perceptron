import numpy as np
import argparse
import sys

# Import neural network classes from external module
from network import create_network

def load_data(filepath):
    """Load training data from CSV file."""
    try:
        data = np.loadtxt(filepath, delimiter=',')
        x = data[:, :-1]  # All columns except last (features)
        y = data[:, -1]   # Last column (labels)
        return x, y
    except Exception as e:
        print(f"Error loading training data: {e}")
        sys.exit(1)


def create_default_network(input_size, activation='sigmoid'):
    """Create the default network architecture with at least 2 hidden layers."""
    layer_configs = [
        {
            'input_size': input_size,
            'output_size': 24,
            'activation': activation
        },
        {
            'output_size': 24,
            'activation': activation
        },
        {
            'output_size': 2,  # Binary classification with softmax
            'activation': 'softmax'
        }
    ]
    
    return create_network(layer_configs)


def create_custom_network(input_size, layer_sizes, activation='sigmoid'):
    """Create a custom network with specified layer sizes."""
    layer_configs = []
    
    # First hidden layer
    layer_configs.append({
        'input_size': input_size,
        'output_size': layer_sizes[0],
        'activation': activation
    })
    
    # Additional hidden layers
    for i in range(1, len(layer_sizes)):
        layer_configs.append({
            'output_size': layer_sizes[i],
            'activation': activation
        })
    
    # Output layer
    layer_configs.append({
        'output_size': 2,  # Binary classification with softmax
        'activation': 'softmax'
    })
    
    return create_network(layer_configs)


def main():
    parser = argparse.ArgumentParser(description='Train multilayer perceptron on breast cancer dataset')
    parser.add_argument('--dataset', required=True, help='Path to training dataset CSV file')
    parser.add_argument('--validation', required=True, help='Path to validation dataset CSV file')
    parser.add_argument('--layer', nargs='*', type=int, help='Hidden layer sizes (e.g., --layer 24 24 24)')
    parser.add_argument('--epochs', type=int, default=70, help='Number of training epochs (default: 70)')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate (default: 0.01)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size (default: 32)')
    parser.add_argument('--model_output', default='./data/saved_model.npy', help='Path to save trained model')
    parser.add_argument('--activation', choices=['sigmoid', 'relu', 'tanh'], default='sigmoid', 
                        help='Activation function for hidden layers (default: sigmoid)')
    parser.add_argument('--early_stopping', action='store_true', help='Enable early stopping')
    parser.add_argument('--patience', type=int, default=10, help='Patience for early stopping (default: 10)')
    
    args = parser.parse_args()
    
    # Load training data
    print("Loading training data...")
    x_train, y_train = load_data(args.dataset)
    print(f"x_train shape : {x_train.shape}")
    
    # Load validation data
    print("Loading validation data...")
    x_val, y_val = load_data(args.validation)
    print(f"x_valid shape : {x_val.shape}")
    
    # Create network

    # Determine first layer input size (number of features)
    input_size = x_train.shape[1]
    
    if args.layer:
        # Custom network architecture
        if len(args.layer) < 2:
            print("Error: Network must have at least 2 hidden layers")
            sys.exit(1)
        print(f"Creating custom network with hidden layers: {args.layer}")
        print(f"Activation function: {args.activation}")
        network = create_custom_network(input_size, args.layer, args.activation)
    else:
        # Default network architecture
        print("Creating default network with 2 hidden layers of 24 neurons each")
        print(f"Activation function: {args.activation}")
        network = create_default_network(input_size, args.activation)
    
    # Train the network
    print(f"Starting training for {args.epochs} epochs...")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Batch size: {args.batch_size}")
    if args.early_stopping:
        print(f"Early stopping: enabled (patience={args.patience})")
    print()
    
    network.fit(
        x_train, y_train,
        x_val, y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        early_stopping=args.early_stopping,
        patience=args.patience,
        verbose=True
    )
    
    # Save the model
    print(f"> saving model '{args.model_output}' to disk...")
    network.save_model(args.model_output)
    
    # Show learning curves
    network.plot_learning_curves()
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
