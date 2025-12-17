import numpy as np
import matplotlib.pyplot as plt
from typing import List

class ActivationFunction:
    """Collection of activation functions and their derivatives."""
    
    @staticmethod
    def sigmoid(x):
        """Sigmoid activation function."""
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    @staticmethod
    def sigmoid_derivative(x):
        """Derivative of sigmoid function."""
        s = ActivationFunction.sigmoid(x)
        return s * (1 - s)
    
    @staticmethod
    def relu(x):
        """ReLU (Rectified Linear Unit) activation function."""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        """Derivative of ReLU function."""
        return (x > 0).astype(float)
    
    @staticmethod
    def tanh(x):
        """Tanh (Hyperbolic Tangent) activation function."""
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x):
        """Derivative of tanh function."""
        t = np.tanh(x)
        return 1 - t ** 2
    
    @staticmethod
    def softmax(x):
        """Softmax activation function."""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)


class DenseLayer:
    """Dense (fully connected) layer implementation."""
    
    def __init__(self, input_size: int, output_size: int, activation: str = 'sigmoid'):
        self.input_size = input_size
        self.output_size = output_size
        self.activation_name = activation
        
        # Initialize weights with random values
        self.weights = np.random.uniform(-1, 1, size=(input_size, output_size))
        self.biases = np.zeros((1, output_size))
        
        # Set activation function
        if activation == 'sigmoid':
            self.activation = ActivationFunction.sigmoid
            self.activation_derivative = ActivationFunction.sigmoid_derivative
        elif activation == 'relu':
            self.activation = ActivationFunction.relu
            self.activation_derivative = ActivationFunction.relu_derivative
        elif activation == 'tanh':
            self.activation = ActivationFunction.tanh
            self.activation_derivative = ActivationFunction.tanh_derivative
        elif activation == 'softmax':
            self.activation = ActivationFunction.softmax
            self.activation_derivative = None
        else:
            raise ValueError(f"Unknown activation function: {activation}")
        
        # Store values for backpropagation
        self.last_input = None
        self.last_z = None
        self.last_output = None
    
    def forward(self, x):
        """Forward pass through the layer."""
        self.last_input = x
        self.last_z = np.dot(x, self.weights) + self.biases
        self.last_output = self.activation(self.last_z)
        return self.last_output
    
    def backward(self, d_output):
        """Backward pass through the layer."""
        m = self.last_input.shape[0]
        
        if self.activation_name == 'softmax':
            d_z = d_output
        else:
            d_z = d_output * self.activation_derivative(self.last_z)
        
        d_weights = np.dot(self.last_input.T, d_z) / m
        d_biases = np.mean(d_z, axis=0, keepdims=True)
        d_input = np.dot(d_z, self.weights.T)
        
        return d_input, d_weights, d_biases


class MultilayerPerceptron:
    """Multilayer Perceptron neural network."""
    
    def __init__(self, layers: List[DenseLayer]):
        self.layers = layers
        # Store training history for plotting
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_accuracy': [],
            'val_accuracy': [],
            'train_precision': [],
            'val_precision': [],
            'train_recall': [],
            'val_recall': [],
            'train_f1': [],
            'val_f1': []
        }
        # For early stopping
        self.best_val_loss = float('inf')
        self.best_weights = None
        self.patience_counter = 0
    
    def forward(self, x):
        """Forward pass through the entire network."""
        output = x
        for layer in self.layers:
            output = layer.forward(output)
        return output
    
    def predict(self, x):
        """Make predictions on input data."""
        probabilities = self.forward(x)
        return (probabilities > 0.5).astype(int)
    
    def predict_proba(self, x):
        """Get prediction probabilities."""
        return self.forward(x)
    
    def binary_crossentropy_loss(self, y_true, y_pred):
        """Calculate binary cross-entropy loss."""
        # Avoid log(0) by clipping predictions (0.0 becomes 1e-15, 1.0 becomes 1 - 1e-15)
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        
        loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
        
        return loss
    
    def accuracy(self, y_true, y_pred):
        """Calculate accuracy."""
        # Extract malignant probability from softmax output
        predictions = (y_pred[:, 1] > 0.5).astype(int)
        
        return np.mean(predictions == y_true)
    
    def confusion_matrix(self, y_true, y_pred):
        """Calculate confusion matrix."""
        predictions = (y_pred[:, 1] > 0.5).astype(int)
        
        tp = np.sum((predictions == 1) & (y_true == 1))
        tn = np.sum((predictions == 0) & (y_true == 0))
        fp = np.sum((predictions == 1) & (y_true == 0))
        fn = np.sum((predictions == 0) & (y_true == 1))
        
        return tp, tn, fp, fn
    
    def precision_recall_f1(self, y_true, y_pred):
        """Calculate precision, recall, and F1-score."""
        tp, tn, fp, fn = self.confusion_matrix(y_true, y_pred)
        
        # Precision: TP / (TP + FP)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # Recall: TP / (TP + FN)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # F1-score: 2 * (precision * recall) / (precision + recall)
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return precision, recall, f1
    
    def fit(self, x_train, y_train, x_val=None, y_val=None, 
            epochs=100, batch_size=32, learning_rate=0.01, verbose=True,
            early_stopping=False, patience=10):
        """Train the neural network.
        
        Args:
            early_stopping: If True, stop training when validation loss stops improving
            patience: Number of epochs to wait before stopping if no improvement
        """
        
        # Convert labels to one-hot if using softmax output
        if self.layers[-1].activation_name == 'softmax':
            y_train_encoded = np.eye(2)[y_train.astype(int)]
            if y_val is not None:
                y_val_encoded = np.eye(2)[y_val.astype(int)]
        else:
            y_train_encoded = y_train.reshape(-1, 1)
            if y_val is not None:
                y_val_encoded = y_val.reshape(-1, 1)
        
        n_samples = x_train.shape[0]
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        # Initialize early stopping
        if early_stopping:
            self.best_val_loss = float('inf')
            self.patience_counter = 0
            self.best_weights = self._get_weights_copy()
        
        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(n_samples)
            x_train_shuffled = x_train[indices]
            y_train_shuffled = y_train_encoded[indices]
            
            epoch_loss = 0
            
            # Mini-batch training
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, n_samples)
                
                x_batch = x_train_shuffled[start_idx:end_idx]
                y_batch = y_train_shuffled[start_idx:end_idx]
                
                # Forward pass
                output = self.forward(x_batch)
                
                # Calculate loss
                batch_loss = self.binary_crossentropy_loss(y_batch, output)
                epoch_loss += batch_loss
                
                # Backward pass
                self._backward(y_batch, output, learning_rate)
            
            # Calculate metrics for this epoch
            train_loss = epoch_loss / n_batches
            train_pred = self.forward(x_train)
            train_acc = self.accuracy(y_train, train_pred)
            train_prec, train_rec, train_f1 = self.precision_recall_f1(y_train, train_pred)
            
            # Store training metrics
            self.history['train_loss'].append(train_loss)
            self.history['train_accuracy'].append(train_acc)
            self.history['train_precision'].append(train_prec)
            self.history['train_recall'].append(train_rec)
            self.history['train_f1'].append(train_f1)
            
            # Validation metrics
            if x_val is not None and y_val is not None:
                val_pred = self.forward(x_val)
                val_loss = self.binary_crossentropy_loss(y_val_encoded, val_pred)
                val_acc = self.accuracy(y_val, val_pred)
                val_prec, val_rec, val_f1 = self.precision_recall_f1(y_val, val_pred)
                
                self.history['val_loss'].append(val_loss)
                self.history['val_accuracy'].append(val_acc)
                self.history['val_precision'].append(val_prec)
                self.history['val_recall'].append(val_rec)
                self.history['val_f1'].append(val_f1)
                
                # Early stopping check
                if early_stopping:
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.best_weights = self._get_weights_copy()
                        self.patience_counter = 0
                    else:
                        self.patience_counter += 1
                        if self.patience_counter >= patience:
                            print(f"\nEarly stopping triggered at epoch {epoch+1}")
                            print(f"Best validation loss: {self.best_val_loss:.4f}")
                            self._restore_weights(self.best_weights)
                            break
                
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"epoch {epoch+1:02d}/{epochs} - loss: {train_loss:.4f} - "
                          f"accuracy: {train_acc:.4f} - precision: {train_prec:.4f} - "
                          f"recall: {train_rec:.4f} - f1: {train_f1:.4f}")
                    print(f"           val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f} - "
                          f"val_precision: {val_prec:.4f} - val_recall: {val_rec:.4f} - val_f1: {val_f1:.4f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"epoch {epoch+1:02d}/{epochs} - loss: {train_loss:.4f} - accuracy: {train_acc:.4f} - "
                          f"precision: {train_prec:.4f} - recall: {train_rec:.4f} - f1: {train_f1:.4f}")
    
    def _backward(self, y_true, y_pred, learning_rate):
        """Backward pass through the entire network."""
        m = y_true.shape[0] # number of samples
        
        # Calculate initial gradient
        if self.layers[-1].activation_name == 'softmax':
            d_output = y_pred - y_true
        else:
            d_output = -(y_true / y_pred - (1 - y_true) / (1 - y_pred))
        
        # Backpropagate through layers
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            d_input, d_weights, d_biases = layer.backward(d_output)
            
            # Update weights and biases
            layer.weights -= learning_rate * d_weights
            layer.biases -= learning_rate * d_biases
            
            # Pass gradient to previous layer
            d_output = d_input
    
    def _get_weights_copy(self):
        """Get a deep copy of all weights and biases."""
        weights_copy = []
        for layer in self.layers:
            weights_copy.append({
                'weights': layer.weights.copy(),
                'biases': layer.biases.copy()
            })
        return weights_copy
    
    def _restore_weights(self, weights_copy):
        """Restore weights and biases from a copy."""
        for i, layer in enumerate(self.layers):
            layer.weights = weights_copy[i]['weights'].copy()
            layer.biases = weights_copy[i]['biases'].copy()
    
    def save_model(self, filepath):
        """Save the trained model."""
        model_data = {
            'layers': [],
            'history': self.history
        }
        
        for layer in self.layers:
            layer_data = {
                'weights': layer.weights,
                'biases': layer.biases,
                'input_size': layer.input_size,
                'output_size': layer.output_size,
                'activation': layer.activation_name
            }
            model_data['layers'].append(layer_data)
        
        np.save(filepath, model_data)
        print(f"Model saved to {filepath}")

    @classmethod
    def load_model(cls, filepath):
        """Load a trained model."""
        model_data = np.load(filepath, allow_pickle=True).item()
        
        layers = []
        for layer_data in model_data['layers']:
            layer = DenseLayer(
                layer_data['input_size'],
                layer_data['output_size'],
                layer_data['activation']
            )
            layer.weights = layer_data['weights']
            layer.biases = layer_data['biases']
            layers.append(layer)
        
        model = cls(layers)
        if 'history' in model_data:
            model.history = model_data['history']
        return model
    
    def plot_learning_curves(self, show_all_metrics=True):
        """Plot comprehensive learning curves with all metrics.
        
        Args:
            show_all_metrics: If True, show precision/recall/F1 in addition to loss/accuracy
        """
        if not self.history['train_loss']:
            print("No training history available for plotting.")
            return
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        has_validation = bool(self.history['val_loss'])
        
        if show_all_metrics and self.history['train_precision']:
            # Comprehensive 2x3 plot with all metrics
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            fig.suptitle('Training Metrics Dashboard', fontsize=16, fontweight='bold')
            
            # Loss plot
            axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', linewidth=2, label='Training')
            if has_validation:
                axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', linewidth=2, label='Validation')
            axes[0, 0].set_title('Loss', fontsize=12, fontweight='bold')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Binary Cross-Entropy')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Accuracy plot
            axes[0, 1].plot(epochs, self.history['train_accuracy'], 'b-', linewidth=2, label='Training')
            if has_validation:
                axes[0, 1].plot(epochs, self.history['val_accuracy'], 'r-', linewidth=2, label='Validation')
            axes[0, 1].set_title('Accuracy', fontsize=12, fontweight='bold')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            
            # Precision plot
            axes[0, 2].plot(epochs, self.history['train_precision'], 'b-', linewidth=2, label='Training')
            if has_validation:
                axes[0, 2].plot(epochs, self.history['val_precision'], 'r-', linewidth=2, label='Validation')
            axes[0, 2].set_title('Precision', fontsize=12, fontweight='bold')
            axes[0, 2].set_xlabel('Epoch')
            axes[0, 2].set_ylabel('Precision')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
            
            # Recall plot
            axes[1, 0].plot(epochs, self.history['train_recall'], 'b-', linewidth=2, label='Training')
            if has_validation:
                axes[1, 0].plot(epochs, self.history['val_recall'], 'r-', linewidth=2, label='Validation')
            axes[1, 0].set_title('Recall', fontsize=12, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Recall')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # F1-score plot
            axes[1, 1].plot(epochs, self.history['train_f1'], 'b-', linewidth=2, label='Training')
            if has_validation:
                axes[1, 1].plot(epochs, self.history['val_f1'], 'r-', linewidth=2, label='Validation')
            axes[1, 1].set_title('F1-Score', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('F1-Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            
            # Summary statistics
            axes[1, 2].axis('off')
            summary_text = "Final Metrics:\n\n"
            summary_text += f"Training:\n"
            summary_text += f"  Loss: {self.history['train_loss'][-1]:.4f}\n"
            summary_text += f"  Accuracy: {self.history['train_accuracy'][-1]:.4f}\n"
            summary_text += f"  Precision: {self.history['train_precision'][-1]:.4f}\n"
            summary_text += f"  Recall: {self.history['train_recall'][-1]:.4f}\n"
            summary_text += f"  F1-Score: {self.history['train_f1'][-1]:.4f}\n"
            if has_validation:
                summary_text += f"\nValidation:\n"
                summary_text += f"  Loss: {self.history['val_loss'][-1]:.4f}\n"
                summary_text += f"  Accuracy: {self.history['val_accuracy'][-1]:.4f}\n"
                summary_text += f"  Precision: {self.history['val_precision'][-1]:.4f}\n"
                summary_text += f"  Recall: {self.history['val_recall'][-1]:.4f}\n"
                summary_text += f"  F1-Score: {self.history['val_f1'][-1]:.4f}\n"
            axes[1, 2].text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
                          family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
            
            plt.tight_layout()
            plt.show()
        else:
            # Simple 1x2 plot with just loss and accuracy
            plt.figure(figsize=(12, 4))
            
            # Loss plot
            plt.subplot(1, 2, 1)
            plt.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss')
            if has_validation:
                plt.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss')
            plt.title('Model Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Binary Cross-Entropy Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Accuracy plot
            plt.subplot(1, 2, 2)
            plt.plot(epochs, self.history['train_accuracy'], 'b-', label='Training Accuracy')
            if has_validation:
                plt.plot(epochs, self.history['val_accuracy'], 'r-', label='Validation Accuracy')
            plt.title('Model Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()


def create_network(layer_configs):
    """Create a neural network from layer configurations."""
    layers = []
    
    for i, config in enumerate(layer_configs):
        if i == 0:
            layer = DenseLayer(
                input_size=config['input_size'],
                output_size=config['output_size'],
                activation=config.get('activation', 'sigmoid')
            )
        else:
            layer = DenseLayer(
                input_size=layer_configs[i-1]['output_size'],
                output_size=config['output_size'],
                activation=config.get('activation', 'sigmoid')
            )
        layers.append(layer)
    
    return MultilayerPerceptron(layers)
