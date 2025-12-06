import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

class SimpleRNN(nn.Module):
    """
    Simple RNN implementation for sequence prediction
    """
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # RNN layer
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        
        # Output layer
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        # Forward propagate RNN
        out, _ = self.rnn(x, h0)
        
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out


def generate_sine_data(seq_length=50, num_samples=1000):
    """
    Generate synthetic sine wave data for training
    """
    X = []
    y = []
    
    for i in range(num_samples):
        # Generate a random phase
        phase = np.random.uniform(0, 2 * np.pi)
        # Generate sequence
        seq = np.sin(np.linspace(phase, phase + 2 * np.pi, seq_length + 1))
        X.append(seq[:-1])
        y.append(seq[-1])
    
    return np.array(X), np.array(y)


def train_rnn(model, X_train, y_train, epochs=100, learning_rate=0.01):
    """
    Train the RNN model
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X_train).unsqueeze(-1)  # Add feature dimension
    y_tensor = torch.FloatTensor(y_train).unsqueeze(-1)
    
    losses = []
    
    for epoch in range(epochs):
        # Forward pass
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
    
    return losses


def predict(model, X_test):
    """
    Make predictions using the trained model
    """
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_test).unsqueeze(-1)
        predictions = model(X_tensor)
    return predictions.numpy()


def main():
    """
    Main function to demonstrate Simple RNN
    """
    print("Generating synthetic data...")
    X, y = generate_sine_data(seq_length=20, num_samples=1000)
    
    # Split data
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Normalize data
    X_mean, X_std = X_train.mean(), X_train.std()
    y_mean, y_std = y_train.mean(), y_train.std()
    
    X_train = (X_train - X_mean) / X_std
    X_test = (X_test - X_mean) / X_std
    y_train = (y_train - y_mean) / y_std
    y_test = (y_test - y_mean) / y_std
    
    # Create model
    input_size = 1  # Each time step has 1 feature
    hidden_size = 32
    output_size = 1  # Predicting a single value
    num_layers = 1
    
    model = SimpleRNN(input_size, hidden_size, output_size, num_layers)
    print(f"\nModel created:")
    print(f"  Input size: {input_size}")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Output size: {output_size}")
    print(f"  Number of layers: {num_layers}")
    
    # Train model
    print("\nTraining model...")
    losses = train_rnn(model, X_train, y_train, epochs=100, learning_rate=0.001)
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = predict(model, X_test)
    
    # Denormalize
    predictions = predictions * y_std + y_mean
    y_test_denorm = y_test * y_std + y_mean
    
    # Calculate error
    mse = np.mean((predictions - y_test_denorm) ** 2)
    print(f"\nTest MSE: {mse:.4f}")
    
    # Plot results
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(y_test_denorm[:50], label='Actual', marker='o')
    plt.plot(predictions[:50], label='Predicted', marker='x')
    plt.title('Predictions vs Actual (First 50 samples)')
    plt.xlabel('Sample')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('rnn_results.png')
    print("\nResults saved to 'rnn_results.png'")
    plt.show()


if __name__ == "__main__":
    main()