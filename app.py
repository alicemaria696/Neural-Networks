# save as app.py
import streamlit as st
import numpy as np

# --- Activation functions ---
def sigmoid(x): return 1 / (1 + np.exp(-x))
def sigmoid_deriv(x): return sigmoid(x) * (1 - sigmoid(x))

def tanh(x): return np.tanh(x)
def tanh_deriv(x): return 1 - np.tanh(x)**2

def relu(x): return np.maximum(0, x)
def relu_deriv(x): return np.where(x > 0, 1, 0)

# --- Neural Network class ---
class SimpleNN:
    def __init__(self, activation, activation_deriv, input_dim=2, hidden_dim=4, output_dim=1, lr=0.1, init_value=0.03):
        self.activation = activation
        self.activation_deriv = activation_deriv
        self.lr = lr
        # initialize weights with small variation to break symmetry
        np.random.seed(42)
        self.W1 = init_value + 0.01 * np.random.randn(input_dim, hidden_dim)
        self.b1 = init_value + 0.01 * np.random.randn(1, hidden_dim)
        self.W2 = init_value + 0.01 * np.random.randn(hidden_dim, output_dim)
        self.b2 = init_value + 0.01 * np.random.randn(1, output_dim)
    
    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.activation(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)  # output layer always sigmoid
        return self.a2
    
    def backward(self, X, y):
        m = X.shape[0]
        dz2 = (self.a2 - y)
        dW2 = self.a1.T @ dz2 / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        dz1 = (dz2 @ self.W2.T) * self.activation_deriv(self.z1)
        dW1 = X.T @ dz1 / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
    
    def train(self, X, y, epochs=5000):
        for _ in range(epochs):
            self.forward(X)
            self.backward(X, y)
        return self
    
    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)

# --- Streamlit app ---
st.title("Neural Network XOR Demo")

# User inputs
activation_name = st.selectbox("Choose Activation Function", ["Sigmoid", "Tanh", "ReLU"])
init_value = st.slider("Initial Weight Scale", 0.01, 1.0, 0.3, 0.01)
hidden_neurons = st.slider("Number of Hidden Neurons", 2, 10, 4)
learning_rate = st.slider("Learning Rate", 0.01, 1.0, 0.1)
epochs = st.slider("Training Epochs", 100, 10000, 5000, step=100)

# Map activation
activation_map = {
    "Sigmoid": (sigmoid, sigmoid_deriv),
    "Tanh": (tanh, tanh_deriv),
    "ReLU": (relu, relu_deriv)
}
act_func, act_deriv = activation_map[activation_name]

# XOR dataset
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

# Train network
nn = SimpleNN(act_func, act_deriv, hidden_dim=hidden_neurons, lr=learning_rate, init_value=init_value)
nn.train(X, y, epochs=epochs)
preds = nn.predict(X)
acc = np.mean(preds == y)

# Show results
st.subheader("Predictions")
st.write(f"Predicted outputs: {preds.ravel()}")
st.write(f"True outputs:      {y.ravel()}")
st.write(f"Accuracy: {acc*100:.2f}%")
