import numpy as np
import streamlit as st

# === Truth Tables ===
truth_tables = {
    "AND":  (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0,0,0,1])),
    "OR":   (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0,1,1,1])),
    "XOR":  (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0,1,1,0])),
    "AND-NOT": (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0,0,1,0]))
}

# === Activations ===
def sigmoid(x): return 1 / (1 + np.exp(-x))
def sigmoid_derivative(x): s = sigmoid(x); return s * (1 - s)

def tanh(x): return np.tanh(x)
def tanh_derivative(x): return 1 - np.tanh(x)**2

def relu(x): return np.maximum(0, x)
def relu_derivative(x): return np.where(x > 0, 1, 0)

def binary_step(x): return np.where(x >= 0, 1, 0)
def identity(x): return x

# === Perceptron Class ===
class Perceptron:
    def __init__(self, input_size, lr=0.1, epochs=20, activation="sigmoid", init="defined"):
        self.lr = lr
        self.epochs = epochs

        if init == "defined":
            self.weights = np.array([0.5, 0.5])
            self.bias = 0.0
        else:
            self.weights = np.random.randn(input_size)
            self.bias = np.random.randn()

        if activation == "sigmoid":
            self.activation, self.activation_derivative = sigmoid, sigmoid_derivative
        elif activation == "tanh":
            self.activation, self.activation_derivative = tanh, tanh_derivative
        elif activation == "relu":
            self.activation, self.activation_derivative = relu, relu_derivative
        elif activation == "binary":
            self.activation, self.activation_derivative = binary_step, lambda x: 1
        elif activation == "linear":
            self.activation, self.activation_derivative = identity, lambda x: 1

    def predict(self, x):
        return self.activation(np.dot(x, self.weights) + self.bias)

    def fit(self, X, y, verbose=False):
        history = []
        for epoch in range(self.epochs):
            total_error = 0
            for xi, target in zip(X, y):
                linear_output = np.dot(xi, self.weights) + self.bias
                y_pred = self.activation(linear_output)
                error = target - y_pred
                gradient = error * self.activation_derivative(linear_output)

                self.weights += self.lr * gradient * xi
                self.bias += self.lr * gradient
                total_error += abs(error)
            history.append(total_error)
        return history

# === Streamlit UI ===
st.title("Perceptron Logic Gate Simulator")

gate = st.selectbox("Choose Logic Gate", list(truth_tables.keys()))
activation = st.selectbox("Activation Function", ["sigmoid", "tanh", "relu", "binary", "linear"])
init = st.radio("Weight Initialization", ["defined", "random"])
epochs = int(st.slider("Epochs", 5, 100, 20))
lr = float(st.number_input("Learning Rate", 0.01, 1.0, 0.1, step=0.01))

if st.button("Run Training"):
    X, y = truth_tables[gate]
    model = Perceptron(input_size=2, lr=lr, epochs=epochs, activation=activation, init=init)
    history = model.fit(X, y, verbose=False)

    st.subheader("Training Error per Epoch")
    st.line_chart(history)

    st.subheader("Final Predictions")
    results = []
    for xi, target in zip(X, y):
        pred = model.predict(xi)
        results.append([xi[0], xi[1], round(float(pred), 3), int(target)])
    st.table(results)
