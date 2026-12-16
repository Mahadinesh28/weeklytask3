import numpy as np
import matplotlib.pyplot as plt
import torch

# 1. XOR Dataset
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

# 2. Activation Functions

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    x = np.clip(x, -50, 50)
    return 1 / (1 + np.exp(-x))

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

# 3. Loss Functions

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1-1e-7)
    return -np.mean(
        y_true * np.log(y_pred) +
        (1-y_true) * np.log(1-y_pred)
    )

# 4. Build Neural Network (2-4-1)

np.random.seed(42)

np.random.seed(1)

W1 = np.random.randn(2, 4) * 0.7
b1 = np.ones((1, 4)) * 0.1

W2 = np.random.randn(4, 1) * 0.7
b2 = np.zeros((1, 1))

# 5. Training

epochs = 5000
lr = 0.5

loss_list = []

for epoch in range(epochs):

    # Forward Propagation
    z1 = np.dot(X, W1) + b1
    a1 = relu(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    # Calculate Loss
    loss = cross_entropy(y, a2)
    loss_list.append(loss)

    # Backpropagation
    m = len(X)

    dz2 = (a2 - y) / m
    dW2 = np.dot(a1.T, dz2)
    db2 = np.sum(dz2, axis=0, keepdims=True)

    dz1 = np.dot(dz2, W2.T)
    dz1 = dz1 * (z1 > 0)

    dW1 = np.dot(X.T, dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Gradient Descent
    W2 -= lr * dW2
    b2 -= lr * db2

    W1 -= lr * dW1
    b1 -= lr * db1

# 6. Final Predictions

print("Final Loss:", loss_list[-1])

print("\nXOR Predictions:")
print(a2.round(2))

# 7. Test Activation Functions

print("\nSoftmax:")
print(softmax(np.array([2.0, 1.0, 0.1])).round(3))

# 8. Test Loss Functions

print("\nMSE:")
print(mse(np.array([1, 0]), np.array([0.9, 0.1])))

print("\nCross Entropy:")
print(cross_entropy(
    np.array([[1], [0]]),
    np.array([[0.9], [0.1]])
))

# 9. PyTorch Autograd

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

x = 2.0
t = 10.0

loss = (w*x + b - t)**2
loss.backward()

print("\nAutograd:")
print("W Gradient:", w.grad.item())
print("B Gradient:", b.grad.item())

# 10. Learning Rate Comparison

def train_model(lr):

    w1 = np.random.randn(2, 4) * 0.5
    b1 = np.zeros((1, 4))
    w2 = np.random.randn(4, 1) * 0.5
    b2 = np.zeros((1, 1))

    losses = []

    for i in range(500):

        z1 = np.dot(X, w1) + b1
        a1 = relu(z1)

        z2 = np.dot(a1, w2) + b2
        a2 = sigmoid(z2)

        loss = cross_entropy(y, a2)
        losses.append(loss)

        dz2 = (a2-y) / len(X)
        dw2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        dz1 = np.dot(dz2, w2.T) * (z1 > 0)
        dw1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        w2 -= lr * dw2
        b2 -= lr * db2
        w1 -= lr * dw1
        b1 -= lr * db1

    return losses

# Compare learning rates
np.random.seed(42)
loss_001 = train_model(0.01)

np.random.seed(42)
loss_5 = train_model(5)

# Plot Loss Curve
plt.plot(loss_001, label="Learning Rate 0.01")
plt.plot(loss_5, label="Learning Rate 5")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Learning Rate Comparison")
plt.legend()
plt.show()

# 11. Concepts

print("\nDropout:")
print("Dropout randomly disables neurons to prevent overfitting.")

print("\nBatch Normalization:")
print("BatchNorm normalizes layer inputs and helps training.")

print("\nEarly Stopping:")
print("Early stopping stops training when validation loss stops improving.")

plt.figure(figsize=(8, 5))

plt.plot(loss_list, label="Training Loss")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Neural Network Loss Curve")

plt.legend()
plt.grid()

plt.show()