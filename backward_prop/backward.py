import numpy as np


def compute_cost(A2, Y):
    m = A2.shape[1]

    cost = -1 / m * np.sum(Y * np.log(A2) + (1 - Y) * np.log(1 - A2))

    return cost


def output_error(A2, Y):
    d_Z2 = A2 - Y
    return d_Z2


def compute_gradient(d_Z2, A1):
    m = d_Z2.shape[1]
    d_W2 = 1 / m * np.dot(d_Z2, A1.T)
    d_b2 = 1 / m * np.sum(d_Z2, axis=1, keepdims=True)

    return d_W2, d_b2


def relu_derivative(Z):
    return Z > 0


def compute_dZ1(d_Z2, W2, Z1):
    d_A1 = np.dot(W2.T, d_Z2)
    d_Z1 = d_A1 * relu_derivative(Z1)
    return d_Z1


def backward_prop(X, Y, W2, A1, A2, Z1):
    # 1. Output layer error
    d_Z2 = output_error(A2, Y)

    # 2. Output Layer Gradient
    d_W2, d_b2 = compute_gradient(d_Z2, A1)

    # 3. Hidden Layer Error
    d_Z1 = compute_dZ1(d_Z2, W2, Z1)

    # 4. Hiddle Layer Gradient
    d_W1, d_b1 = compute_gradient(d_Z1, X)

    return {"dW1": d_W1, "db1": d_b1, "dW2": d_W2, "db2": d_b2}
