import numpy as np


def compute_z(W, X, b):
    # The above specifies it's a NumPy array, regardless of row/column count

    # Assume the matrix multiplication always valid
    n = X.shape[0]  # n: number of features           (rows)
    m = X.shape[1]  # m: number of training examples  (columns)

    z_out = np.matmul(W, X) + b

    return z_out


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def relu(z):
    return np.maximum(0, z)


def forward_propagation(X, W1, b1, W2, b2):
    Z_1 = compute_z(W1, X, b1)
    A_1 = relu(Z_1)
    Z_2 = compute_z(W2, A_1, b2)
    A_2 = sigmoid(Z_2)
    return A_2


# def forward_propagation(W, X, b, run_time):

#     z_i = compute_z(W[0], X, b[0])
#     X = a_i

#     for i in range(run_time - 1):
#         z_i = compute_z(W[i], X, b[i])
#         a_i = sigmoid(z_i)
#         X = a_i
#     return X
