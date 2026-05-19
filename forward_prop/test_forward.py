import numpy as np
from forward import compute_z
from forward import sigmoid
from forward import forward_propagation


def test_compute_z():
    m1 = np.array([[1, 2], [3, 4]])
    m2 = np.array([[1, 1], [1, 1]])
    c = np.array([[0, 0], [0, 0]])
    expected = np.array([[3, 3], [7, 7]])

    result = compute_z(m1, m2, c)

    np.testing.assert_array_equal(result, expected)


def test_sigmoid():
    z1 = np.array([[-10, 0], [10, 100]])
    a_test = sigmoid(z1)

    # The below check the entries at [0, 1] ?= 0.5
    assert a_test[0, 1] == 0.5, "Error: Sigmoid(0) should be 0.5"

    # Check if dimension are same
    assert a_test.shape == z1.shape, "Error: Shape input & output mismatch"


def test_full_model():
    print("Running Full Integration Test...")

    # 1. Setup Dimensions
    n_x = 3  # Input features
    n_h = 4  # Hidden neurons
    n_y = 1  # Output neurons
    m = 10  # Number of examples

    # 2. Create Dummy Data
    np.random.seed(1)  # For consistent results
    X = np.random.randn(n_x, m)

    # 3. Initialize Weights (Random) & Biases (Zeros)
    W1 = np.random.randn(n_h, n_x) * 0.01
    b1 = np.zeros((n_h, 1))

    W2 = np.random.randn(n_y, n_h) * 0.01
    b2 = np.zeros((n_y, 1))

    # 4. Run Forward Prop
    A2 = forward_propagation(X, W1, b1, W2, b2)

    # 5. Check Output
    print(f"Output Shape: {A2.shape}")
    print(f"Output Values (First 5): {A2[0, :5]}")

    # Checks
    assert A2.shape == (n_y, m), f"Shape Mismatch: Expected {(n_y, m)}, got {A2.shape}"
    assert np.all((A2 >= 0) & (A2 <= 1)), "Error: Output contains values outside [0, 1]"

    print("✅ Integration Test Passed!")


if __name__ == "__main__":
    test_sigmoid()
    test_compute_z()
    test_full_model()
    print("All Test passed!")
