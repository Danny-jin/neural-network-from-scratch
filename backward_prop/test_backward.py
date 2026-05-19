import numpy as np
from backward import backward_prop


def test_backward_prop():
    print("Running Backward Prop Test...")

    # 1. Dummy Data
    X = np.random.randn(3, 10)  # 3 features, 10 examples
    Y = np.random.randn(1, 10) > 0.5  # Binary labels

    # 2. Dummy Internal States (as if Forward Prop just ran)
    W2 = np.random.randn(1, 4)
    A1 = np.random.randn(4, 10)
    A2 = np.random.rand(1, 10)  # Probabilities
    Z1 = np.random.randn(4, 10)

    # 3. Run Backward
    grads = backward_prop(X, Y, W2, A1, A2, Z1)

    # 4. Check Shapes (The Ultimate Validator)
    print("dW1 Shape:", grads["dW1"].shape)  # Should be (4, 3)
    print("db1 Shape:", grads["db1"].shape)  # Should be (4, 1)
    print("dW2 Shape:", grads["dW2"].shape)  # Should be (1, 4)
    print("db2 Shape:", grads["db2"].shape)  # Should be (1, 1)

    assert grads["dW1"].shape == (4, 3)
    assert grads["db1"].shape == (4, 1)
    assert grads["dW2"].shape == (1, 4)
    assert grads["db2"].shape == (1, 1)

    print("✅ Backward Prop Passed!")


if __name__ == "__main__":
    # Ensure all your helper functions are defined above this!
    test_backward_prop()
