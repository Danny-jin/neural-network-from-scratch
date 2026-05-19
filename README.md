# Neural Network from Scratch (NumPy) 🧠

A 2-layer neural network implemented **from scratch in pure NumPy** — no PyTorch, TensorFlow, or autograd. The goal of this project is to understand the math under the hood of deep learning: the linear algebra of forward propagation, the chain rule in backpropagation, and how gradients actually flow through a network.

---

## 🎯 What This Demonstrates

- Forward propagation as matrix operations (`Z = W·X + b`)
- Activation functions (ReLU, Sigmoid) and their derivatives
- Binary cross-entropy loss
- **Backpropagation derived by hand** — manual gradient computation via the chain rule, not autograd
- Vectorized implementation across a full batch of `m` training examples
- Unit + integration tests validating each component (shapes, value ranges, known outputs)

---

## 🏗️ Network Architecture

A 2-layer fully-connected network for binary classification:

```
Input (n_x features)
   │   Z1 = W1·X + b1
   ▼
Hidden layer  ──►  A1 = ReLU(Z1)        (n_h neurons)
   │   Z2 = W2·A1 + b2
   ▼
Output layer  ──►  A2 = Sigmoid(Z2)     (1 neuron, probability in [0,1])
```

Example dimensions used in tests: `n_x = 3` features, `n_h = 4` hidden neurons, `n_y = 1` output, `m = 10` examples.

---

## 🧮 The Math

**Forward propagation** (`forward_prop/forward.py`)
```
Z1 = W1·X + b1
A1 = ReLU(Z1)
Z2 = W2·A1 + b2
A2 = Sigmoid(Z2)        # predicted probabilities
```

**Cost** — binary cross-entropy (`backward_prop/backward.py`)
```
J = -(1/m) · Σ [ Y·log(A2) + (1-Y)·log(1-A2) ]
```

**Backpropagation** — gradients derived manually via the chain rule
```
dZ2 = A2 - Y                       # derivative of BCE + sigmoid combined
dW2 = (1/m) · dZ2·A1ᵀ
db2 = (1/m) · Σ dZ2
dZ1 = (W2ᵀ·dZ2) ⊙ ReLU'(Z1)        # ⊙ = element-wise; ReLU'(z) = 1 if z>0 else 0
dW1 = (1/m) · dZ1·Xᵀ
db1 = (1/m) · Σ dZ1
```

---

## 🗂️ Repository Structure

```
.
├── forward_prop/
│   ├── forward.py          # compute_z, sigmoid, relu, forward_propagation
│   └── test_forward.py     # unit tests + full forward-pass integration test
└── backward_prop/
    ├── backward.py         # compute_cost, output_error, compute_gradient,
    │                       #   relu_derivative, compute_dZ1, backward_prop
    └── test_backward.py    # gradient shape-validation tests
```

---

## ▶️ Running the Tests

```bash
# Forward propagation tests (unit + integration)
cd forward_prop
python test_forward.py

# Backward propagation tests (gradient shape validation)
cd ../backward_prop
python test_backward.py
```

Expected output: all assertions pass (shape checks, sigmoid(0)=0.5, output ∈ [0,1], gradient dimensions match their corresponding weights/biases).

---

## 🚧 Roadmap

This project currently implements and tests the **forward + backward mechanics** on synthetic data. Planned extensions:

- [ ] **Training loop**: tie forward + backward together with gradient-descent weight updates over multiple epochs
- [ ] **Train on a real dataset** (e.g., a binary classification task) and plot the loss curve
- [ ] Generalize to **N layers** (currently fixed at 2)
- [ ] Add more activations (tanh, leaky ReLU) and optimizers (momentum, Adam)

---

## 📝 Notes

Built as a learning exercise to internalize the fundamentals before relying on high-level frameworks. Every gradient here was derived by hand and verified against expected matrix shapes.
