import numpy as np


def numeric_grad(f, x, h=1e-5):
    """Two-sided numerical gradient of f() with respect to array x."""
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h
        plus = f()
        x[i] = old - h
        minus = f()
        x[i] = old
        grad[i] = (plus - minus) / (2 * h)
    return grad


def relative_error(a, b, zero=1e-7):
    """Biggest relative error, gradients close to zero are skipped."""
    big = np.maximum(abs(a), abs(b)) > zero
    if not big.any():
        return 0.0
    return (abs(a - b)[big] / np.maximum(abs(a), abs(b))[big]).max()


def check_layer(layer, X):
    """Checks gradients of input and of all parameters. Loss = sum(output * G)."""
    G = np.random.default_rng(0).normal(size=layer.forward(X).shape)

    def loss():
        return np.sum(layer.forward(X) * G)

    loss()
    for p in layer.params().values():
        p.grad = np.zeros_like(p.value)
    grad_X = layer.backward(G)

    errors = {"X": relative_error(grad_X, numeric_grad(loss, X))}
    for name, p in layer.params().items():
        errors[name] = relative_error(p.grad, numeric_grad(loss, p.value))
    return errors
