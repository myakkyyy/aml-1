import numpy as np


class Param:
    """Value of a parameter and its accumulated gradient."""

    def __init__(self, value):
        self.value = value
        self.grad = np.zeros_like(value)


class Layer:
    """Base class: a layer without parameters."""

    train = True

    def params(self):
        return {}


class FullyConnected(Layer):
    def __init__(self, n_in, n_out, rng, dtype=np.float32):
        # He initialisation, good for ReLU
        W = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))
        self.W = Param(W.astype(dtype))
        self.b = Param(np.zeros(n_out, dtype=dtype))

    def forward(self, X):
        self.X = X
        return X @ self.W.value + self.b.value

    def backward(self, grad):
        self.W.grad += self.X.T @ grad
        self.b.grad += grad.sum(axis=0)
        return grad @ self.W.value.T

    def params(self):
        return {"W": self.W, "b": self.b}


class ReLU(Layer):
    def forward(self, X):
        self.mask = X > 0
        return X * self.mask

    def backward(self, grad):
        return grad * self.mask


class Dropout(Layer):
    """Inverted dropout: we divide by keep probability during training."""

    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.mask = None
        self.fixed_mask = False  # True only for gradient check

    def forward(self, X):
        if not self.train:
            return X
        if not self.fixed_mask or self.mask is None:
            keep = self.rng.random(X.shape) > self.p
            self.mask = keep.astype(X.dtype) / (1 - self.p)
        return X * self.mask

    def backward(self, grad):
        if not self.train:
            return grad
        return grad * self.mask


class BatchNorm1d(Layer):
    def __init__(self, n, momentum=0.1, eps=1e-5, dtype=np.float32):
        self.gamma = Param(np.ones(n, dtype=dtype))
        self.beta = Param(np.zeros(n, dtype=dtype))
        self.running_mean = np.zeros(n, dtype=dtype)
        self.running_var = np.ones(n, dtype=dtype)
        self.momentum = momentum
        self.eps = eps

    def forward(self, X):
        if self.train:
            mean = X.mean(axis=0)
            var = X.var(axis=0)
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mean
            self.running_var = (1 - m) * self.running_var + m * var
        else:
            mean = self.running_mean
            var = self.running_var

        self.std = np.sqrt(var + self.eps)
        self.X_hat = (X - mean) / self.std
        return self.gamma.value * self.X_hat + self.beta.value

    def backward(self, grad):
        self.gamma.grad += (grad * self.X_hat).sum(axis=0)
        self.beta.grad += grad.sum(axis=0)

        if not self.train:
            return grad * self.gamma.value / self.std

        # formula from part A2.3
        N = len(grad)
        out = N * grad - grad.sum(axis=0) - self.X_hat * (self.X_hat * grad).sum(axis=0)
        return self.gamma.value / (N * self.std) * out

    def params(self):
        return {"gamma": self.gamma, "beta": self.beta}


class Model:
    """Layers one after another."""

    def __init__(self, layers):
        self.layers = layers

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def params(self):
        result = {}
        for i, layer in enumerate(self.layers):
            for name, param in layer.params().items():
                result[f"{i}_{type(layer).__name__}_{name}"] = param
        return result

    def zero_grad(self):
        for param in self.params().values():
            param.grad = np.zeros_like(param.value)

    def set_train(self, train):
        for layer in self.layers:
            layer.train = train

    def scores(self, X, batch_size=500):
        """Scores in eval mode, computed in small batches."""
        self.set_train(False)
        result = [self.forward(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]
        self.set_train(True)
        return np.concatenate(result)

    def predict(self, X):
        return self.scores(X).argmax(axis=1)


def softmax_with_cross_entropy(scores, y):
    """Returns mean loss and gradient with respect to scores."""
    # subtract max so exp never overflows
    scores = scores - scores.max(axis=1, keepdims=True)
    log_probs = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))

    N = len(y)
    loss = -log_probs[np.arange(N), y].mean()
    grad = np.exp(log_probs)
    grad[np.arange(N), y] -= 1
    return loss, grad / N


def l2_regularization(model, reg):
    """Adds reg * W to gradients of weights and returns reg/2 * sum(W^2)."""
    loss = 0
    for name, param in model.params().items():
        if name.endswith("_W"):
            loss += 0.5 * reg * np.sum(param.value ** 2)
            param.grad += reg * param.value
    return loss
