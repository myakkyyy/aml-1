import numpy as np

from .layers import Layer, Param


def im2col(X, k, stride):
    """Cuts k x k patches from images (N, C, H, W).

    Returns array (N, C, k, k, out_h, out_w). The loop goes over the kernel
    positions, not over the pixels.
    """
    N, C, H, W = X.shape
    out_h = (H - k) // stride + 1
    out_w = (W - k) // stride + 1
    cols = np.zeros((N, C, k, k, out_h, out_w), dtype=X.dtype)
    for i in range(k):
        for j in range(k):
            cols[:, :, i, j] = X[:, :, i:i + stride * out_h:stride, j:j + stride * out_w:stride]
    return cols


def col2im(cols, shape, stride):
    """Reverse operation: adds patches back to their places."""
    k, _, out_h, out_w = cols.shape[2:]
    X = np.zeros(shape, dtype=cols.dtype)
    for i in range(k):
        for j in range(k):
            X[:, :, i:i + stride * out_h:stride, j:j + stride * out_w:stride] += cols[:, :, i, j]
    return X


class Conv2d(Layer):
    def __init__(self, c_in, c_out, k, rng, stride=1, pad=0, dtype=np.float32):
        W = rng.normal(0, np.sqrt(2 / (c_in * k * k)), (c_out, c_in, k, k))
        self.W = Param(W.astype(dtype))
        self.b = Param(np.zeros(c_out, dtype=dtype))
        self.k = k
        self.stride = stride
        self.pad = pad

    def forward(self, X):
        p = self.pad
        X = np.pad(X, ((0, 0), (0, 0), (p, p), (p, p)))
        self.shape = X.shape

        cols = im2col(X, self.k, self.stride)
        N, C, k, _, out_h, out_w = cols.shape
        # every patch becomes a row, then it is a usual matrix multiplication
        self.cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, C * k * k)
        W = self.W.value.reshape(len(self.W.value), -1)
        out = self.cols @ W.T + self.b.value
        return out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)

    def backward(self, grad):
        N, c_out, out_h, out_w = grad.shape
        C, k, p = self.shape[1], self.k, self.pad
        grad = grad.transpose(0, 2, 3, 1).reshape(-1, c_out)
        W = self.W.value.reshape(c_out, -1)

        self.W.grad += (grad.T @ self.cols).reshape(self.W.value.shape)
        self.b.grad += grad.sum(axis=0)

        cols = (grad @ W).reshape(N, out_h, out_w, C, k, k).transpose(0, 3, 4, 5, 1, 2)
        X = col2im(cols, self.shape, self.stride)
        return X[:, :, p:X.shape[2] - p, p:X.shape[3] - p]

    def params(self):
        return {"W": self.W, "b": self.b}


class MaxPool2d(Layer):
    def __init__(self, k, stride=None):
        self.k = k
        self.stride = stride or k

    def forward(self, X):
        self.shape = X.shape
        cols = im2col(X, self.k, self.stride)
        N, C, k, _, out_h, out_w = cols.shape
        cols = cols.reshape(N, C, k * k, out_h, out_w)
        self.best = cols.argmax(axis=2)[:, :, None]
        return cols.max(axis=2)

    def backward(self, grad):
        N, C, out_h, out_w = grad.shape
        k = self.k
        cols = np.zeros((N, C, k * k, out_h, out_w), dtype=grad.dtype)
        # gradient goes only to the biggest pixel of the patch
        np.put_along_axis(cols, self.best, grad[:, :, None], axis=2)
        return col2im(cols.reshape(N, C, k, k, out_h, out_w), self.shape, self.stride)


class Flatten(Layer):
    def forward(self, X):
        self.shape = X.shape
        return X.reshape(len(X), -1)

    def backward(self, grad):
        return grad.reshape(self.shape)
