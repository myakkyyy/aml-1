import numpy as np


class SGD:
    """SGD with momentum."""

    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params = params
        self.lr = lr
        self.momentum = momentum
        self.v = {name: np.zeros_like(p.value) for name, p in params.items()}

    def step(self):
        for name, p in self.params.items():
            self.v[name] = self.momentum * self.v[name] + p.grad
            p.value -= self.lr * self.v[name]


class Adam:
    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {name: np.zeros_like(p.value) for name, p in params.items()}
        self.v = {name: np.zeros_like(p.value) for name, p in params.items()}

    def step(self):
        self.t += 1
        for name, p in self.params.items():
            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * p.grad
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * p.grad ** 2
            # bias correction
            m = self.m[name] / (1 - self.beta1 ** self.t)
            v = self.v[name] / (1 - self.beta2 ** self.t)
            p.value -= self.lr * m / (np.sqrt(v) + self.eps)


class CosineSchedule:
    """Learning rate goes from the start value down to 0."""

    def __init__(self, optimizer, epochs):
        self.optimizer = optimizer
        self.lr0 = optimizer.lr
        self.epochs = epochs
        self.epoch = 0

    def step(self):
        self.epoch += 1
        self.optimizer.lr = 0.5 * self.lr0 * (1 + np.cos(np.pi * self.epoch / self.epochs))
