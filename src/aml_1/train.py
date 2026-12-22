import time

import numpy as np

from .layers import l2_regularization, softmax_with_cross_entropy


def accuracy(model, X, y):
    return (model.predict(X) == y).mean()


def train(model, optimizer, schedule, X, y, train_idx, val_idx, epochs, rng,
          batch_size=128, reg=1e-4, augment=None):
    history = {"loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "time": []}

    for epoch in range(epochs):
        start = time.time()
        losses, correct = [], 0
        idx = rng.permutation(train_idx)

        for i in range(0, len(idx), batch_size):
            batch = idx[i:i + batch_size]
            X_batch = X[batch]
            if augment is not None:
                X_batch = augment(X_batch, rng)

            model.zero_grad()
            scores = model.forward(X_batch)
            loss, grad = softmax_with_cross_entropy(scores, y[batch])
            model.backward(grad)
            l2_regularization(model, reg)
            optimizer.step()

            losses.append(loss)
            correct += (scores.argmax(axis=1) == y[batch]).sum()
        schedule.step()

        history["time"].append(time.time() - start)
        history["loss"].append(np.mean(losses))
        history["train_acc"].append(correct / len(idx))

        val_scores = model.scores(X[val_idx])
        history["val_loss"].append(softmax_with_cross_entropy(val_scores, y[val_idx])[0])
        history["val_acc"].append((val_scores.argmax(axis=1) == y[val_idx]).mean())
        print(f"epoch {epoch + 1:2d}  loss {history['loss'][-1]:.3f}  "
              f"train acc {history['train_acc'][-1]:.4f}  val acc {history['val_acc'][-1]:.4f}  "
              f"time {history['time'][-1]:.1f}s")

    return history
