import numpy as np


def random_affine(X, rng, angle=0.25, scale=0.15, shift=3):
    """Small random rotation, zoom and shift of every image (N, C, 32, 32)."""
    N, C, H, W = X.shape
    a = rng.uniform(-angle, angle, (N, 1, 1))
    z = rng.uniform(1 - scale, 1 + scale, (N, 1, 1))
    dy = rng.uniform(-shift, shift, (N, 1, 1))
    dx = rng.uniform(-shift, shift, (N, 1, 1))

    # for every new pixel find the old pixel it comes from
    center = (H - 1) / 2
    rows, cols = np.mgrid[0:H, 0:W] - center
    old_rows = z * (np.cos(a) * rows - np.sin(a) * cols) + dy + center
    old_cols = z * (np.sin(a) * rows + np.cos(a) * cols) + dx + center
    old_rows = np.clip(np.round(old_rows), 0, H - 1).astype(int)
    old_cols = np.clip(np.round(old_cols), 0, W - 1).astype(int)

    n = np.arange(N)[:, None, None]
    return X[n, :, old_rows, old_cols].transpose(0, 3, 1, 2)
