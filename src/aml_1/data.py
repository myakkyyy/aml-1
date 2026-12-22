import os

import numpy as np
from torchvision.datasets import GTSRB


def load_gtsrb(split, root="../data"):
    """Returns images (N, 3, 32, 32) uint8, labels and track ids."""
    cache = f"{root}/{split}.npz"

    if not os.path.exists(cache):
        dataset = GTSRB(root, split=split, download=True)
        images, labels, tracks = [], [], []
        for i in range(len(dataset)):
            img, label = dataset[i]
            img = img.convert("RGB").resize((32, 32))
            images.append(np.array(img).transpose(2, 0, 1))
            labels.append(label)

            # file name looks like 00005_00012.ppm = track 5, frame 12
            # track numbers start from 0 in every class
            name = os.path.basename(dataset._samples[i][0])
            tracks.append(label * 1000 + int(name.split("_")[0]) if split == "train" else -1)
        np.savez(cache, X=np.array(images), y=np.array(labels), tracks=np.array(tracks))

    data = np.load(cache)
    return data["X"], data["y"], data["tracks"]


def track_split(y, tracks, seed, val_size=0.2):
    """20% of tracks of every class go to validation."""
    rng = np.random.default_rng(seed)
    val_tracks = []
    for c in np.unique(y):
        class_tracks = rng.permutation(np.unique(tracks[y == c]))
        n_val = max(1, round(len(class_tracks) * val_size))
        val_tracks.extend(class_tracks[:n_val])

    is_val = np.isin(tracks, val_tracks)
    return np.where(~is_val)[0], np.where(is_val)[0]


def random_split(n, seed, val_size=0.2):
    """Usual random split, frames of one track can be in both parts."""
    idx = np.random.default_rng(seed).permutation(n)
    n_val = int(n * val_size)
    return idx[n_val:], idx[:n_val]


def normalize(X):
    """Every image gets mean 0 and std 1, this removes the difference in lighting."""
    X = X.astype(np.float32) / 255
    mean = X.mean(axis=(1, 2, 3), keepdims=True)
    std = X.std(axis=(1, 2, 3), keepdims=True)
    return (X - mean) / (std + 1e-3)


CLASS_NAMES = [
    "speed limit 20", "speed limit 30", "speed limit 50", "speed limit 60", "speed limit 70",
    "speed limit 80", "end of speed limit 80", "speed limit 100", "speed limit 120", "no passing",
    "no passing for trucks", "right of way", "priority road", "yield", "stop",
    "no vehicles", "no trucks", "no entry", "general caution", "dangerous curve left",
    "dangerous curve right", "double curve", "bumpy road", "slippery road", "road narrows",
    "road work", "traffic signals", "pedestrians", "children crossing", "bicycles crossing",
    "ice and snow", "wild animals", "end of all limits", "turn right ahead", "turn left ahead",
    "ahead only", "straight or right", "straight or left", "keep right", "keep left",
    "roundabout", "end of no passing", "end of no passing for trucks",
]
