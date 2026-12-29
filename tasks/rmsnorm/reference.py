import numpy as np


def reference(x, y):
    a = x.astype("float64")
    return a / np.sqrt((a * a).mean(axis=1, keepdims=True) + 1e-5)
