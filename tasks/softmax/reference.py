import numpy as np


def reference(x, y):
    a = x.astype("float64")
    e = np.exp(a - a.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
