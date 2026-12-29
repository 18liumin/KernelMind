import numpy as np


def reference(x, y):
    a = x.astype("float64")
    return a / (1 + np.exp(-a))
