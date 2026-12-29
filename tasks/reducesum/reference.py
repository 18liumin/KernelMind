def reference(x, y):
    a = x.astype("float64")
    return a.sum(axis=1, keepdims=True)
