import numpy as np

def logspace_int_val_with_anchor(n):
    n1 = (n + 1) // 2
    n2 = n - n1 + 1
    x1 = np.geomspace(5, 25, n1)
    x2 = np.geomspace(25, 100, n2)
    return np.concatenate((np.ceil(x1).astype(int), np.ceil(x2[1:]).astype(int)))

if __name__ == "__main__":
    x5 = logspace_int_val_with_anchor(5)
    x7 = logspace_int_val_with_anchor(7)
    x9 = logspace_int_val_with_anchor(9)
    x11 = logspace_int_val_with_anchor(11)

    print("x5 = {}".format(x5))
    print("x7 = {}".format(x7))
    print("x9 = {}".format(x9))
    print("x11 = {}".format(x11))