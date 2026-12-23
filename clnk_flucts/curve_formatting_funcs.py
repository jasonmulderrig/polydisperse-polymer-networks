import numpy as np

def isotonic_regression(y):
    """
    Pure-NumPy nondecreasing isotonic regression.

    Parameters
    ----------
    y : ndarray
        1-D noisy data.

    Returns
    -------
    y_iso : ndarray
        Nondecreasing least-squares fit.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)

    # Block values
    values = np.empty(n, dtype=float)

    # Number of original points in each block
    counts = np.empty(n, dtype=int)

    n_blocks = 0
    for value in y:
        # Add new block
        values[n_blocks] = value
        counts[n_blocks] = 1
        n_blocks += 1
        # Merge blocks while monotonicity is violated
        while (
            n_blocks > 1
            and values[n_blocks - 2] > values[n_blocks - 1]
        ):
            count1 = counts[n_blocks - 2]
            count2 = counts[n_blocks - 1]
            values[n_blocks - 2] = (
                (count1 * values[n_blocks - 2] + count2 * values[n_blocks - 1])
                / (count1 + count2)
            )
            counts[n_blocks - 2] = count1 + count2
            n_blocks -= 1

    # Expand blocks
    y_iso = np.empty(n, dtype=float)
    index = 0
    for i in range(n_blocks):
        y_iso[index:index + counts[i]] = values[i]
        index += counts[i]

    return y_iso

def smooth_monotonic(y, window=11, iterations=3):
    """
    Smooth a 1-D array while enforcing monotonic increase.

    Parameters
    ----------
    y : ndarray
        Input noisy data.
    window : int
        Size of moving-average window. Should be odd.
    iterations : int
        Number of smoothing iterations.

    Returns
    -------
    y_smooth : ndarray
        Smooth, monotonically increasing data.
    """
    y = np.asarray(y, dtype=float)
    if window < 3:
        return np.maximum.accumulate(y)
    if window % 2 == 0:
        raise ValueError("window must be odd.")
    y_smooth = isotonic_regression(y)
    kernel = np.ones(window) / window
    for _ in range(iterations):
        # Pad the endpoints so that the output remains the same size
        pad = window // 2
        y_pad = np.pad(y_smooth, pad, mode="edge")
        # Moving-average smoothing
        y_smooth = np.convolve(y_pad, kernel, mode="valid")
        # Enforce monotonicity again
        y_smooth = isotonic_regression(y_smooth)

    return y_smooth