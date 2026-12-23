import numpy as np
import numpy.typing as npt

def mean_func(arr: npt.NDArray) -> float:
    """Arithmetic mean.

    This function returns the arithmetic mean of an array.

    Args:
        arr (npt.NDArray): Array.
    
    Returns:
        float: Arithmetic mean.
    
    """
    return np.mean(arr)

def geo_mean_func(arr: npt.NDArray) -> float:
    """Geometric mean.

    This function returns the geometric mean of an array.

    Args:
        arr (npt.NDArray): Array.
    
    Returns:
        float: Geometric mean.
    
    """
    return np.power(np.prod(arr), 1./np.shape(arr)[0])

def efficiency_func(arr: npt.NDArray) -> float:
    """Efficiency of a set of values.
    
    This function returns the efficiency of a set of values specified by
    an array, which is the ratio of the geometric mean to the arithmetic
    mean.

    Args:
        arr (npt.NDArray): Array.
    
    Returns:
        float: Efficiency.
    
    """
    return geo_mean_func(arr) / mean_func(arr)