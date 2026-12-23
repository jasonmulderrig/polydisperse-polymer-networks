import numpy as np
import numpy.typing as npt
from src.helpers.inv_langevin import (
    s_cn_inv_langevin_fjc_func,
    inv_langevin_func,
    inv_langevin_prime_func
)

def gamma_crit_func(kappa_n: float, zeta_n_char: float) -> float:
    """Critical absolute/equilibrium chain stretch.

    This function returns the critical absolute/equilibrium chain
    stretch for the inextensible Morovati-Dargazany FJC model.

    Args:
        gamma_crit (float): Prescribed critical absolute/equilibrium chain stretch.
    
    Returns:
        float: Critical absolute/equilibrium chain stretch compliant
        with the restrictions of the inextensible Morovati-Dargazany FJC
        model.
    
    """
    return 1.-1.e-5

def s_cn_func(gamma: npt.ArrayLike, n: float, gamma_crit: float) -> npt.ArrayLike:
    """Nondimensional chain-level entropic free energy contribution
    per segment.
    
    This function returns the nondimensional chain-level entropic
    free energy contribution per segment. It is assumed that gamma and n
    are each ArrayLike in the same way.

    Args:
        gamma (npt.ArrayLike): Absolute/Equilibrium chain stretch.
        n (float): Number of chain segments.
        gamma_crit (float): Critical absolute/equilibrium chain stretch.
    
    Returns:
        npt.ArrayLike: Nondimensional chain-level entropic free
        energy contribution per segment.
    
    """
    gamma_isscalar = np.isscalar(gamma)
    if gamma_isscalar: gamma = np.asarray([gamma])
    s_cn = np.empty_like(gamma)

    for indx in np.ndindex(np.shape(gamma)):
        gamma_val = gamma[indx]
        if gamma_val >= gamma_crit: s_cn[indx] = np.inf
        else:
            s_cn[indx] = (
                s_cn_inv_langevin_fjc_func(gamma_val)
                + 2. / n * (gamma_val-0.145*gamma_val**3+np.log(1.-gamma_val))
            )

    return s_cn.item() if gamma_isscalar else s_cn

def s_c_func(gamma: npt.ArrayLike, n: float, gamma_crit: float) -> npt.ArrayLike:
    """Nondimensional chain-level entropic free energy contribution.
    
    This function returns the nondimensional chain-level entropic
    free energy contribution.

    Args:
        gamma (npt.ArrayLike): Absolute/Equilibrium chain stretch.
        n (float): Number of chain segments.
        gamma_crit (float): Critical absolute/equilibrium chain stretch.
    
    Returns:
        npt.ArrayLike: Nondimensional chain-level entropic free energy
        contribution.
    
    """
    return n * s_cn_func(gamma, n, gamma_crit)

def w_cn_func(gamma: npt.ArrayLike, n: float, gamma_crit: float) -> npt.ArrayLike:
    """Nondimensional chain-level Helmholtz free energy per segment.
    
    This function returns the nondimensional chain-level Helmholtz free
    energy per segment.

    Args:
        gamma (npt.ArrayLike): Absolute/Equilibrium chain stretch.
        n (float): Number of chain segments.
        gamma_crit (float): Critical absolute/equilibrium chain stretch.
    
    Returns:
        npt.ArrayLike: Nondimensional chain-level Helmholtz free energy
        per segment.
    
    """
    return s_cn_func(gamma, n, gamma_crit)

def w_c_func(gamma: npt.ArrayLike, n: float, gamma_crit: float) -> npt.ArrayLike:
    """Nondimensional chain-level Helmholtz free energy.
    
    This function returns the nondimensional chain-level Helmholtz free
    energy.

    Args:
        gamma (npt.ArrayLike): Absolute/Equilibrium chain stretch.
        n (float): Number of chain segments.
        gamma_crit (float): Critical absolute/equilibrium chain stretch.
    
    Returns:
        npt.ArrayLike: Nondimensional chain-level Helmholtz free energy.
    
    """
    return s_c_func(gamma, n, gamma_crit)

def xi_c_func(gamma: npt.ArrayLike, n: float, gamma_crit: float) -> npt.ArrayLike:
    """Nondimensional chain force.
    
    This function returns the nondimensional chain force. It is assumed
    that gamma and n are each ArrayLike in the same way.

    Args:
        gamma (npt.ArrayLike): Absolute/Equilibrium chain stretch.
        n (float): Number of chain segments.
        gamma_crit (float): Critical absolute/equilibrium chain stretch.
    
    Returns:
        npt.ArrayLike: Nondimensional chain force.
    
    """
    gamma_isscalar = np.isscalar(gamma)
    if gamma_isscalar: gamma = np.asarray([gamma])
    xi_c = np.empty_like(gamma)

    for indx in np.ndindex(np.shape(gamma)):
        gamma_val = gamma[indx]
        if gamma_val >= gamma_crit: xi_c[indx] = np.inf
        else:
            xi_c[indx] = (
                inv_langevin_func(gamma_val)
                + 2. / n * (1.-0.435*gamma_val**2+np.reciprocal(gamma_val-1.))
            )

    return xi_c.item() if gamma_isscalar else xi_c

def xi_c_vec_func(
        gamma_vec: npt.NDArray[np.float64],
        gamma: float,
        n: float,
        gamma_crit: float) -> npt.NDArray[np.float64]:
    """Nondimensional chain force vector.
    
    This function returns the nondimensional chain force vector.

    Args:
        gamma_vec (npt.NDArray[np.float64]): Absolute/Equilibrium chain stretch vector.
        gamma (float): Absolute/Equilibrium chain stretch.
        n (float): Number of chain segments.
        gamma_crit (float): Critical absolute/equilibrium chain stretch.
    
    Returns:
        npt.NDArray[np.float64]: Nondimensional chain force vector.
    
    """
    return xi_c_func(gamma, n, gamma_crit) * gamma_vec / gamma

def dw_c__dy_clnk_func(
        gamma_vec: npt.NDArray[np.float64],
        gamma: float,
        n: float,
        gamma_crit: float) -> npt.NDArray[np.float64]:
    """Nondimensional derivative of the polymer chain free energy with
    respect to the cross-link junction position for a chain in the
    cross-link structure RVE.
     
    This function returns the nondimensional derivative of the polymer
    chain free energy with respect to the cross-link junction position
    for a chain in the cross-link structure RVE.

    Args:
        gamma_vec (npt.NDArray[np.float64]): Absolute/Equilibrium chain stretch vector.
        gamma (float): Absolute/Equilibrium chain stretch.
        n (float): Number of chain segments.
        gamma_crit (float): Critical absolute/equilibrium chain stretch.
    
    Returns:
        npt.NDArray[np.float64]: Nondimensional derivative of the
        polymer chain free energy with respect to the cross-link
        junction position for a chain in the cross-link structure RVE.
    
    """
    return -xi_c_vec_func(gamma_vec, gamma, n, gamma_crit)

def d2w_c__dy_clnk_dy_clnk_func(
        gamma_vec: npt.NDArray[np.float64],
        gamma: float,
        n: float,
        gamma_crit: float) -> npt.NDArray[np.float64]:
    """Nondimensional second derivative of the polymer chain free energy
    with respect to the cross-link junction position for a chain in the
    cross-link structure RVE.
     
    This function returns the nondimensional second derivative of the
    polymer chain free energy with respect to the cross-link junction
    position for a chain in the cross-link structure RVE.

    Args:
        gamma_vec (npt.NDArray[np.float64]): Absolute/Equilibrium chain stretch vector.
        gamma (float): Absolute/Equilibrium chain stretch.
        n (float): Number of chain segments.
        gamma_crit (float): Critical absolute/equilibrium chain stretch.
    
    Returns:
        npt.NDArray[np.float64]: Nondimensional second derivative of
        the polymer chain free energy with respect to the cross-link
        junction position for a chain in the cross-link structure RVE.
    
    """
    if gamma >= gamma_crit:
        inv_langevin_prime_val = np.inf
        inv_langevin_val = np.inf
    else:
        inv_langevin_prime_val = inv_langevin_prime_func(gamma)
        inv_langevin_val = inv_langevin_func(gamma)
    unit_gamma_vec = gamma_vec / gamma
    unit_gamma_vec_outer_prod = np.outer(unit_gamma_vec, unit_gamma_vec)
    trm_i = (
        inv_langevin_prime_val
        - 2. / n * (0.87*gamma + np.reciprocal((gamma-1.)**2))
    )
    trm_ii = (
        (inv_langevin_val+2./n*(1.-0.435*gamma**2+np.reciprocal(gamma-1.)))
        / gamma
    )
    return (
        (trm_i*unit_gamma_vec_outer_prod+trm_ii*(np.eye(3)-unit_gamma_vec_outer_prod))
        / n
    )