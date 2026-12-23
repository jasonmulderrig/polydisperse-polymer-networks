import numpy as np
from scipy import constants
from scipy.optimize import (
    bracket,
    minimize_scalar
)

def fit_residuals_func(
        x_model: np.ndarray,
        x_exprmnt: np.ndarray,
        residual_type: str) -> np.ndarray:
    assert np.shape(x_model) == np.shape(x_exprmnt)
    raw_err = x_model - x_exprmnt
    if residual_type == "raw_err": return raw_err
    elif residual_type == "relative_err": return raw_err / (x_exprmnt+1.e-14)
    elif residual_type == "nrmlzd_err":
        return raw_err / (np.max(np.abs(x_exprmnt))+1.e-14)
    else:
        error_str = (
            "The called-for type of error for the residual used for "
            + "parameter fitting is not implemented!"
        )
        raise NotImplementedError(error_str)

def fit_cost_func(residuals: np.ndarray, cost_func_norm_type: str) -> float:
    if cost_func_norm_type == "L1": cost_func = np.linalg.norm(residuals, 1)
    elif cost_func_norm_type == "L2": cost_func = np.linalg.norm(residuals, 2)
    elif cost_func_norm_type == "L_inf":
        cost_func = np.linalg.norm(residuals, np.inf)
    else:
        error_str = (
            "The called-for norm used to define the cost function for "
            + "parameter fitting is not implemented!"
        )
        raise NotImplementedError(error_str)
    return cost_func / np.size(residuals)

def stress_fit_cost_func(
        dim_stress_front_factor: float,
        nondim_stress_model: np.ndarray,
        stress_exprmnt: np.ndarray,
        residual_type: str,
        cost_func_norm_type: str) -> float:
    assert np.shape(nondim_stress_model) == np.shape(stress_exprmnt)
    stress_fit_residuals = fit_residuals_func(
        dim_stress_front_factor*nondim_stress_model, stress_exprmnt,
        residual_type)
    return fit_cost_func(stress_fit_residuals, cost_func_norm_type)

def stress_ntwrk_fit_func(
        nondim_stress_model: np.ndarray,
        stress_exprmnt: np.ndarray,
        residual_type: str,
        cost_func_norm_type: str,
        dim_stress_front_factor_spread: float,
        dim_stress_front_factor_spread_inc: float) -> tuple[float, float]:
    # Boilerplate assertion
    assert np.shape(nondim_stress_model) == np.shape(stress_exprmnt)

    # Identify the data point that corresponds to the maximum
    # experimental stress state
    stress_exprmnt_max_indx = np.argmax(stress_exprmnt)

    # Calculate the dimensional stress front factor corresponding to the
    # maximum experimental stress state, and the associated scalar cost
    # function
    dim_stress_front_factor_stress_exprmnt_max = (
        stress_exprmnt[stress_exprmnt_max_indx]
        / nondim_stress_model[stress_exprmnt_max_indx]
    )
    stress_fit_cost_stress_exprmnt_max = stress_fit_cost_func(
        dim_stress_front_factor_stress_exprmnt_max, nondim_stress_model,
        stress_exprmnt, residual_type, cost_func_norm_type)
    
    # Initialize an array of dimensional stress front factors that are
    # some fraction of the dimensional stress front factor corresponding
    # to the maximum experimental stress state
    assert dim_stress_front_factor_spread % dim_stress_front_factor_spread_inc == 0
    reduced_dim_stress_front_factors_stress_exprmnt_max = (
        dim_stress_front_factor_stress_exprmnt_max
        * np.reciprocal(1.*np.arange(dim_stress_front_factor_spread_inc, dim_stress_front_factor_spread+dim_stress_front_factor_spread_inc, dim_stress_front_factor_spread_inc))
    )

    # Calculate the scalar cost function associated with each of the
    # reduced dimensional stress front factors
    stress_fit_cost_reduced_dim_stress_front_factors_stress_exprmnt_max = (
        np.empty_like(reduced_dim_stress_front_factors_stress_exprmnt_max)
    )
    for indx in range(np.shape(reduced_dim_stress_front_factors_stress_exprmnt_max)[0]):
        stress_fit_cost_reduced_dim_stress_front_factors_stress_exprmnt_max[indx] = (
            stress_fit_cost_func(
                reduced_dim_stress_front_factors_stress_exprmnt_max[indx],
                nondim_stress_model, stress_exprmnt, residual_type,
                cost_func_norm_type)
        )
    
    # If none of the scalar cost functions associated with the reduced
    # dimensional stress front factors are greater than the scalar
    # cost function associated with the maximum experimental stress
    # state, then find the dimensional stress front factor that best
    # fits the nondimensional model stress values to the experimental
    # stress data by minimizing the associated scalar cost function with
    # the bounded Brent's algorithm
    if not np.any(stress_fit_cost_reduced_dim_stress_front_factors_stress_exprmnt_max > stress_fit_cost_stress_exprmnt_max):
        stress_fit = minimize_scalar(
            stress_fit_cost_func, bounds=(dim_stress_front_factor_stress_exprmnt_max/dim_stress_front_factor_spread, dim_stress_front_factor_stress_exprmnt_max*dim_stress_front_factor_spread),
            args=(nondim_stress_model, stress_exprmnt, residual_type, cost_func_norm_type))
    # Otherwise, if at least one of the scalar cost functions associated
    # with the reduced dimensional stress front factors is greater than
    # the scalar cost function associated with the maximum experimental
    # stress state, then find the dimensional stress front factor that
    # best fits the nondimensional model stress values to the
    # experimental stress data by minimizing the associated scalar cost
    # function with the bracketed Brent's algorithm
    else:
        # Calculate the dimensional stress front factor bracketing
        # points
        dim_stress_front_factor_b = dim_stress_front_factor_stress_exprmnt_max
        bracket_indcs = (
            np.where(stress_fit_cost_reduced_dim_stress_front_factors_stress_exprmnt_max>stress_fit_cost_stress_exprmnt_max)[0]
        )
        bracket_reduced_dim_stress_front_factors_stress_exprmnt_max = (
            reduced_dim_stress_front_factors_stress_exprmnt_max[bracket_indcs]
        )
        bracket_stress_fit_cost_reduced_dim_stress_front_factors_stress_exprmnt_max = (
            stress_fit_cost_reduced_dim_stress_front_factors_stress_exprmnt_max[bracket_indcs]
        )
        dim_stress_front_factor_a = (
            bracket_reduced_dim_stress_front_factors_stress_exprmnt_max[np.argmin(bracket_stress_fit_cost_reduced_dim_stress_front_factors_stress_exprmnt_max)]
        )
        (dim_stress_front_factor_a, dim_stress_front_factor_b,
         dim_stress_front_factor_c, _, _, _, _) = bracket(
            stress_fit_cost_func, xa=dim_stress_front_factor_a,
            xb=dim_stress_front_factor_b,
            args=(nondim_stress_model, stress_exprmnt, residual_type, cost_func_norm_type))
        stress_fit = minimize_scalar(
            stress_fit_cost_func,
            bracket=(dim_stress_front_factor_a, dim_stress_front_factor_b, dim_stress_front_factor_c),
            args=(nondim_stress_model, stress_exprmnt, residual_type, cost_func_norm_type))
    
    # Return the best fit dimensional stress front factor and the
    # corresponding cost, respectively
    return stress_fit.x, stress_fit.fun

def stress_fit_exprmnts_cost_func(
        dim_stress_front_factor: float,
        nondim_stress_models: list[np.ndarray],
        stress_exprmnts: list[np.ndarray],
        residual_type: str,
        cost_func_norm_type: str) -> float:
    # Boilerplate assertion
    assert len(nondim_stress_models) == len(stress_exprmnts)
    num_ntwrks = len(nondim_stress_models)
    for ntwrk in range(num_ntwrks):
        assert np.shape(nondim_stress_models[ntwrk]) == np.shape(stress_exprmnts[ntwrk])
    
    stress_fit_exprmnts_cost = 0.
    for ntwrk in range(num_ntwrks):
        stress_fit_exprmnts_cost += stress_fit_cost_func(
            dim_stress_front_factor, nondim_stress_models[ntwrk],
            stress_exprmnts[ntwrk], residual_type, cost_func_norm_type)
    return stress_fit_exprmnts_cost

def stress_ntwrks_fit_func(
        nondim_stress_models: list[np.ndarray],
        stress_exprmnts: list[np.ndarray],
        residual_type: str,
        cost_func_norm_type: str,
        dim_stress_front_factor_spread: float,
        dim_stress_front_factor_spread_inc: float) -> tuple[float, float]:
    # Boilerplate assertion
    assert len(nondim_stress_models) == len(stress_exprmnts)
    num_ntwrks = len(nondim_stress_models)
    for ntwrk in range(num_ntwrks):
        assert np.shape(nondim_stress_models[ntwrk]) == np.shape(stress_exprmnts[ntwrk])
    
    dim_stress_front_factors = np.empty(num_ntwrks)
    for ntwrk in range(num_ntwrks):
        dim_stress_front_factor, _ = stress_ntwrk_fit_func(
            nondim_stress_models[ntwrk], stress_exprmnts[ntwrk], residual_type,
            cost_func_norm_type, dim_stress_front_factor_spread,
            dim_stress_front_factor_spread_inc) # MPa, unitless
        dim_stress_front_factors[ntwrk] = dim_stress_front_factor
    
    stress_fit = minimize_scalar(
        stress_fit_exprmnts_cost_func, bounds=(float(np.min(dim_stress_front_factors)), float(np.max(dim_stress_front_factors))),
        args=(nondim_stress_models, stress_exprmnts, residual_type, cost_func_norm_type))
    
    # Return the best fit dimensional stress front factor and the
    # corresponding cost, respectively
    return stress_fit.x, stress_fit.fun

def dim_stress_front_factor_to_Mu_ntwrk(
        T: float,
        dim_stress_front_factor: float) -> float:
    # Gather inverse energy scale
    beta = 1. / (constants.value(u'Boltzmann constant')*T) # 1/(J/K*K) -> 1/J

    # Convert dimensional stress front factor, assumed to be given in
    # units of Pa, to the initial cross-link number density, in units of
    # 1/m^3
    return 2. * dim_stress_front_factor * beta # Pa = J/m^3 -> 1/m^3

def Mu_ntwrk_to_dim_stress_front_factor(
        T: float,
        Mu_ntwrk: float) -> float:
    # Gather inverse energy scale
    beta = 1. / (constants.value(u'Boltzmann constant')*T) # 1/(J/K*K) -> 1/J
    
    # Convert initial cross-link number density, assumed to be given in
    # units of 1/m^3, to the dimensional stress front factor, in units
    # of Pa
    return Mu_ntwrk / (2.*beta)# 1/m^3 -> J/m^3 = Pa