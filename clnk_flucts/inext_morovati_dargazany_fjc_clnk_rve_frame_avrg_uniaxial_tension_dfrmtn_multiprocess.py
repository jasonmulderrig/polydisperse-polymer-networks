# Add current path to system path for direct execution
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

# Multiprocessing pre-settings
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

# Import logging
import logging
logging.disable(logging.WARNING)

# Import modules
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import hydra
from omegaconf import DictConfig
import numpy as np
from scipy.spatial import ConvexHull
from src.file_io.file_io import filename_str
from src.helpers.so3_quadrature import master_so3_quadrature_func
from src.helpers.chain_segment_number import n_init_func
from src.helpers.chain_stretch import (
    master_gamma_crits_func,
    master_gamma_crit_func,
    master_gamma_rms_args_func,
    master_gamma_rms_func,
    gamma_func
)
from src.helpers.chain_free_energy import (
    master_w_c_func,
    master_w_c_args_func,
    master_w_c_dfrmtn_func,
    master_w_c_dfrmtn_args_func,
    master_dw_c__dy_clnk_func,
    master_dw_c__dy_clnk_args_func,
    master_d2w_c__dy_clnk_dy_clnk_func,
    master_d2w_c__dy_clnk_dy_clnk_args_func
)
from src.helpers.chain_length import r_func
from src.helpers.clnk_structure import (
    recommended_clnk_init_func,
    x_clnk_3_chn_clnk_func
)
from src.helpers.continuum_mechanics import F_func
from src.helpers.clnk_frame_averaging import (
    clnk_frame_avrg_cnstrnd_mnmztn,
    W_clnk_chns_frame_avrg_so3_quad_eval,
    W_clnk_y_flucts_frame_avrg_so3_quad_eval,
    y_clnk_norm_frame_avrg_so3_quad_eval,
    nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_eval,
    eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_eval,
    eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_eval
)

def clnk_eval(args: tuple[int, int, DictConfig]) -> tuple[int, bool, float | str]:
    clnk_indx, seed, cfg = args
    try:
        # Start timer
        start_time = time.perf_counter()
        
        # Boilerplate assertions
        assert cfg.topology.w_c_dist == "inext_morovati_dargazany_fjc"
        assert cfg.deformation.protocol_class == "uniaxial_tension"
        assert cfg.deformation.protocol_init == "linspace"
        assert cfg.deformation.eval_W_clnk_y_flucts == True

        # Generate filename prefix
        filename_prefix = filename_str(
            cfg.label.workdir, cfg.label.date, cfg.label.batch, cfg.label.sample)
        filename_prefix += f"-clnk_indx_{clnk_indx:d}"

        # Create a seeded default random number generator for the
        # differential evolution global constrained minimization
        rng = np.random.default_rng(seed)

        # Numerical quadrature scheme
        points, weights = np.polynomial.legendre.leggauss(
            cfg.deformation.num_quad_points)

        # SO3 quadrature scheme
        so3_quad, sph_quad_symmtry = master_so3_quadrature_func(
            cfg.deformation.sph_quad_method, cfg.deformation.num_spin_inc)
        so3_quad_num = np.shape(so3_quad)[0]

        # Initialize and save the salient chain segment numbers in the
        # cross-link structure
        n_clnk, _ = n_init_func(
            cfg.topology.n_init, tuple(cfg.topology.n[clnk_indx]))
        assert np.ndim(n_clnk) == 1
        n_clnk_filename = filename_prefix + "-n_clnk" + ".npy"
        np.save(n_clnk_filename, n_clnk)

        # Initialize the monomer length, nondimensional segment
        # stiffness, nondimensional characteristic segment potential
        # energy scale, and the polymer chain model string for each
        # chain
        b_clnk = np.empty_like(n_clnk)
        kappa_n_clnk = np.empty_like(n_clnk)
        zeta_n_char_clnk = np.empty_like(n_clnk)
        w_c_dist_clnk = np.empty_like(n_clnk, dtype="U28")
        for chn_indx in np.ndindex(np.shape(n_clnk)):
            b_clnk[chn_indx] = cfg.topology.b
            kappa_n_clnk[chn_indx] = cfg.topology.kappa_n
            zeta_n_char_clnk[chn_indx] = cfg.topology.zeta_n_char
            w_c_dist_clnk[chn_indx] = cfg.topology.w_c_dist
        # Save the monomer length in each chain
        b_clnk_filename = filename_prefix + "-b_clnk" + ".npy"
        np.save(b_clnk_filename, b_clnk)
        
        # Gather all possible types of critical/fundamental
        # absolute/equilibrium chain stretches for each chain
        gamma_crits_clnk = np.empty_like(n_clnk, dtype=object)
        for chn_indx in np.ndindex(np.shape(n_clnk)):
            gamma_crits_clnk[chn_indx] = master_gamma_crits_func(
                w_c_dist_clnk[chn_indx], kappa_n_clnk[chn_indx],
                zeta_n_char_clnk[chn_indx])
        
        # Extract the nondimensional polymer chain free energy function
        # and the nondimensional first and second derivatives of the
        # polymer chain free energy with respect to the cross-link
        # junction position function for each chain
        w_c_func_clnk = np.empty_like(n_clnk, dtype=object)
        w_c_args_clnk = np.empty_like(n_clnk, dtype=object)
        dw_c__dy_clnk_func_clnk = np.empty_like(n_clnk, dtype=object)
        dw_c__dy_clnk_args_clnk = np.empty_like(n_clnk, dtype=object)
        d2w_c__dy_clnk_dy_clnk_func_clnk = np.empty_like(n_clnk, dtype=object)
        d2w_c__dy_clnk_dy_clnk_args_clnk = np.empty_like(n_clnk, dtype=object)
        for chn_indx in np.ndindex(np.shape(n_clnk)):
            w_c_func_clnk[chn_indx] = master_w_c_func(w_c_dist_clnk[chn_indx])
            w_c_args_clnk[chn_indx] = master_w_c_args_func(
                w_c_dist_clnk[chn_indx], kappa_n_clnk[chn_indx],
                zeta_n_char_clnk[chn_indx], gamma_crits_clnk[chn_indx])
            dw_c__dy_clnk_func_clnk[chn_indx] = master_dw_c__dy_clnk_func(
                w_c_dist_clnk[chn_indx])
            dw_c__dy_clnk_args_clnk[chn_indx] = master_dw_c__dy_clnk_args_func(
                w_c_dist_clnk[chn_indx], kappa_n_clnk[chn_indx],
                zeta_n_char_clnk[chn_indx], gamma_crits_clnk[chn_indx])
            d2w_c__dy_clnk_dy_clnk_func_clnk[chn_indx] = (
                master_d2w_c__dy_clnk_dy_clnk_func(w_c_dist_clnk[chn_indx])
            )
            d2w_c__dy_clnk_dy_clnk_args_clnk[chn_indx] = (
                master_d2w_c__dy_clnk_dy_clnk_args_func(
                    w_c_dist_clnk[chn_indx], kappa_n_clnk[chn_indx],
                    zeta_n_char_clnk[chn_indx], gamma_crits_clnk[chn_indx])
            )
        
        # Initialize the polymer chain deformation free energy function
        # string for each chain
        w_c_dfrmtn_dist_clnk = np.empty_like(n_clnk, dtype="U26")
        for chn_indx in np.ndindex(np.shape(n_clnk)):
            w_c_dfrmtn_dist_clnk[chn_indx] = cfg.topology.w_c_dfrmtn_dist
        
        # Extract the nondimensional polymer chain deformation free
        # energy function for each chain
        w_c_dfrmtn_func_clnk = np.empty_like(n_clnk, dtype=object)
        w_c_dfrmtn_args_clnk = np.empty_like(n_clnk, dtype=object)
        for chn_indx in np.ndindex(np.shape(n_clnk)):
            w_c_dfrmtn_func_clnk[chn_indx] = master_w_c_dfrmtn_func(
                w_c_dfrmtn_dist_clnk[chn_indx])
            w_c_dfrmtn_args_clnk[chn_indx] = master_w_c_dfrmtn_args_func(
                w_c_dfrmtn_dist_clnk[chn_indx])
        
        # Calculate the critical absolute/equilibrium polymer chain
        # stretch for each chain
        gamma_crit_clnk = np.empty_like(n_clnk)
        for chn_indx in np.ndindex(np.shape(n_clnk)):
            gamma_crit_clnk[chn_indx] = master_gamma_crit_func(
                w_c_dist_clnk[chn_indx], kappa_n_clnk[chn_indx],
                zeta_n_char_clnk[chn_indx])
        
        # Calculate the critical polymer chain contour length for each
        # chain
        r_crit_clnk = np.empty_like(n_clnk)
        for chn_indx in np.ndindex(np.shape(n_clnk)):
            r_crit_clnk[chn_indx] = r_func(
                gamma_crit_clnk[chn_indx], n_clnk[chn_indx], b_clnk[chn_indx])
        
        # Calculate the root-mean-square absolute/equilibrium polymer
        # chain stretch for each chain
        gamma_rms_clnk = np.empty_like(n_clnk)
        for chn_indx in np.ndindex(np.shape(n_clnk)):
            gamma_rms_args = master_gamma_rms_args_func(
                w_c_dist_clnk[chn_indx], kappa_n_clnk[chn_indx],
                zeta_n_char_clnk[chn_indx], gamma_crits_clnk[chn_indx])
            gamma_rms_clnk[chn_indx] = master_gamma_rms_func(
                points, weights, n_clnk[chn_indx], gamma_crit_clnk[chn_indx],
                cfg.deformation.gamma_n_hat_inc, w_c_dist_clnk[chn_indx],
                w_c_func_clnk[chn_indx], w_c_args_clnk[chn_indx], gamma_rms_args)
        
        # Calculate the root-mean-square polymer chain length on a
        # chain-by-chain basis
        r_rms_clnk = np.empty_like(n_clnk)
        for chn_indx in np.ndindex(np.shape(n_clnk)):
            r_rms_clnk[chn_indx] = r_func(
                gamma_rms_clnk[chn_indx], n_clnk[chn_indx], b_clnk[chn_indx])

        # Initialize the cross-link structure
        X_clnk, _, y_clnk_init = recommended_clnk_init_func(
            r_rms_clnk, type_8_chn_clnk=cfg.topology.type_8_chn_clnk)
        k_num = np.shape(X_clnk)[0]
        r_clnk_init = X_clnk - y_clnk_init
        gamma_clnk_init = np.zeros(k_num)
        for chn_indx in range(k_num):
            gamma_clnk_init[chn_indx] = gamma_func(
                np.linalg.norm(r_clnk_init[chn_indx]),
                n_clnk[chn_indx], b_clnk[chn_indx])
        
        # Verify that the initial cross-link position coincides with the
        # origin
        if not np.allclose(y_clnk_init, np.zeros(3)):
            error_str = (
                "The initial position of a cross-link is not at the "
                + "origin."
            )
            raise ValueError(error_str)

        # Calculate and save the cross-link structure convex hull volume
        V_clnk_filename = filename_prefix + "-V_clnk" + ".npy"
        if np.shape(X_clnk)[0] == 3:
            np.save(
                V_clnk_filename,
                np.asarray([ConvexHull(x_clnk_3_chn_clnk_func(X_clnk)).volume]))
        else: np.save(V_clnk_filename, np.asarray([ConvexHull(X_clnk).volume]))

        # Data list initialization
        lmbda_list = []
        W_clnk_chns_frame_avrg_so3_quad_lmbda_list = []
        W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_list = []
        y_clnk_norm_frame_avrg_so3_quad_lmbda_list = []
        nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_list = []
        eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_list = []

        # Uniaxial tension deformation
        y_clnk_frame_avrg_so3_init = np.zeros((so3_quad_num, 3))
        lmbda = cfg.deformation.lmbda_min
        lmbda_num_steps = 0
        while True:
            # Update uniaxial tension deformation gradient
            F, _ = F_func("uniaxial", lmbda)
            # Cross-link structure RVE mechanical response in the frame
            # averaging limit, as evaluated numerically via constrained
            # minimization
            (y_clnk_frame_avrg_so3, y_clnk_norm_frame_avrg_so3,
             gamma_clnk_frame_avrg_so3, W_clnk_chns_frame_avrg_so3,
             W_clnk_y_flucts_frame_avrg_so3) = clnk_frame_avrg_cnstrnd_mnmztn(
                True, cfg.deformation.cnstrnd_mnmztn_scope,
                cfg.deformation.cnstrnd_mnmztn_method, rng, F, so3_quad,
                y_clnk_frame_avrg_so3_init, n_clnk, b_clnk, X_clnk,
                w_c_func_clnk, w_c_args_clnk,
                d2w_c__dy_clnk_dy_clnk_func_clnk,
                d2w_c__dy_clnk_dy_clnk_args_clnk,
                w_c_dfrmtn_func_clnk, w_c_dfrmtn_args_clnk)
            # Exit if any chain meets/exceeds extensibility limit
            if (np.max(gamma_clnk_frame_avrg_so3) >= 1.
                or np.any(np.isnan(gamma_clnk_frame_avrg_so3))):
                break
            # Advance uniaxial tension step
            else:
                # Uniaxial tension stretch
                lmbda_list.append(lmbda)
                # Cross-link chain free energy
                W_clnk_chns_frame_avrg_so3_quad_lmbda_list.append(
                    W_clnk_chns_frame_avrg_so3_quad_eval(
                        so3_quad, sph_quad_symmtry, W_clnk_chns_frame_avrg_so3)
                )
                # Cross-link junction fluctuation free energy
                W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_list.append(
                    W_clnk_y_flucts_frame_avrg_so3_quad_eval(
                        so3_quad, sph_quad_symmtry,
                        W_clnk_y_flucts_frame_avrg_so3)
                )
                # Cross-link junction position
                y_clnk_norm_frame_avrg_so3_quad_lmbda_list.append(
                    y_clnk_norm_frame_avrg_so3_quad_eval(
                        so3_quad, sph_quad_symmtry, y_clnk_norm_frame_avrg_so3)
                )
                # Normalized/Nondimensionalized accessible fluctuation
                # volume of the cross-link
                nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3 = np.reciprocal(
                    np.sqrt(np.exp(2.*W_clnk_y_flucts_frame_avrg_so3)))
                nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_list.append(
                    nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_eval(
                        so3_quad, sph_quad_symmtry,
                        nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3))
                # Eigenvalues/Principal stiffnesses of the
                # normalized/nondimensionalized cross-link junction
                # effective stiffness tensor
                eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3 = (
                    eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_eval(
                        F, so3_quad, n_clnk, b_clnk, X_clnk,
                        y_clnk_frame_avrg_so3,
                        d2w_c__dy_clnk_dy_clnk_func_clnk,
                        d2w_c__dy_clnk_dy_clnk_args_clnk)
                )
                eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_list.append(
                    eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_eval(
                        so3_quad, sph_quad_symmtry,
                        eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3))
                
                # Advance uniaxial tension step
                lmbda_num_steps += 1
                lmbda += cfg.deformation.lmbda_step_size
                y_clnk_frame_avrg_so3_init = y_clnk_frame_avrg_so3

        # Generate filenames and save data
        lmbda_filename = filename_prefix + "-lmbda" + ".npy"
        W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
        )
        W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda"
            + ".npy"
        )
        y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
        )
        nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix
            + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda"
            + ".npy"
        )
        eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix
            + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda"
            + ".npy"
        )
        np.save(lmbda_filename, np.asarray(lmbda_list))
        np.save(
            W_clnk_chns_frame_avrg_so3_quad_lmbda_filename,
            np.asarray(W_clnk_chns_frame_avrg_so3_quad_lmbda_list))
        np.save(
            W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename,
            np.asarray(W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_list))
        np.save(
            y_clnk_norm_frame_avrg_so3_quad_lmbda_filename,
            np.asarray(y_clnk_norm_frame_avrg_so3_quad_lmbda_list))
        np.save(
            nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename,
            np.asarray(nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_list))
        np.save(
            eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename,
            np.asarray(eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_list))

        # Stop timer and return evaluation result
        end_time = time.perf_counter()
        return clnk_indx, True, end_time-start_time
    except Exception:
        return clnk_indx, False, traceback.format_exc()

@hydra.main(
        version_base=None,
        config_path="../configs/clnk_flucts",
        config_name="config")
def main(cfg: DictConfig) -> None:
    num_clnks = len(cfg.topology.n)
    seeds = np.random.SeedSequence(cfg.deformation.seed).generate_state(num_clnks)

    with ProcessPoolExecutor(max_workers=cfg.deformation.num_workers,
                             mp_context=get_context(cfg.deformation.context),
                             max_tasks_per_child=cfg.deformation.max_tasks_per_child) as ex:
        clnks = {ex.submit(clnk_eval, (clnk_indx, int(seeds[clnk_indx]), cfg)): clnk_indx
                 for clnk_indx in range(num_clnks)}
        for clnk in as_completed(clnks):
            clnk_id = clnks[clnk]
            try:
                _, okay, info = clnk.result()
                if okay:
                    print(f"clnk {clnk_id}: done in {info:.0f}s", flush=True)
                else:
                    print(f"clnk {clnk_id}: FAILED\n{info}", flush=True)
            except Exception as e:
                print(f"clnk {clnk_id}: pool-level failure: {e!r}", flush=True)

if __name__ == "__main__":
    start_time = time.perf_counter()
    main()
    end_time = time.perf_counter()

    execution_time = end_time - start_time
    print(f"Morovati-Dargazany polymer network cross-link RVE deformation analysis took {execution_time} seconds to run")