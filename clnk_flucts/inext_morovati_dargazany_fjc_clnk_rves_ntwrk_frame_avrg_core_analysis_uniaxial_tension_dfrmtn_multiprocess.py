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
from src.file_io.file_io import filename_str
from src.helpers.so3_quadrature import master_so3_quadrature_func
from src.helpers.clnk_degree_dispersity import k_init_func
from src.helpers.clnk_structure import (
    recommended_X_hat_clnks_func,
    recommended_clnk_init_func
)
from src.helpers.chain_segment_number import n_init_func
from src.helpers.chain_segment_number_dispersity import (
    master_p_n_func,
    p_n_init_func
)
from src.helpers.clnk_structure_dispersity import (
    geometrically_isomorphic_set_clnks_symmetric_under_chain_permutation_assembly
)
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
from src.helpers.continuum_mechanics import F_func
from src.helpers.clnk_frame_averaging import (
    clnk_frame_avrg_cnstrnd_mnmztn,
    W_clnk_chns_frame_avrg_so3_quad_eval,
    W_clnk_y_flucts_frame_avrg_so3_quad_eval,
    y_clnk_norm_frame_avrg_so3_quad_eval
)

def polymer_ntwrk_eval(args: tuple[int, int, DictConfig]) -> tuple[int, bool, float | str]:
    polymer_ntwrk_chem_indx, seed, cfg = args
    try:
        # Start timer
        start_time = time.perf_counter()
    
        # Boilerplate assertions
        # assert cfg.topology.p_n_dist != "bimodal" ### maybe delete
        assert cfg.topology.w_c_dist == "inext_morovati_dargazany_fjc"
        assert cfg.deformation.protocol_class == "uniaxial_tension"
        assert cfg.deformation.protocol_init == "linspace"
        assert cfg.deformation.eval_W_clnk_y_flucts == True

        # Generate filename prefix
        filename_prefix = filename_str(
            cfg.label.workdir, cfg.label.date, cfg.label.batch, cfg.label.sample)
        filename_prefix += (
            f"-polymer_ntwrk_chem_indx_{polymer_ntwrk_chem_indx:d}"
        )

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

        # Initialize the cross-link degree array
        k = k_init_func(cfg.topology.f)
        k_num = np.shape(k)[0]

        # Recommended unit cross-link structure RVEs
        recommended_X_hat_clnks = recommended_X_hat_clnks_func(
            type_8_chn_clnk=cfg.topology.type_8_chn_clnk)

        # Initialize the salient chain segment numbers
        n, N = n_init_func(
            cfg.topology.n_init,
            tuple(cfg.topology.n[polymer_ntwrk_chem_indx]))

        # Initialize and save the salient chain segment numbers in the
        # cross-link structures in the network 
        ntwrk_n_clnks = []
        for k_indx in range(k_num):
            n_clnks, _ = (
                geometrically_isomorphic_set_clnks_symmetric_under_chain_permutation_assembly(
                    n, np.ones(N)/N, recommended_X_hat_clnks[k_indx])
            )
            ntwrk_n_clnks.append(np.atleast_2d(np.unique(n_clnks, axis=0)))
        print(ntwrk_n_clnks)

        # # Acquire the specified polymer chain segment number probability
        # # distribution function
        # p_n_func = master_p_n_func(cfg.topology.p_n_dist)



    #     # Initialize the chain segment number for each chain in each
    #     # canonical cross-link structure and the probability distribution of
    #     # canonical cross-link structures (with symmetry equivalence)
    #     num_p_n_args = len(cfg.topology.p_n_args)
    #     p = np.empty(num_p_n_args)
    #     p_clnks = []
    #     for p_n_args_indx in range(num_p_n_args):
    #         p[p_n_args_indx] = cfg.topology.p_n_args[p_n_args_indx][0][0]
    #         p_n_p_args = tuple(cfg.topology.p_n_args[p_n_args_indx][0])
    #         p_n_n_args = tuple(cfg.topology.p_n_args[p_n_args_indx][1])
    #         p_n = p_n_init_func(
    #             n, cfg.topology.p_n_dist, p_n_func, p_n_p_args, p_n_n_args)
    #         p_n /= np.sum(p_n, dtype=float)
    #         n_clnks, p_n_k_clnks = (
    #             geometrically_isomorphic_set_clnks_symmetric_under_chain_permutation_assembly(
    #                 n, p_n, X_hat_clnk)
    #         )
    #         p_clnks.append(p_n_k_clnks)
    #     p_clnks = np.atleast_2d(np.asarray(p_clnks))
    #     print("n_clnks = {}".format(n_clnks))
    #     print("p_clnks = {}".format(p_clnks))

        
    #     p_filename = filename_prefix + "-p" + ".npy"
    #     n_clnks_filename = filename_prefix + "-n_clnks" + ".npy"
    #     p_clnks_filename = filename_prefix + "-p_clnks" + ".npy"
    #     np.save(p_filename, p)
    #     np.save(n_clnks_filename, n_clnks)
    #     np.save(p_clnks_filename, p_clnks)

    #     # Initialize the monomer length, nondimensional segment stiffness,
    #     # nondimensional characteristic segment potential energy scale, and
    #     # the polymer chain model string for each chain
    #     b_clnks = np.empty_like(n_clnks)
    #     kappa_n_clnks = np.empty_like(n_clnks)
    #     zeta_n_char_clnks = np.empty_like(n_clnks)
    #     w_c_dist_clnks = np.empty_like(n_clnks, dtype="U28")
    #     for chn_indx in np.ndindex(np.shape(n_clnks)):
    #         b_clnks[chn_indx] = cfg.topology.b
    #         kappa_n_clnks[chn_indx] = cfg.topology.kappa_n
    #         zeta_n_char_clnks[chn_indx] = cfg.topology.zeta_n_char
    #         w_c_dist_clnks[chn_indx] = cfg.topology.w_c_dist
    #     # Save the monomer length in each chain
    #     b_clnks_filename = filename_prefix + "-b_clnks" + ".npy"
    #     np.save(b_clnks_filename, b_clnks)
        
    #     # Gather all possible types of critical/fundamental
    #     # absolute/equilibrium chain stretches for each chain
    #     gamma_crits_clnks = np.empty_like(n_clnks, dtype=object)
    #     for chn_indx in np.ndindex(np.shape(n_clnks)):
    #         gamma_crits_clnks[chn_indx] = master_gamma_crits_func(
    #             w_c_dist_clnks[chn_indx], kappa_n_clnks[chn_indx],
    #             zeta_n_char_clnks[chn_indx])
        
    #     # Extract the nondimensional polymer chain free energy function and
    #     # the nondimensional first and second derivatives of the polymer
    #     # chain free energy with respect to the cross-link junction position
    #     # function for each chain
    #     w_c_func_clnks = np.empty_like(n_clnks, dtype=object)
    #     w_c_args_clnks = np.empty_like(n_clnks, dtype=object)
    #     dw_c__dy_clnk_func_clnks = np.empty_like(n_clnks, dtype=object)
    #     dw_c__dy_clnk_args_clnks = np.empty_like(n_clnks, dtype=object)
    #     d2w_c__dy_clnk_dy_clnk_func_clnks = np.empty_like(n_clnks, dtype=object)
    #     d2w_c__dy_clnk_dy_clnk_args_clnks = np.empty_like(n_clnks, dtype=object)
    #     for chn_indx in np.ndindex(np.shape(n_clnks)):
    #         w_c_func_clnks[chn_indx] = master_w_c_func(w_c_dist_clnks[chn_indx])
    #         w_c_args_clnks[chn_indx] = master_w_c_args_func(
    #             w_c_dist_clnks[chn_indx], kappa_n_clnks[chn_indx],
    #             zeta_n_char_clnks[chn_indx], gamma_crits_clnks[chn_indx])
    #         dw_c__dy_clnk_func_clnks[chn_indx] = master_dw_c__dy_clnk_func(
    #             w_c_dist_clnks[chn_indx])
    #         dw_c__dy_clnk_args_clnks[chn_indx] = master_dw_c__dy_clnk_args_func(
    #             w_c_dist_clnks[chn_indx], kappa_n_clnks[chn_indx],
    #             zeta_n_char_clnks[chn_indx], gamma_crits_clnks[chn_indx])
    #         d2w_c__dy_clnk_dy_clnk_func_clnks[chn_indx] = (
    #             master_d2w_c__dy_clnk_dy_clnk_func(w_c_dist_clnks[chn_indx])
    #         )
    #         d2w_c__dy_clnk_dy_clnk_args_clnks[chn_indx] = (
    #             master_d2w_c__dy_clnk_dy_clnk_args_func(
    #                 w_c_dist_clnks[chn_indx], kappa_n_clnks[chn_indx],
    #                 zeta_n_char_clnks[chn_indx], gamma_crits_clnks[chn_indx])
    #         )
        
    #     # Initialize the polymer chain deformation free energy function
    #     # string for each chain
    #     w_c_dfrmtn_dist_clnks = np.empty_like(n_clnks, dtype="U26")
    #     for chn_indx in np.ndindex(np.shape(n_clnks)):
    #         w_c_dfrmtn_dist_clnks[chn_indx] = cfg.topology.w_c_dfrmtn_dist
        
    #     # Extract the nondimensional polymer chain deformation free energy
    #     # function for each chain
    #     w_c_dfrmtn_func_clnks = np.empty_like(n_clnks, dtype=object)
    #     w_c_dfrmtn_args_clnks = np.empty_like(n_clnks, dtype=object)
    #     for chn_indx in np.ndindex(np.shape(n_clnks)):
    #         w_c_dfrmtn_func_clnks[chn_indx] = master_w_c_dfrmtn_func(
    #             w_c_dfrmtn_dist_clnks[chn_indx])
    #         w_c_dfrmtn_args_clnks[chn_indx] = master_w_c_dfrmtn_args_func(
    #             w_c_dfrmtn_dist_clnks[chn_indx])
        
    #     # Calculate the critical absolute/equilibrium polymer chain stretch
    #     # for each chain
    #     gamma_crit_clnks = np.empty_like(n_clnks)
    #     for chn_indx in np.ndindex(np.shape(n_clnks)):
    #         gamma_crit_clnks[chn_indx] = master_gamma_crit_func(
    #             w_c_dist_clnks[chn_indx], kappa_n_clnks[chn_indx],
    #             zeta_n_char_clnks[chn_indx])
        
    #     # Calculate the critical polymer chain contour length for each chain
    #     r_crit_clnks = np.empty_like(n_clnks)
    #     for chn_indx in np.ndindex(np.shape(n_clnks)):
    #         r_crit_clnks[chn_indx] = r_func(
    #             gamma_crit_clnks[chn_indx], n_clnks[chn_indx], b_clnks[chn_indx])
        
    #     # Calculate the root-mean-square absolute/equilibrium polymer chain
    #     # stretch for each chain
    #     gamma_rms_clnks = np.empty_like(n_clnks)
    #     for chn_indx in np.ndindex(np.shape(n_clnks)):
    #         gamma_rms_args = master_gamma_rms_args_func(
    #             w_c_dist_clnks[chn_indx], kappa_n_clnks[chn_indx],
    #             zeta_n_char_clnks[chn_indx], gamma_crits_clnks[chn_indx])
    #         gamma_rms_clnks[chn_indx] = master_gamma_rms_func(
    #             points, weights, n_clnks[chn_indx], gamma_crit_clnks[chn_indx],
    #             cfg.deformation.gamma_n_hat_inc, w_c_dist_clnks[chn_indx],
    #             w_c_func_clnks[chn_indx], w_c_args_clnks[chn_indx], gamma_rms_args)
        
    #     # Calculate the root-mean-square polymer chain length on a
    #     # chain-by-chain basis
    #     r_rms_clnks = np.empty_like(n_clnks)
    #     for chn_indx in np.ndindex(np.shape(n_clnks)):
    #         r_rms_clnks[chn_indx] = r_func(
    #             gamma_rms_clnks[chn_indx], n_clnks[chn_indx], b_clnks[chn_indx])

    #     # Initialize the cross-link structures
    #     clnks_num, k_num = np.shape(n_clnks)
    #     X_clnks = np.zeros((clnks_num, k_num, 3))
    #     omega_clnks_init = np.zeros((clnks_num, 3))
    #     y_clnks_init = np.zeros((clnks_num, 3))
    #     gamma_clnks_init = np.zeros((clnks_num, k_num))
    #     for clnk_indx in range(clnks_num):
    #         X_clnk, omega_clnk_init, y_clnk_init = recommended_clnk_init_func(
    #             r_rms_clnks[clnk_indx], type_8_chn_clnk=cfg.topology.type_8_chn_clnk)
    #         X_clnks[clnk_indx] = X_clnk
    #         omega_clnks_init[clnk_indx] = omega_clnk_init
    #         y_clnks_init[clnk_indx] = y_clnk_init
    #         r_clnk_init = X_clnk - y_clnk_init
    #         for chn_indx in range(k_num):
    #             gamma_clnks_init[clnk_indx, chn_indx] = gamma_func(
    #                 np.linalg.norm(r_clnk_init[chn_indx]),
    #                 n_clnks[clnk_indx, chn_indx], b_clnks[clnk_indx, chn_indx])
        
    #     # Verify that all initial cross-link positions coincide with the
    #     # origin
    #     for clnk_indx in range(np.shape(y_clnks_init)[0]):
    #         if not np.allclose(y_clnks_init[clnk_indx], np.zeros(3)):
    #             error_str = (
    #                 "The initial position of a cross-link is not at the "
    #                 + "origin."
    #             )
    #             raise ValueError(error_str)

    #     # Data list initialization
    #     lmbda_list = []
    #     W_clnks_chns_frame_avrg_so3_quad_lmbda_list = []
    #     W_clnks_y_flucts_frame_avrg_so3_quad_lmbda_list = []
    #     y_clnks_norm_frame_avrg_so3_quad_lmbda_list = []

    #     # Uniaxial tension deformation
    #     y_clnks_frame_avrg_so3_init = np.zeros((clnks_num, so3_quad_num, 3))
    #     lmbda = cfg.deformation.lmbda_min
    #     lmbda_num_steps = 0
    #     while True:
    #         max_gamma_clnks = np.empty(clnks_num)
    #         any_nan_gamma_clnks = np.empty(clnks_num, dtype=bool)
    #         W_clnks_chns_frame_avrg_so3_quad = np.empty(clnks_num)
    #         W_clnks_y_flucts_frame_avrg_so3_quad = np.empty(clnks_num)
    #         y_clnks_frame_avrg_so3 = np.empty((clnks_num, so3_quad_num, 3))
    #         y_clnks_norm_frame_avrg_so3_quad = np.empty(clnks_num)
            
    #         # Update uniaxial tension deformation gradient
    #         F, _ = F_func("uniaxial", lmbda)
    #         for clnk_indx in range(clnks_num):
    #             # Cross-link structure RVE mechanical response in the frame
    #             # averaging limit, as evaluated numerically via constrained
    #             # minimization
    #             (y_clnk_frame_avrg_so3, y_clnk_norm_frame_avrg_so3,
    #             gamma_clnk_frame_avrg_so3, W_clnk_chns_frame_avrg_so3,
    #             W_clnk_y_flucts_frame_avrg_so3) = clnk_frame_avrg_cnstrnd_mnmztn(
    #                 True, cfg.deformation.cnstrnd_mnmztn_scope,
    #                 cfg.deformation.cnstrnd_mnmztn_method, rng, F, so3_quad,
    #                 y_clnks_frame_avrg_so3_init[clnk_indx], n_clnks[clnk_indx],
    #                 b_clnks[clnk_indx], X_clnks[clnk_indx],
    #                 w_c_func_clnks[clnk_indx], w_c_args_clnks[clnk_indx],
    #                 d2w_c__dy_clnk_dy_clnk_func_clnks[clnk_indx],
    #                 d2w_c__dy_clnk_dy_clnk_args_clnks[clnk_indx],
    #                 w_c_dfrmtn_func_clnks[clnk_indx],
    #                 w_c_dfrmtn_args_clnks[clnk_indx])
    #             # Interrogate chain extensibility limit
    #             max_gamma_clnks[clnk_indx] = np.max(gamma_clnk_frame_avrg_so3)
    #             any_nan_gamma_clnks[clnk_indx] = np.any(
    #                 np.isnan(gamma_clnk_frame_avrg_so3))
    #             # Cross-link chain free energy
    #             W_clnks_chns_frame_avrg_so3_quad[clnk_indx] = (
    #                 W_clnk_chns_frame_avrg_so3_quad_eval(
    #                     so3_quad, sph_quad_symmtry, W_clnk_chns_frame_avrg_so3)
    #             )
    #             # Cross-link junction fluctuation free energy
    #             W_clnks_y_flucts_frame_avrg_so3_quad[clnk_indx] = (
    #                 W_clnk_y_flucts_frame_avrg_so3_quad_eval(
    #                     so3_quad, sph_quad_symmtry, W_clnk_y_flucts_frame_avrg_so3)
    #             )
    #             # Cross-link junction position
    #             y_clnks_frame_avrg_so3[clnk_indx] = y_clnk_frame_avrg_so3
    #             y_clnks_norm_frame_avrg_so3_quad[clnk_indx] = (
    #                 y_clnk_norm_frame_avrg_so3_quad_eval(
    #                     so3_quad, sph_quad_symmtry, y_clnk_norm_frame_avrg_so3)
    #             )
    #         # Exit if any chain meets/exceeds extensibility limit
    #         if np.max(max_gamma_clnks) >= 1. or np.any(any_nan_gamma_clnks):
    #             break
    #         else:
    #             # Print progress
    #             lmbda_list.append(lmbda)
    #             W_clnks_chns_frame_avrg_so3_quad_lmbda_list.append(
    #                 W_clnks_chns_frame_avrg_so3_quad)
    #             W_clnks_y_flucts_frame_avrg_so3_quad_lmbda_list.append(
    #                 W_clnks_y_flucts_frame_avrg_so3_quad)
    #             y_clnks_norm_frame_avrg_so3_quad_lmbda_list.append(
    #                 y_clnks_norm_frame_avrg_so3_quad)
    #             # Advance uniaxial tension step
    #             lmbda_num_steps += 1
    #             lmbda += cfg.deformation.lmbda_step_size
    #             y_clnks_frame_avrg_so3_init = y_clnks_frame_avrg_so3

    #     # Generate filenames and save data
    #     lmbda_filename = filename_prefix + "-lmbda" + ".npy"
    #     W_clnks_chns_frame_avrg_so3_quad_lmbda_filename = (
    #         filename_prefix + "-W_clnks_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    #     )
    #     W_clnks_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
    #         filename_prefix + "-W_clnks_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    #     )
    #     y_clnks_norm_frame_avrg_so3_quad_lmbda_filename = (
    #         filename_prefix + "-y_clnks_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    #     )
    #     np.save(lmbda_filename, np.asarray(lmbda_list))
    #     np.save(
    #         W_clnks_chns_frame_avrg_so3_quad_lmbda_filename,
    #         np.asarray(W_clnks_chns_frame_avrg_so3_quad_lmbda_list))
    #     np.save(
    #         W_clnks_y_flucts_frame_avrg_so3_quad_lmbda_filename,
    #         np.asarray(W_clnks_y_flucts_frame_avrg_so3_quad_lmbda_list))
    #     np.save(
    #         y_clnks_norm_frame_avrg_so3_quad_lmbda_filename,
    #         np.asarray(y_clnks_norm_frame_avrg_so3_quad_lmbda_list))

        # Stop timer and return evaluation result
        end_time = time.perf_counter()
        return polymer_ntwrk_chem_indx, True, end_time-start_time
    except Exception:
        return polymer_ntwrk_chem_indx, False, traceback.format_exc()

@hydra.main(
        version_base=None,
        config_path="../configs/clnk_flucts",
        config_name="config")
def main(cfg: DictConfig) -> None:
    num_polymer_ntwrk_chems = len(cfg.topology.n)
    seeds = (
        np.random.SeedSequence(cfg.deformation.seed).generate_state(
            num_polymer_ntwrk_chems)
    )

    with ProcessPoolExecutor(max_workers=cfg.deformation.num_workers,
                             mp_context=get_context(cfg.deformation.context),
                             max_tasks_per_child=cfg.deformation.max_tasks_per_child) as ex:
        polymer_ntwrk_chems = {ex.submit(polymer_ntwrk_eval, (polymer_ntwrk_chem_indx, int(seeds[polymer_ntwrk_chem_indx]), cfg)): polymer_ntwrk_chem_indx
                               for polymer_ntwrk_chem_indx in range(num_polymer_ntwrk_chems)}
        for polymer_ntwrk_chem in as_completed(polymer_ntwrk_chems):
            polymer_ntwrk_chem_id = (
                polymer_ntwrk_chems[polymer_ntwrk_chem]
            )
            try:
                _, okay, info = polymer_ntwrk_chem.result()
                if okay:
                    print(
                        f"polymer_ntwrk_chem {polymer_ntwrk_chem_id}: done in {info:.0f}s",
                        flush=True)
                else:
                    print(
                        f"polymer_ntwrk_chem {polymer_ntwrk_chem_id}: FAILED\n{info}",
                        flush=True)
            except Exception as e:
                print(
                    f"polymer_ntwrk_chem {polymer_ntwrk_chem_id}: pool-level failure: {e!r}",
                    flush=True)

if __name__ == "__main__":
    start_time = time.perf_counter()
    main()
    end_time = time.perf_counter()

    execution_time = end_time - start_time
    print(f"Morovati-Dargazany polymer network cross-link RVE deformation analysis took {execution_time} seconds to run")