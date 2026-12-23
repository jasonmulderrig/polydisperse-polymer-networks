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
from src.helpers.chain_segment_number import n_init_func
from src.helpers.clnk_structure import (
    recommended_X_hat_clnks_func,
    recommended_clnk_init_func
)
from src.helpers.clnk_structure_dispersity import (
    geometrically_isomorphic_set_clnks_symmetric_under_chain_permutation_assembly
)
from src.helpers.polydisperse_polymer_network import (
    crosslinked_polydisperse_end_linked_polymer_network_universe,
    crosslinked_polydisperse_end_linked_phantom_polymer_network,
    crosslinked_polydisperse_end_linked_phantom_polymer_network_gel,
    load_bearing_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel
)
from src.helpers.graph_analysis import (
    edges_and_edges_attr_to_sparse_nghbr_arr_and_sparse_nghbr_attr_arr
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

        # Initialize the salient chain segment numbers
        n_tuple = tuple(cfg.topology.n[polymer_ntwrk_chem_indx])
        n, N = n_init_func(cfg.topology.n_init, n_tuple)

        # Recommended unit cross-link structure RVEs
        recommended_X_hat_clnks = recommended_X_hat_clnks_func(
            type_8_chn_clnk=cfg.topology.type_8_chn_clnk)

        # Initialize a list of arrays corresponding to the salient chain
        # segment numbers in the cross-link structures in the network
        n_clnks_lb_gel = []
        for k_indx in range(k_num):
            n_clnks_lb_gel_k, _ = (
                geometrically_isomorphic_set_clnks_symmetric_under_chain_permutation_assembly(
                    n, np.ones(N)/N, recommended_X_hat_clnks[k_indx])
            )
            n_clnks_lb_gel.append(
                np.sort(
                    np.unique(np.atleast_2d(n_clnks_lb_gel_k), axis=0), axis=1))

        # Collect the salient chain segment numbers in each cross-link
        # structure in one list (on a cross-link structure-by-cross-link
        # structure basis), and save the salient chain segment numbers
        # in the cross-link structures
        n_clnks_lb_gel_list = []
        for k_indx in range(k_num):
            for clnk_indx in range(np.shape(n_clnks_lb_gel[k_indx])[0]):
                n_clnks_lb_gel_list.append(n_clnks_lb_gel[k_indx][clnk_indx])
        clnks_lb_gel_num = len(n_clnks_lb_gel_list)
        for clnk_indx in range(clnks_lb_gel_num):
            n_clnk_lb_gel = n_clnks_lb_gel_list[clnk_indx]
            assert np.ndim(n_clnk_lb_gel) == 1
            n_clnk_lb_gel_filename = (
                filename_prefix + f"-clnk_indx_{clnk_indx:d}" + "-n_clnk_lb_gel"
                + ".npy"
            )
            np.save(n_clnk_lb_gel_filename, n_clnk_lb_gel)
        
        # Synthesize (in silico) and extract multiple load-bearing
        # cross-linked polydisperse end-linked phantom polymer network
        # gels along with the chain segment numbers of the cross-links
        # of varying degrees. Determine the proportion of each
        # cross-link structure in the load-bearing network gels, i.e.,
        # the probability distribution of load-bearing cross-link
        # structures.
        num_ntwrks = len(cfg.topology.p_n_args[polymer_ntwrk_chem_indx])
        for ntwrk_indx in range(num_ntwrks):
            # Initialize a list of arrays corresponding to the number of
            # times each particular cross-link structure with varying
            # degrees appears in each load-bearing network gel replicate
            ntwrk_n_clnks_lb_gel_count_replcts = []
            for k_indx in range(k_num):
                ntwrk_n_clnks_lb_gel_count_replcts.append(
                    np.zeros(
                        (np.shape(n_clnks_lb_gel[k_indx])[0],
                         cfg.topology.num_replcts), dtype=int))

            # Initialize an array of the number of cross-links in each
            # load-bearing network gel replicate
            en_ntwrk_lb_gel_replcts = np.zeros(
                cfg.topology.num_replcts, dtype=int)

            # Initialize a list of arrays corresponding to the
            # probability distribution of cross-link structures with
            # varying degrees in each load-bearing network gel replicate
            # and averaged over all load-bearing network gel replicates
            # (with proper normalization enforced)
            ntwrk_p_clnks_lb_gel_replcts = []
            ntwrk_p_clnks_lb_gel = []
            for k_indx in range(k_num):
                ntwrk_p_clnks_lb_gel_replcts.append(
                    np.zeros(
                        (np.shape(n_clnks_lb_gel[k_indx])[0],
                         cfg.topology.num_replcts)))
                ntwrk_p_clnks_lb_gel.append(
                    np.zeros(np.shape(n_clnks_lb_gel[k_indx])[0]))
            
            # Extract and format chain segment number probability
            # distribution parameters
            p_n_dist = (
                cfg.topology.p_n_args[polymer_ntwrk_chem_indx][ntwrk_indx][0]
            )
            p_n_p_args = tuple(
                cfg.topology.p_n_args[polymer_ntwrk_chem_indx][ntwrk_indx][1])
            p = cfg.topology.p_n_args[polymer_ntwrk_chem_indx][ntwrk_indx][1][0]
            p_n_n_args = tuple(
                cfg.topology.p_n_args[polymer_ntwrk_chem_indx][ntwrk_indx][2])
            assert n_tuple == p_n_n_args
            
            for replct_indx in range(cfg.topology.num_replcts):
                # Initialize a list of arrays corresponding to the chain
                # segment numbers of the cross-links in the load-bearing
                # network gel with varying degrees
                ntwrk_n_clnks_lb_gel_replct = []
                for k_indx in range(k_num):
                    ntwrk_n_clnks_lb_gel_replct.append(
                        np.atleast_2d(np.zeros(k[k_indx])))
                    
                while True:
                    # Synthesize (in silico) the cross-linked
                    # polydisperse end-linked polymer network universe
                    universe = (
                        crosslinked_polydisperse_end_linked_polymer_network_universe(
                            cfg.topology.polymer_comp, cfg.topology.n_init,
                            n_tuple, p_n_dist, p_n_p_args, p_n_n_args,
                            cfg.topology.en, cfg.topology.f, cfg.topology.chi,
                            cfg.topology.cnvrsn, cfg.topology.cnvrsn_param,
                            cfg.topology.relax_clnks)
                    )

                    # Extract the phantom network representation of the
                    # cross-linked polydisperse end-linked polymer
                    # network
                    (_, b, _, coords, core_nodes_type, conn_chns, r_chns, n_chns) = (
                        crosslinked_polydisperse_end_linked_phantom_polymer_network(
                            cfg.topology.polymer_comp, universe)
                    )

                    # Extract the number of nodes in the cross-linked
                    # polydisperse end-linked phantom polymer network
                    en_phntm_ntwrk = np.shape(coords)[0]

                    # Extract the cross-linked polydisperse end-linked
                    # phantom polymer network gel via extracting the
                    # largest connected component of the phantom network
                    conn_chns_gel, r_chns_gel, n_chns_gel, _, _, _ = (
                        crosslinked_polydisperse_end_linked_phantom_polymer_network_gel(
                            en_phntm_ntwrk, cfg.topology.f, core_nodes_type,
                            conn_chns, r_chns, n_chns)
                    )

                    # If no network gel component exists, then repeat
                    # the in silico synthesis and extraction of the
                    # cross-linked polydisperse end-linked phantom
                    # polymer network gel. Otherwise, carry on.
                    if np.size(conn_chns_gel) == 0:
                        print_str = (
                            "The prior in silico synthesized "
                            + "cross-linked polydisperse end-linked "
                            + "polymer network did not contain an "
                            + "network gel component. The in silico "
                            + "synthesis procedure is being repeated."
                        )
                        print(print_str)
                    else: break
                
                # Extract the load-bearing portion of the cross-linked
                # polydisperse end-linked phantom polymer network gel
                # (where dangling chains and primary loops are removed)
                (conn_chns_lb_gel, _, n_chns_lb_gel, _, _, _, _, _, _, _) = (
                    load_bearing_crosslinked_polydisperse_end_linked_phantom_polymer_network_gel(
                        en_phntm_ntwrk, cfg.topology.f, core_nodes_type,
                        conn_chns_gel, r_chns_gel, n_chns_gel)
                )
                
                # Represent the load-bearing cross-linked polydisperse
                # end-linked phantom polymer network gel in sparse
                # adjacency array format
                sparse_nghbr_chns_lb_gel_arr, sparse_nghbr_n_chns_lb_gel_arr = (
                    edges_and_edges_attr_to_sparse_nghbr_arr_and_sparse_nghbr_attr_arr(
                        en_phntm_ntwrk, cfg.topology.f, conn_chns_lb_gel,
                        binary_edges_type=None, edges_attr=n_chns_lb_gel,
                        symmtry=True, antisymmtry=False)
                )
                
                # Calculate the degree of each node in the load-bearing
                # cross-linked polydisperse end-linked phantom polymer
                # network gel
                lb_gel_k = np.count_nonzero(sparse_nghbr_chns_lb_gel_arr, axis=1)
                
                # Extract and store the chain segment numbers of the
                # load-bearing cross-links
                for k_indx in range(k_num):
                    # Extract, retain, and store the chain segment
                    # numbers from the load-bearing cross-links of a
                    # particular degree k. This extraction exploits the
                    # fact that the sparse neighbor array is sorted with
                    # left-padded zero entries.
                    n_clnks_lb_gel_k = (
                        sparse_nghbr_n_chns_lb_gel_arr[lb_gel_k==k[k_indx], cfg.topology.f-k[k_indx]:]
                    )
                    ntwrk_n_clnks_lb_gel_replct[k_indx] = np.vstack(
                        (ntwrk_n_clnks_lb_gel_replct[k_indx],
                         np.sort(n_clnks_lb_gel_k, axis=1)))
                # Remove padded first row entry of zeros
                for k_indx in range(k_num):
                    ntwrk_n_clnks_lb_gel_replct[k_indx] = (
                        ntwrk_n_clnks_lb_gel_replct[k_indx][1:]
                    )

                # Count the number of times each particular cross-link
                # structure appears in each load-bearing network gel
                # replicate
                for k_indx in range(k_num):
                    (unique_n_clnks_lb_gel_replct,
                     unique_n_clnks_lb_gel_count_replct) = np.unique(
                        ntwrk_n_clnks_lb_gel_replct[k_indx], axis=0,
                        return_counts=True)
                    unique_n_clnks_lb_gel_replct = np.atleast_2d(
                        unique_n_clnks_lb_gel_replct)
                    unique_n_clnks_lb_gel_count_replct = np.atleast_1d(
                        unique_n_clnks_lb_gel_count_replct)
                    for unique_clnk_indx in range(np.shape(unique_n_clnks_lb_gel_replct)[0]):
                        for clnk_indx in range(np.shape(n_clnks_lb_gel[k_indx])[0]):
                            if np.allclose(unique_n_clnks_lb_gel_replct[unique_clnk_indx], n_clnks_lb_gel[k_indx][clnk_indx]):
                                ntwrk_n_clnks_lb_gel_count_replcts[k_indx][clnk_indx, replct_indx] = (
                                    unique_n_clnks_lb_gel_count_replct[unique_clnk_indx]
                                )
                                break

            # Calculate the number of cross-links in each load-bearing
            # network gel replicate
            for replct_indx in range(cfg.topology.num_replcts):
                en_ntwrk_lb_gel_replct = 0
                for k_indx in range(k_num):
                    en_ntwrk_lb_gel_replct += np.sum(
                        ntwrk_n_clnks_lb_gel_count_replcts[k_indx][:, replct_indx])
                en_ntwrk_lb_gel_replcts[replct_indx] = en_ntwrk_lb_gel_replct

            # Calculate the probability distribution of cross-link
            # structures in each load-bearing network gel replicate
            for k_indx in range(k_num):
                for clnk_indx in range(np.shape(n_clnks_lb_gel[k_indx])[0]):
                    for replct_indx in range(cfg.topology.num_replcts):
                        ntwrk_p_clnks_lb_gel_replcts[k_indx][clnk_indx, replct_indx] = (
                            ntwrk_n_clnks_lb_gel_count_replcts[k_indx][clnk_indx, replct_indx]
                            / en_ntwrk_lb_gel_replcts[replct_indx]
                        )

            # Calculate the probability distribution of cross-link
            # structures averaged over all load-bearing network gel
            # replicates (with proper normalization enforced)
            for k_indx in range(k_num):
                for clnk_indx in range(np.shape(n_clnks_lb_gel[k_indx])[0]):
                    ntwrk_p_clnks_lb_gel[k_indx][clnk_indx] = np.mean(
                        ntwrk_p_clnks_lb_gel_replcts[k_indx][clnk_indx, :])
            ntwrk_p_clnks_lb_gel_sum = 0.
            for k_indx in range(k_num):
                for clnk_indx in range(np.shape(n_clnks_lb_gel[k_indx])[0]):
                    ntwrk_p_clnks_lb_gel_sum += ntwrk_p_clnks_lb_gel[k_indx][clnk_indx]
            for k_indx in range(k_num):
                for clnk_indx in range(np.shape(n_clnks_lb_gel[k_indx])[0]):
                    ntwrk_p_clnks_lb_gel[k_indx][clnk_indx] /= ntwrk_p_clnks_lb_gel_sum

            # Save the probability distribution of the load-bearing
            # cross-link structures in this network in the same order
            # that the salient chain segment numbers were saved
            ntwrk_p_filename = (
                filename_prefix + f"-ntwrk_indx_{ntwrk_indx:d}" + "-p" + ".npy"
            )
            np.save(ntwrk_p_filename, np.asarray(p))
            ntwrk_p_clnks_lb_gel_list = []
            for k_indx in range(k_num):
                for clnk_indx in range(np.shape(n_clnks_lb_gel[k_indx])[0]):
                    ntwrk_p_clnks_lb_gel_list.append(
                        ntwrk_p_clnks_lb_gel[k_indx][clnk_indx])
            ntwrk_p_clnks_lb_gel_filename = (
                filename_prefix + f"-ntwrk_indx_{ntwrk_indx:d}"
                + "-p_clnks_lb_gel" + ".npy"
            )
            np.save(
                ntwrk_p_clnks_lb_gel_filename,
                np.asarray(ntwrk_p_clnks_lb_gel_list))

        # Initialize the monomer length, nondimensional segment
        # stiffness, nondimensional characteristic segment potential
        # energy scale, and the polymer chain model string for each
        # chain in each load-bearing cross-link structure
        b_clnks_lb_gel_list = []
        kappa_n_clnks_lb_gel_list = []
        zeta_n_char_clnks_lb_gel_list = []
        w_c_dist_clnks_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            b_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx]))
            kappa_n_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx]))
            zeta_n_char_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx]))
            w_c_dist_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype="U28"))
        for clnk_indx in range(clnks_lb_gel_num):
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                b_clnks_lb_gel_list[clnk_indx][chn_indx] = b
                kappa_n_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    cfg.topology.kappa_n
                )
                zeta_n_char_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    cfg.topology.zeta_n_char
                )
                w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    cfg.topology.w_c_dist
                )
        # Save the monomer length in each chain in each load-bearing
        # cross-link structure
        for clnk_indx in range(clnks_lb_gel_num):
            b_clnk_lb_gel = b_clnks_lb_gel_list[clnk_indx]
            assert np.ndim(b_clnk_lb_gel) == 1
            b_clnk_lb_gel_filename = (
                filename_prefix + f"-clnk_indx_{clnk_indx:d}" + "-b_clnk_lb_gel"
                + ".npy"
            )
            np.save(b_clnk_lb_gel_filename, b_clnk_lb_gel)

        # Gather all possible types of critical/fundamental
        # absolute/equilibrium chain stretches for each chain in each
        # load-bearing cross-link structure
        gamma_crits_clnks_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            gamma_crits_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype=object))
        for clnk_indx in range(clnks_lb_gel_num):
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                gamma_crits_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_gamma_crits_func(
                        w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx],
                        kappa_n_clnks_lb_gel_list[clnk_indx][chn_indx],
                        zeta_n_char_clnks_lb_gel_list[clnk_indx][chn_indx])
                )

        # Extract the nondimensional polymer chain free energy function
        # and the nondimensional first and second derivatives of the
        # polymer chain free energy with respect to the cross-link
        # junction position function for each chain in each load-bearing
        # cross-link structure
        w_c_func_clnks_lb_gel_list = []
        w_c_args_clnks_lb_gel_list = []
        dw_c__dy_clnk_func_clnks_lb_gel_list = []
        dw_c__dy_clnk_args_clnks_lb_gel_list = []
        d2w_c__dy_clnk_dy_clnk_func_clnks_lb_gel_list = []
        d2w_c__dy_clnk_dy_clnk_args_clnks_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            w_c_func_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype=object))
            w_c_args_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype=object))
            dw_c__dy_clnk_func_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype=object))
            dw_c__dy_clnk_args_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype=object))
            d2w_c__dy_clnk_dy_clnk_func_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype=object))
            d2w_c__dy_clnk_dy_clnk_args_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype=object))
        for clnk_indx in range(clnks_lb_gel_num):
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                w_c_func_clnks_lb_gel_list[clnk_indx][chn_indx] = master_w_c_func(
                    w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx])
                w_c_args_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_w_c_args_func(
                        w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx],
                        kappa_n_clnks_lb_gel_list[clnk_indx][chn_indx],
                        zeta_n_char_clnks_lb_gel_list[clnk_indx][chn_indx],
                        gamma_crits_clnks_lb_gel_list[clnk_indx][chn_indx])
                )
                dw_c__dy_clnk_func_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_dw_c__dy_clnk_func(
                        w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx])
                )
                dw_c__dy_clnk_args_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_dw_c__dy_clnk_args_func(
                        w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx],
                        kappa_n_clnks_lb_gel_list[clnk_indx][chn_indx],
                        zeta_n_char_clnks_lb_gel_list[clnk_indx][chn_indx],
                        gamma_crits_clnks_lb_gel_list[clnk_indx][chn_indx])
                )
                d2w_c__dy_clnk_dy_clnk_func_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_d2w_c__dy_clnk_dy_clnk_func(
                        w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx])
                )
                d2w_c__dy_clnk_dy_clnk_args_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_d2w_c__dy_clnk_dy_clnk_args_func(
                        w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx],
                        kappa_n_clnks_lb_gel_list[clnk_indx][chn_indx],
                        zeta_n_char_clnks_lb_gel_list[clnk_indx][chn_indx],
                        gamma_crits_clnks_lb_gel_list[clnk_indx][chn_indx])
                )

        # Initialize the polymer chain deformation free energy function
        # string for each chain in each load-bearing cross-link
        # structure
        w_c_dfrmtn_dist_clnks_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            w_c_dfrmtn_dist_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype="U26"))
        for clnk_indx in range(clnks_lb_gel_num):
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                w_c_dfrmtn_dist_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    cfg.topology.w_c_dfrmtn_dist
                )

        # Extract the nondimensional polymer chain deformation free
        # energy function for each chain in each load-bearing cross-link
        # structure
        w_c_dfrmtn_func_clnks_lb_gel_list = []
        w_c_dfrmtn_args_clnks_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            w_c_dfrmtn_func_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype=object))
            w_c_dfrmtn_args_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx], dtype=object))
        for clnk_indx in range(clnks_lb_gel_num):
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                w_c_dfrmtn_func_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_w_c_dfrmtn_func(
                        w_c_dfrmtn_dist_clnks_lb_gel_list[clnk_indx][chn_indx])
                )
                w_c_dfrmtn_args_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_w_c_dfrmtn_args_func(
                        w_c_dfrmtn_dist_clnks_lb_gel_list[clnk_indx][chn_indx])
                )

        # Calculate the critical absolute/equilibrium polymer chain
        # stretch for each chain in each load-bearing cross-link
        # structure
        gamma_crit_clnks_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            gamma_crit_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx]))
        for clnk_indx in range(clnks_lb_gel_num):
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                gamma_crit_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_gamma_crit_func(
                        w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx],
                        kappa_n_clnks_lb_gel_list[clnk_indx][chn_indx],
                        zeta_n_char_clnks_lb_gel_list[clnk_indx][chn_indx])
                )
        
        # Calculate the critical polymer chain contour length for each
        # chain in each load-bearing cross-link structure
        r_crit_clnks_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            r_crit_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx]))
        for clnk_indx in range(clnks_lb_gel_num):
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                r_crit_clnks_lb_gel_list[clnk_indx][chn_indx] = r_func(
                    gamma_crit_clnks_lb_gel_list[clnk_indx][chn_indx],
                    n_clnks_lb_gel_list[clnk_indx][chn_indx],
                    b_clnks_lb_gel_list[clnk_indx][chn_indx])
        
        # Calculate the root-mean-square absolute/equilibrium polymer
        # chain stretch for each chain in each load-bearing cross-link
        # structure
        gamma_rms_clnks_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            gamma_rms_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx]))
        for clnk_indx in range(clnks_lb_gel_num):
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                gamma_rms_args = master_gamma_rms_args_func(
                    w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx],
                    kappa_n_clnks_lb_gel_list[clnk_indx][chn_indx],
                    zeta_n_char_clnks_lb_gel_list[clnk_indx][chn_indx],
                    gamma_crits_clnks_lb_gel_list[clnk_indx][chn_indx])
                gamma_rms_clnks_lb_gel_list[clnk_indx][chn_indx] = (
                    master_gamma_rms_func(
                        points, weights, n_clnks_lb_gel_list[clnk_indx][chn_indx],
                        gamma_crit_clnks_lb_gel_list[clnk_indx][chn_indx],
                        cfg.deformation.gamma_n_hat_inc,
                        w_c_dist_clnks_lb_gel_list[clnk_indx][chn_indx],
                        w_c_func_clnks_lb_gel_list[clnk_indx][chn_indx],
                        w_c_args_clnks_lb_gel_list[clnk_indx][chn_indx],
                        gamma_rms_args)
                )

        # Calculate the root-mean-square polymer chain length on a
        # chain-by-chain basis in each load-bearing cross-link structure
        r_rms_clnks_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            r_rms_clnks_lb_gel_list.append(
                np.empty_like(n_clnks_lb_gel_list[clnk_indx]))
        for clnk_indx in range(clnks_lb_gel_num):
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                r_rms_clnks_lb_gel_list[clnk_indx][chn_indx] = r_func(
                    gamma_rms_clnks_lb_gel_list[clnk_indx][chn_indx],
                    n_clnks_lb_gel_list[clnk_indx][chn_indx],
                    b_clnks_lb_gel_list[clnk_indx][chn_indx])

        # Initialize the load-bearing cross-link structures
        X_clnks_lb_gel_list = []
        omega_clnks_init_lb_gel_list = []
        y_clnks_init_lb_gel_list = []
        gamma_clnks_init_lb_gel_list = []
        for clnk_indx in range(clnks_lb_gel_num):
            X_clnk_lb_gel, omega_clnk_init_lb_gel, y_clnk_init_lb_gel = (
                recommended_clnk_init_func(
                    r_rms_clnks_lb_gel_list[clnk_indx],
                    type_8_chn_clnk=cfg.topology.type_8_chn_clnk)
            )
            X_clnks_lb_gel_list.append(X_clnk_lb_gel)
            omega_clnks_init_lb_gel_list.append(omega_clnk_init_lb_gel)
            y_clnks_init_lb_gel_list.append(y_clnk_init_lb_gel)
            r_clnk_init_lb_gel = X_clnk_lb_gel - y_clnk_init_lb_gel
            gamma_clnk_init_lb_gel = np.zeros(
                np.shape(n_clnks_lb_gel_list[clnk_indx])[0])
            for chn_indx in range(np.shape(n_clnks_lb_gel_list[clnk_indx])[0]):
                gamma_clnk_init_lb_gel[chn_indx] = gamma_func(
                    np.linalg.norm(r_clnk_init_lb_gel[chn_indx]),
                    n_clnks_lb_gel_list[clnk_indx][chn_indx],
                    b_clnks_lb_gel_list[clnk_indx][chn_indx])
            gamma_clnks_init_lb_gel_list.append(gamma_clnk_init_lb_gel)

        # Verify that all initial cross-link positions coincide with the
        # origin in each load-bearing cross-link structure
        for clnk_indx in range(clnks_lb_gel_num):
            if not np.allclose(y_clnks_init_lb_gel_list[clnk_indx], np.zeros(3)):
                error_str = (
                    "The initial position of a cross-link is not at the "
                    + "origin."
                )
                raise ValueError(error_str)

        # Data list initialization
        lmbda_list = []
        W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_list = []
        W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_list = []
        y_clnks_lb_gel_norm_frame_avrg_so3_quad_lmbda_list = []

        # Uniaxial tension deformation
        y_clnks_lb_gel_frame_avrg_so3_init = np.zeros(
            (clnks_lb_gel_num, so3_quad_num, 3))
        lmbda = cfg.deformation.lmbda_min
        lmbda_num_steps = 0
        while True:
            max_gamma_clnks_lb_gel = np.empty(clnks_lb_gel_num)
            any_nan_gamma_clnks_lb_gel = np.empty(clnks_lb_gel_num, dtype=bool)
            W_clnks_lb_gel_chns_frame_avrg_so3_quad = np.empty(clnks_lb_gel_num)
            W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad = np.empty(
                clnks_lb_gel_num)
            y_clnks_lb_gel_frame_avrg_so3 = np.empty(
                (clnks_lb_gel_num, so3_quad_num, 3))
            y_clnks_lb_gel_norm_frame_avrg_so3_quad = np.empty(clnks_lb_gel_num)
            
            # Update uniaxial tension deformation gradient
            F, _ = F_func("uniaxial", lmbda)
            for clnk_indx in range(clnks_lb_gel_num):
                # Load-bearing cross-link structure RVE mechanical
                # response in the frame averaging limit, as evaluated
                # numerically via constrained minimization
                (y_clnk_lb_gel_frame_avrg_so3, y_clnk_lb_gel_norm_frame_avrg_so3,
                 gamma_clnk_lb_gel_frame_avrg_so3,
                 W_clnk_lb_gel_chns_frame_avrg_so3,
                 W_clnk_lb_gel_y_flucts_frame_avrg_so3) = (
                    clnk_frame_avrg_cnstrnd_mnmztn(
                        True, cfg.deformation.cnstrnd_mnmztn_scope,
                        cfg.deformation.cnstrnd_mnmztn_method, rng, F, so3_quad,
                        y_clnks_lb_gel_frame_avrg_so3_init[clnk_indx],
                        n_clnks_lb_gel_list[clnk_indx],
                        b_clnks_lb_gel_list[clnk_indx],
                        X_clnks_lb_gel_list[clnk_indx],
                        w_c_func_clnks_lb_gel_list[clnk_indx],
                        w_c_args_clnks_lb_gel_list[clnk_indx],
                        d2w_c__dy_clnk_dy_clnk_func_clnks_lb_gel_list[clnk_indx],
                        d2w_c__dy_clnk_dy_clnk_args_clnks_lb_gel_list[clnk_indx],
                        w_c_dfrmtn_func_clnks_lb_gel_list[clnk_indx],
                        w_c_dfrmtn_args_clnks_lb_gel_list[clnk_indx])
                )
                # Interrogate chain extensibility limit
                max_gamma_clnks_lb_gel[clnk_indx] = np.max(
                    gamma_clnk_lb_gel_frame_avrg_so3)
                any_nan_gamma_clnks_lb_gel[clnk_indx] = np.any(
                    np.isnan(gamma_clnk_lb_gel_frame_avrg_so3))
                # Load-bearing cross-link chain free energy
                W_clnks_lb_gel_chns_frame_avrg_so3_quad[clnk_indx] = (
                    W_clnk_chns_frame_avrg_so3_quad_eval(
                        so3_quad, sph_quad_symmtry,
                        W_clnk_lb_gel_chns_frame_avrg_so3)
                )
                # Load-bearing cross-link junction fluctuation free
                # energy
                W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad[clnk_indx] = (
                    W_clnk_y_flucts_frame_avrg_so3_quad_eval(
                        so3_quad, sph_quad_symmtry,
                        W_clnk_lb_gel_y_flucts_frame_avrg_so3)
                )
                # Load-bearing cross-link junction position
                y_clnks_lb_gel_frame_avrg_so3[clnk_indx] = (
                    y_clnk_lb_gel_frame_avrg_so3
                )
                y_clnks_lb_gel_norm_frame_avrg_so3_quad[clnk_indx] = (
                    y_clnk_norm_frame_avrg_so3_quad_eval(
                        so3_quad, sph_quad_symmtry,
                        y_clnk_lb_gel_norm_frame_avrg_so3)
                )
            
            # Exit if any chain meets/exceeds extensibility limit
            if np.max(max_gamma_clnks_lb_gel) >= 1. or np.any(any_nan_gamma_clnks_lb_gel):
                break
            else:
                # Save progress
                lmbda_list.append(lmbda)
                W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_list.append(
                    W_clnks_lb_gel_chns_frame_avrg_so3_quad)
                W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_list.append(
                    W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad)
                y_clnks_lb_gel_norm_frame_avrg_so3_quad_lmbda_list.append(
                    y_clnks_lb_gel_norm_frame_avrg_so3_quad)
                # Advance uniaxial tension step
                lmbda_num_steps += 1
                lmbda += cfg.deformation.lmbda_step_size
                y_clnks_lb_gel_frame_avrg_so3_init = (
                    y_clnks_lb_gel_frame_avrg_so3
                )

        # Generate filenames and save data
        lmbda_filename = filename_prefix + "-lmbda" + ".npy"
        W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix + "-W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda"
            + ".npy"
        )
        W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix
            + "-W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
        )
        y_clnks_lb_gel_norm_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix + "-y_clnks_lb_gel_norm_frame_avrg_so3_quad_lmbda"
            + ".npy"
        )
        np.save(lmbda_filename, np.asarray(lmbda_list))
        np.save(
            W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_filename,
            np.asarray(W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_list))
        np.save(
            W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_filename,
            np.asarray(W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_list))
        np.save(
            y_clnks_lb_gel_norm_frame_avrg_so3_quad_lmbda_filename,
            np.asarray(y_clnks_lb_gel_norm_frame_avrg_so3_quad_lmbda_list))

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
    print(f"Morovati-Dargazany polymer network gel cross-link RVE deformation analysis took {execution_time} seconds to run")