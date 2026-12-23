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
import numpy as np
from src.file_io.file_io import filepath_str
from src.helpers.combinatorics import permutations_with_replacement
from src.helpers.means import efficiency_func

def logspace_int_val_with_anchor(n):
    n1 = (n + 1) // 2
    n2 = n - n1 + 1
    x1 = np.geomspace(5, 25, n1)
    x2 = np.geomspace(25, 100, n2)
    return np.concatenate((np.ceil(x1).astype(int), np.ceil(x2[1:]).astype(int)))

def n_clnk_init(args):
    k_indx, k, n_range, n_range_prefix, seed = args
    try:
        # Initialization of n, eta, and n_clnks
        n_sample_size = 20
        assert np.shape(n_range)[0] > n_sample_size
        n_sample_clnks_indcs = permutations_with_replacement(n_sample_size, k)
        n_mean_points = logspace_int_val_with_anchor(9)
        n_sum_points = np.multiply(n_mean_points, k, dtype=int)
        num_n_sum_points = np.shape(n_sum_points)[0]
        eta_points = np.linspace(0.95, 0.05, 19)
        num_eta_points = np.shape(eta_points)[0]
        eta_bin_tol = 0.0175
        clnk_buffer_num = 15
        n_clnks = np.zeros(
            (num_n_sum_points, num_eta_points, clnk_buffer_num, k), dtype=int)
        clnk_buffer_indcs = np.zeros(
            (num_n_sum_points, num_eta_points), dtype=int)

        # Create a seeded default random number generator
        rng = np.random.default_rng(seed)

        # Generate filename
        n_clnks_filename = (
            filepath_str("clnk_flucts") + f"k_{k:d}" + n_range_prefix
            + "-n_clnks" + ".npy"
        )
        
        # Start timer and loop counter
        start_time = time.perf_counter()
        end_time = time.perf_counter()
        loop_count = 0

        while end_time-start_time < 3600:
            n_sample = rng.choice(n_range, size=n_sample_size, replace=False)
            n_clnks_sample = np.unique(
                np.sort(n_sample[n_sample_clnks_indcs], axis=1), axis=0)
            n_clnks_sample_n_sum = np.sum(n_clnks_sample, axis=1, dtype=int)

            for n_sum_point_indx in range(num_n_sum_points):
                n_clnks_sample_n_sum_point_indcs = (
                    np.where(n_clnks_sample_n_sum==n_sum_points[n_sum_point_indx])[0]
                )
                if np.size(n_clnks_sample_n_sum_point_indcs) > 0:
                    n_clnks_subsample = np.atleast_2d(
                        n_clnks_sample[n_clnks_sample_n_sum_point_indcs])
                    num_clnks_subsample = np.shape(n_clnks_subsample)[0]
                    eta_clnks_subsample = np.zeros(num_clnks_subsample)
                    for clnk_subsample_indx in range(num_clnks_subsample):
                        eta_clnks_subsample[clnk_subsample_indx] = (
                            efficiency_func(
                                n_clnks_subsample[clnk_subsample_indx])
                        )
                    for eta_point_indx in range(num_eta_points):
                        eta_clnks_subsample_point_indcs = (
                            np.where(np.abs(eta_clnks_subsample-eta_points[eta_point_indx]) < eta_bin_tol)[0]
                        )
                        if np.size(eta_clnks_subsample_point_indcs) > 0:
                            n_clnks_subsubsample = np.atleast_2d(
                                n_clnks_subsample[eta_clnks_subsample_point_indcs])
                            eta_clnks_subsubsample = np.atleast_1d(
                                eta_clnks_subsample[eta_clnks_subsample_point_indcs])
                            n_clnks_subsubsample = (
                                n_clnks_subsubsample[np.argsort(np.abs(eta_clnks_subsubsample-eta_points[eta_point_indx]))]
                            )
                            for clnk_subsubsample_indx in range(np.shape(n_clnks_subsubsample)[0]):
                                if clnk_buffer_indcs[n_sum_point_indx, eta_point_indx] < clnk_buffer_num:
                                    if not np.any(np.all(n_clnks[n_sum_point_indx, eta_point_indx] == n_clnks_subsubsample[clnk_subsubsample_indx], axis=1)):
                                        n_clnks[n_sum_point_indx, eta_point_indx, clnk_buffer_indcs[n_sum_point_indx, eta_point_indx]] = (
                                            n_clnks_subsubsample[clnk_subsubsample_indx]
                                        )
                                        clnk_buffer_indcs[n_sum_point_indx, eta_point_indx] += 1
            if np.all(clnk_buffer_indcs == clnk_buffer_num): break
            loop_count += 1
            if loop_count % 10000 == 0: np.save(n_clnks_filename, n_clnks)
            end_time = time.perf_counter()
        np.save(n_clnks_filename, n_clnks)
        end_time = time.perf_counter()
        return k_indx, True, end_time-start_time
    except Exception:
        return k_indx, False, traceback.format_exc()

def main():
    k_list = [3, 3, 3, 4, 4, 4, 6, 6, 6]
    num_k = len(k_list)
    n_range_small = np.arange(3, 25+1, dtype=int)
    n_range_med = np.arange(5, 100+1, dtype=int)
    n_range_large = np.arange(10, 600+1, dtype=int)
    n_range_small_prefix = "-n_range_small"
    n_range_med_prefix = "-n_range_med"
    n_range_large_prefix = "-n_range_large"
    n_range_list = [
        n_range_small, n_range_med, n_range_large,
        n_range_small, n_range_med, n_range_large,
        n_range_small, n_range_med, n_range_large
    ]
    n_range_prefix_list = [
        n_range_small_prefix, n_range_med_prefix, n_range_large_prefix,
        n_range_small_prefix, n_range_med_prefix, n_range_large_prefix,
        n_range_small_prefix, n_range_med_prefix, n_range_large_prefix
    ]
    assert len(n_range_list) == num_k and len(n_range_prefix_list) == num_k
    seeds = np.random.SeedSequence(12345).generate_state(num_k)

    with ProcessPoolExecutor(max_workers=5,
                             mp_context=get_context("spawn"),
                             max_tasks_per_child=1) as ex:
        futures = {ex.submit(n_clnk_init, (indx, k_list[indx], n_range_list[indx], n_range_prefix_list[indx], int(seeds[indx]))): indx
                   for indx in range(num_k)}
        for fut in as_completed(futures):
            task_id = futures[fut]
            try:
                _, okay, info = fut.result()
                if okay:
                    print(f"task {task_id}: done in {info:.0f}s", flush=True)
                else:
                    print(f"task {task_id}: FAILED\n{info}", flush=True)
            except Exception as e:
                print(f"task {task_id}: pool-level failure: {e!r}", flush=True)

if __name__ == "__main__":
    start_time = time.perf_counter()
    main()
    end_time = time.perf_counter()

    execution_time = end_time - start_time
    print(f"Randomized cross-link structure initialization took {execution_time} seconds to run")