# Add current path to system path for direct execution
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

# Import logging
import logging
logging.disable(logging.WARNING)

# Import modules
import numpy as np
from src.file_io.file_io import filepath_str
from src.helpers.means import efficiency_func

def logspace_int_val_with_anchor(n):
    n1 = (n + 1) // 2
    n2 = n - n1 + 1
    x1 = np.geomspace(5, 25, n1)
    x2 = np.geomspace(25, 100, n2)
    return np.concatenate((np.ceil(x1).astype(int), np.ceil(x2[1:]).astype(int)))

if __name__ == "__main__":
    n_mean_points = logspace_int_val_with_anchor(9)
    num_n_mean_points = np.shape(n_mean_points)[0]
    eta_points = np.linspace(0.95, 0.05, 19)
    num_eta_points = np.shape(eta_points)[0]
    clnk_buffer_num = 15
    
    k_3_n_range_small_n_clnks_filename = (
        filepath_str("clnk_flucts") + "k_3-n_range_small-n_clnks" + ".npy"
    )
    k_3_n_range_med_n_clnks_filename = (
        filepath_str("clnk_flucts") + "k_3-n_range_med-n_clnks" + ".npy"
    )
    k_3_n_range_large_n_clnks_filename = (
        filepath_str("clnk_flucts") + "k_3-n_range_large-n_clnks" + ".npy"
    )

    k_3_n_range_small_n_clnks = np.load(k_3_n_range_small_n_clnks_filename)
    k_3_n_range_med_n_clnks = np.load(k_3_n_range_med_n_clnks_filename)
    k_3_n_range_large_n_clnks = np.load(k_3_n_range_large_n_clnks_filename)
    
    k_3_n_clnks = []
    eta_k_3_n_clnks = []
    for n_mean_point_indx in range(num_n_mean_points):
        k_3_n_clnks.append([])
        eta_k_3_n_clnks.append([])
        for eta_point_indx in range(num_eta_points):
            k_3_n_clnks[n_mean_point_indx].append([])
            eta_k_3_n_clnks[n_mean_point_indx].append([])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            for clnk_buffer_indx in range(clnk_buffer_num):
                if k_3_n_range_small_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx, 0] == 0: break
                else:
                    k_3_n_clnks[n_mean_point_indx][eta_point_indx].append(
                        k_3_n_range_small_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            for clnk_buffer_indx in range(clnk_buffer_num):
                if k_3_n_range_med_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx, 0] == 0: break
                else:
                    k_3_n_clnks[n_mean_point_indx][eta_point_indx].append(
                        k_3_n_range_med_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            for clnk_buffer_indx in range(clnk_buffer_num):
                if k_3_n_range_large_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx, 0] == 0: break
                else:
                    k_3_n_clnks[n_mean_point_indx][eta_point_indx].append(
                        k_3_n_range_large_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            if len(k_3_n_clnks[n_mean_point_indx][eta_point_indx]) == 0: continue
            else:
                k_3_n_clnks_subsubsample = np.atleast_2d(
                    np.asarray(k_3_n_clnks[n_mean_point_indx][eta_point_indx]))
                k_3_n_clnks_subsubsample = np.atleast_2d(np.unique(k_3_n_clnks_subsubsample, axis=0))
                num_clnks = np.shape(k_3_n_clnks_subsubsample)[0]
                eta_k_3_clnks_subsubsample = np.zeros(num_clnks)
                for clnk_indx in range(num_clnks):
                    eta_k_3_clnks_subsubsample[clnk_indx] = efficiency_func(
                        k_3_n_clnks_subsubsample[clnk_indx])
                eta_point_sorted_indcs = np.argsort(np.abs(eta_k_3_clnks_subsubsample-eta_points[eta_point_indx]))
                k_3_n_clnks[n_mean_point_indx][eta_point_indx] = k_3_n_clnks_subsubsample[eta_point_sorted_indcs]
                eta_k_3_n_clnks[n_mean_point_indx][eta_point_indx] = eta_k_3_clnks_subsubsample[eta_point_sorted_indcs]

    print("Randomly-initialized k = 3 cross-links")
    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            print("n_mean = {}, eta = {}".format(n_mean_points[n_mean_point_indx], eta_points[eta_point_indx]))
            if len(k_3_n_clnks[n_mean_point_indx][eta_point_indx]) == 0: print("None")
            else:
                # print("n_clnks = {}, eta_clnks = {}".format(k_3_n_clnks[n_mean_point_indx][eta_point_indx], eta_k_3_n_clnks[n_mean_point_indx][eta_point_indx]))
                print("n_clnk = {}, eta_clnk = {}".format(k_3_n_clnks[n_mean_point_indx][eta_point_indx][0], eta_k_3_n_clnks[n_mean_point_indx][eta_point_indx][0]))
    print("\n")
    
    k_4_n_range_small_n_clnks_filename = (
        filepath_str("clnk_flucts") + "k_4-n_range_small-n_clnks" + ".npy"
    )
    k_4_n_range_med_n_clnks_filename = (
        filepath_str("clnk_flucts") + "k_4-n_range_med-n_clnks" + ".npy"
    )
    k_4_n_range_large_n_clnks_filename = (
        filepath_str("clnk_flucts") + "k_4-n_range_large-n_clnks" + ".npy"
    )

    k_4_n_range_small_n_clnks = np.load(k_4_n_range_small_n_clnks_filename)
    k_4_n_range_med_n_clnks = np.load(k_4_n_range_med_n_clnks_filename)
    k_4_n_range_large_n_clnks = np.load(k_4_n_range_large_n_clnks_filename)
    
    k_4_n_clnks = []
    eta_k_4_n_clnks = []
    for n_mean_point_indx in range(num_n_mean_points):
        k_4_n_clnks.append([])
        eta_k_4_n_clnks.append([])
        for eta_point_indx in range(num_eta_points):
            k_4_n_clnks[n_mean_point_indx].append([])
            eta_k_4_n_clnks[n_mean_point_indx].append([])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            for clnk_buffer_indx in range(clnk_buffer_num):
                if k_4_n_range_small_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx, 0] == 0: break
                else:
                    k_4_n_clnks[n_mean_point_indx][eta_point_indx].append(
                        k_4_n_range_small_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            for clnk_buffer_indx in range(clnk_buffer_num):
                if k_4_n_range_med_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx, 0] == 0: break
                else:
                    k_4_n_clnks[n_mean_point_indx][eta_point_indx].append(
                        k_4_n_range_med_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            for clnk_buffer_indx in range(clnk_buffer_num):
                if k_4_n_range_large_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx, 0] == 0: break
                else:
                    k_4_n_clnks[n_mean_point_indx][eta_point_indx].append(
                        k_4_n_range_large_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            if len(k_4_n_clnks[n_mean_point_indx][eta_point_indx]) == 0: continue
            else:
                k_4_n_clnks_subsubsample = np.atleast_2d(
                    np.asarray(k_4_n_clnks[n_mean_point_indx][eta_point_indx]))
                k_4_n_clnks_subsubsample = np.atleast_2d(np.unique(k_4_n_clnks_subsubsample, axis=0))
                num_clnks = np.shape(k_4_n_clnks_subsubsample)[0]
                eta_k_4_clnks_subsubsample = np.zeros(num_clnks)
                for clnk_indx in range(num_clnks):
                    eta_k_4_clnks_subsubsample[clnk_indx] = efficiency_func(
                        k_4_n_clnks_subsubsample[clnk_indx])
                eta_point_sorted_indcs = np.argsort(np.abs(eta_k_4_clnks_subsubsample-eta_points[eta_point_indx]))
                k_4_n_clnks[n_mean_point_indx][eta_point_indx] = k_4_n_clnks_subsubsample[eta_point_sorted_indcs]
                eta_k_4_n_clnks[n_mean_point_indx][eta_point_indx] = eta_k_4_clnks_subsubsample[eta_point_sorted_indcs]

    print("Randomly-initialized k = 4 cross-links")
    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            print("n_mean = {}, eta = {}".format(n_mean_points[n_mean_point_indx], eta_points[eta_point_indx]))
            if len(k_4_n_clnks[n_mean_point_indx][eta_point_indx]) == 0: print("None")
            else:
                # print("n_clnks = {}, eta_clnks = {}".format(k_4_n_clnks[n_mean_point_indx][eta_point_indx], eta_k_4_n_clnks[n_mean_point_indx][eta_point_indx]))
                print("n_clnk = {}, eta_clnk = {}".format(k_4_n_clnks[n_mean_point_indx][eta_point_indx][0], eta_k_4_n_clnks[n_mean_point_indx][eta_point_indx][0]))
    print("\n")

    k_6_n_range_small_n_clnks_filename = (
        filepath_str("clnk_flucts") + "k_6-n_range_small-n_clnks" + ".npy"
    )
    k_6_n_range_med_n_clnks_filename = (
        filepath_str("clnk_flucts") + "k_6-n_range_med-n_clnks" + ".npy"
    )
    k_6_n_range_large_n_clnks_filename = (
        filepath_str("clnk_flucts") + "k_6-n_range_large-n_clnks" + ".npy"
    )

    k_6_n_range_small_n_clnks = np.load(k_6_n_range_small_n_clnks_filename)
    k_6_n_range_med_n_clnks = np.load(k_6_n_range_med_n_clnks_filename)
    k_6_n_range_large_n_clnks = np.load(k_6_n_range_large_n_clnks_filename)
    
    k_6_n_clnks = []
    eta_k_6_n_clnks = []
    for n_mean_point_indx in range(num_n_mean_points):
        k_6_n_clnks.append([])
        eta_k_6_n_clnks.append([])
        for eta_point_indx in range(num_eta_points):
            k_6_n_clnks[n_mean_point_indx].append([])
            eta_k_6_n_clnks[n_mean_point_indx].append([])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            for clnk_buffer_indx in range(clnk_buffer_num):
                if k_6_n_range_small_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx, 0] == 0: break
                else:
                    k_6_n_clnks[n_mean_point_indx][eta_point_indx].append(
                        k_6_n_range_small_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            for clnk_buffer_indx in range(clnk_buffer_num):
                if k_6_n_range_med_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx, 0] == 0: break
                else:
                    k_6_n_clnks[n_mean_point_indx][eta_point_indx].append(
                        k_6_n_range_med_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            for clnk_buffer_indx in range(clnk_buffer_num):
                if k_6_n_range_large_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx, 0] == 0: break
                else:
                    k_6_n_clnks[n_mean_point_indx][eta_point_indx].append(
                        k_6_n_range_large_n_clnks[n_mean_point_indx, eta_point_indx, clnk_buffer_indx])

    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            if len(k_6_n_clnks[n_mean_point_indx][eta_point_indx]) == 0: continue
            else:
                k_6_n_clnks_subsubsample = np.atleast_2d(
                    np.asarray(k_6_n_clnks[n_mean_point_indx][eta_point_indx]))
                k_6_n_clnks_subsubsample = np.atleast_2d(np.unique(k_6_n_clnks_subsubsample, axis=0))
                num_clnks = np.shape(k_6_n_clnks_subsubsample)[0]
                eta_k_6_clnks_subsubsample = np.zeros(num_clnks)
                for clnk_indx in range(num_clnks):
                    eta_k_6_clnks_subsubsample[clnk_indx] = efficiency_func(
                        k_6_n_clnks_subsubsample[clnk_indx])
                eta_point_sorted_indcs = np.argsort(np.abs(eta_k_6_clnks_subsubsample-eta_points[eta_point_indx]))
                k_6_n_clnks[n_mean_point_indx][eta_point_indx] = k_6_n_clnks_subsubsample[eta_point_sorted_indcs]
                eta_k_6_n_clnks[n_mean_point_indx][eta_point_indx] = eta_k_6_clnks_subsubsample[eta_point_sorted_indcs]

    print("Randomly-initialized k = 6 cross-links")
    for n_mean_point_indx in range(num_n_mean_points):
        for eta_point_indx in range(num_eta_points):
            print("n_mean = {}, eta = {}".format(n_mean_points[n_mean_point_indx], eta_points[eta_point_indx]))
            if len(k_6_n_clnks[n_mean_point_indx][eta_point_indx]) == 0: print("None")
            else:
                # print("n_clnks = {}, eta_clnks = {}".format(k_6_n_clnks[n_mean_point_indx][eta_point_indx], eta_k_6_n_clnks[n_mean_point_indx][eta_point_indx]))
                print("n_clnk = {}, eta_clnk = {}".format(k_6_n_clnks[n_mean_point_indx][eta_point_indx][0], eta_k_6_n_clnks[n_mean_point_indx][eta_point_indx][0]))