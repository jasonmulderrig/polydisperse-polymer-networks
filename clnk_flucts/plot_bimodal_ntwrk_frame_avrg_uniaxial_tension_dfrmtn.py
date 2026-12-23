# Add current path to system path for direct execution
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

# Import modules
import hydra
from omegaconf import DictConfig
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams["mathtext.fontset"] = "cm"
from src.file_io.file_io import (
    filename_str,
    filepath_str
)
from src.helpers.continuum_mechanics import uniaxial_F_func
from scipy.interpolate import make_smoothing_spline

@hydra.main(
        version_base=None,
        config_path="../configs/clnk_flucts",
        config_name="config")
def main(cfg: DictConfig) -> None:
    ntwrk_color = ["tab:purple", "tab:green", "tab:blue", "tab:orange", "tab:red"]
    ntwrk_linestyle = ["-", (0, (10, 10)), (0, (24, 16))]
    ntwrk_linestyle = [
        "-", (0, (2, 2)), (0, (4, 4)), (0, (12, 4, 2, 4)), (0, (12, 3, 2, 3, 2, 3))
    ]
    linewidth = 1.
    lam = 0.001

    def n_clnks_legend_func(n_clnks):
        clnks_num, k_num = np.shape(n_clnks)
        n_clnks_legend = []
        for clnk_indx in range(clnks_num):
            clnk_str = "$\\leftparen"
            for chn_indx in range(k_num):
                clnk_str += f"{int(n_clnks[clnk_indx, chn_indx]):d}"
                if chn_indx < k_num-1: clnk_str += ","
            clnk_str += "\\rightparen$"
            n_clnks_legend.append(clnk_str)
        return n_clnks_legend

    def bimodal_n_legend_func(bimodal_n_n):
        num_ntwrks, N = np.shape(bimodal_n_n)
        assert N == 2
        bimodal_n_legend = []
        for ntwrk_indx in range(num_ntwrks):
            ntwrk_str = "$n_a = " + f"{int(bimodal_n_n[ntwrk_indx, 0]):d}" + ", "
            ntwrk_str += "n_b = " + f"{int(bimodal_n_n[ntwrk_indx, 1]):d}" + "$"
            bimodal_n_legend.append(ntwrk_str)
        return bimodal_n_legend

    def p_legend_func(p):
        p_legend = []
        for p_indx in range(np.shape(p)[0]):
            p_legend.append("$p = " + f"{p[p_indx]:.2f}" + "$")
        return p_legend

    filepath = filepath_str("clnk_flucts")

    mono_n_25_25_filename_prefix = (
        filename_str(cfg.label.workdir, "20261206", "A", 0)
        + f"-polymer_ntwrk_chem_indx_0"
    )
    bimodal_n_17_33_filename_prefix = (
        filename_str(cfg.label.workdir, "20261206", "A", 0)
        + f"-polymer_ntwrk_chem_indx_1"
    )
    bimodal_n_9_41_filename_prefix = (
        filename_str(cfg.label.workdir, "20261206", "A", 0)
        + f"-polymer_ntwrk_chem_indx_2"
    )

    mono_n_25_25_clnk_indx_0_n_clnk_lb_gel_filename = (
        mono_n_25_25_filename_prefix + f"-clnk_indx_0" + "-n_clnk_lb_gel"
        + ".npy"
    )
    mono_n_25_25_clnk_indx_1_n_clnk_lb_gel_filename = (
        mono_n_25_25_filename_prefix + f"-clnk_indx_1" + "-n_clnk_lb_gel"
        + ".npy"
    )

    bimodal_n_17_33_clnk_indx_0_n_clnk_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-clnk_indx_0" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_clnk_indx_1_n_clnk_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-clnk_indx_1" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_clnk_indx_2_n_clnk_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-clnk_indx_2" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_clnk_indx_3_n_clnk_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-clnk_indx_3" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_clnk_indx_4_n_clnk_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-clnk_indx_4" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_clnk_indx_5_n_clnk_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-clnk_indx_5" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_clnk_indx_6_n_clnk_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-clnk_indx_6" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_clnk_indx_7_n_clnk_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-clnk_indx_7" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_clnk_indx_8_n_clnk_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-clnk_indx_8" + "-n_clnk_lb_gel"
        + ".npy"
    )

    bimodal_n_9_41_clnk_indx_0_n_clnk_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-clnk_indx_0" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_9_41_clnk_indx_1_n_clnk_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-clnk_indx_1" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_9_41_clnk_indx_2_n_clnk_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-clnk_indx_2" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_9_41_clnk_indx_3_n_clnk_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-clnk_indx_3" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_9_41_clnk_indx_4_n_clnk_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-clnk_indx_4" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_9_41_clnk_indx_5_n_clnk_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-clnk_indx_5" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_9_41_clnk_indx_6_n_clnk_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-clnk_indx_6" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_9_41_clnk_indx_7_n_clnk_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-clnk_indx_7" + "-n_clnk_lb_gel"
        + ".npy"
    )
    bimodal_n_9_41_clnk_indx_8_n_clnk_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-clnk_indx_8" + "-n_clnk_lb_gel"
        + ".npy"
    )

    mono_n_25_25_clnk_indx_0_n_clnk_lb_gel = np.load(
        mono_n_25_25_clnk_indx_0_n_clnk_lb_gel_filename)
    mono_n_25_25_clnk_indx_1_n_clnk_lb_gel = np.load(
        mono_n_25_25_clnk_indx_1_n_clnk_lb_gel_filename)

    bimodal_n_17_33_clnk_indx_0_n_clnk_lb_gel = np.load(
        bimodal_n_17_33_clnk_indx_0_n_clnk_lb_gel_filename)
    bimodal_n_17_33_clnk_indx_1_n_clnk_lb_gel = np.load(
        bimodal_n_17_33_clnk_indx_1_n_clnk_lb_gel_filename)
    bimodal_n_17_33_clnk_indx_2_n_clnk_lb_gel = np.load(
        bimodal_n_17_33_clnk_indx_2_n_clnk_lb_gel_filename)
    bimodal_n_17_33_clnk_indx_3_n_clnk_lb_gel = np.load(
        bimodal_n_17_33_clnk_indx_3_n_clnk_lb_gel_filename)
    bimodal_n_17_33_clnk_indx_4_n_clnk_lb_gel = np.load(
        bimodal_n_17_33_clnk_indx_4_n_clnk_lb_gel_filename)
    bimodal_n_17_33_clnk_indx_5_n_clnk_lb_gel = np.load(
        bimodal_n_17_33_clnk_indx_5_n_clnk_lb_gel_filename)
    bimodal_n_17_33_clnk_indx_6_n_clnk_lb_gel = np.load(
        bimodal_n_17_33_clnk_indx_6_n_clnk_lb_gel_filename)
    bimodal_n_17_33_clnk_indx_7_n_clnk_lb_gel = np.load(
        bimodal_n_17_33_clnk_indx_7_n_clnk_lb_gel_filename)
    bimodal_n_17_33_clnk_indx_8_n_clnk_lb_gel = np.load(
        bimodal_n_17_33_clnk_indx_8_n_clnk_lb_gel_filename)

    bimodal_n_9_41_clnk_indx_0_n_clnk_lb_gel = np.load(
        bimodal_n_9_41_clnk_indx_0_n_clnk_lb_gel_filename)
    bimodal_n_9_41_clnk_indx_1_n_clnk_lb_gel = np.load(
        bimodal_n_9_41_clnk_indx_1_n_clnk_lb_gel_filename)
    bimodal_n_9_41_clnk_indx_2_n_clnk_lb_gel = np.load(
        bimodal_n_9_41_clnk_indx_2_n_clnk_lb_gel_filename)
    bimodal_n_9_41_clnk_indx_3_n_clnk_lb_gel = np.load(
        bimodal_n_9_41_clnk_indx_3_n_clnk_lb_gel_filename)
    bimodal_n_9_41_clnk_indx_4_n_clnk_lb_gel = np.load(
        bimodal_n_9_41_clnk_indx_4_n_clnk_lb_gel_filename)
    bimodal_n_9_41_clnk_indx_5_n_clnk_lb_gel = np.load(
        bimodal_n_9_41_clnk_indx_5_n_clnk_lb_gel_filename)
    bimodal_n_9_41_clnk_indx_6_n_clnk_lb_gel = np.load(
        bimodal_n_9_41_clnk_indx_6_n_clnk_lb_gel_filename)
    bimodal_n_9_41_clnk_indx_7_n_clnk_lb_gel = np.load(
        bimodal_n_9_41_clnk_indx_7_n_clnk_lb_gel_filename)
    bimodal_n_9_41_clnk_indx_8_n_clnk_lb_gel = np.load(
        bimodal_n_9_41_clnk_indx_8_n_clnk_lb_gel_filename)

    mono_n_25_25_n_clnks_lb_gel = [
        mono_n_25_25_clnk_indx_0_n_clnk_lb_gel,
        mono_n_25_25_clnk_indx_1_n_clnk_lb_gel
    ]
    bimodal_n_17_33_n_clnks_lb_gel = [
        bimodal_n_17_33_clnk_indx_0_n_clnk_lb_gel,
        bimodal_n_17_33_clnk_indx_1_n_clnk_lb_gel,
        bimodal_n_17_33_clnk_indx_2_n_clnk_lb_gel,
        bimodal_n_17_33_clnk_indx_3_n_clnk_lb_gel,
        bimodal_n_17_33_clnk_indx_4_n_clnk_lb_gel,
        bimodal_n_17_33_clnk_indx_5_n_clnk_lb_gel,
        bimodal_n_17_33_clnk_indx_6_n_clnk_lb_gel,
        bimodal_n_17_33_clnk_indx_7_n_clnk_lb_gel,
        bimodal_n_17_33_clnk_indx_8_n_clnk_lb_gel
    ]
    bimodal_n_9_41_n_clnks_lb_gel = [
        bimodal_n_9_41_clnk_indx_0_n_clnk_lb_gel,
        bimodal_n_9_41_clnk_indx_1_n_clnk_lb_gel,
        bimodal_n_9_41_clnk_indx_2_n_clnk_lb_gel,
        bimodal_n_9_41_clnk_indx_3_n_clnk_lb_gel,
        bimodal_n_9_41_clnk_indx_4_n_clnk_lb_gel,
        bimodal_n_9_41_clnk_indx_5_n_clnk_lb_gel,
        bimodal_n_9_41_clnk_indx_6_n_clnk_lb_gel,
        bimodal_n_9_41_clnk_indx_7_n_clnk_lb_gel,
        bimodal_n_9_41_clnk_indx_8_n_clnk_lb_gel
    ]

    mono_n_25_25_n_clnks_lb_gel_num = len(mono_n_25_25_n_clnks_lb_gel)
    bimodal_n_17_33_n_clnks_lb_gel_num = len(bimodal_n_17_33_n_clnks_lb_gel)
    bimodal_n_9_41_n_clnks_lb_gel_num = len(bimodal_n_9_41_n_clnks_lb_gel)

    mono_n_25_25_n_clnks_lb_gel_legend = []
    for n_clnk_lb_gel_indx in range(mono_n_25_25_n_clnks_lb_gel_num):
        mono_n_25_25_n_clnks_lb_gel_legend.extend(
            n_clnks_legend_func(
                np.atleast_2d(mono_n_25_25_n_clnks_lb_gel[n_clnk_lb_gel_indx])))

    bimodal_n_17_33_n_clnks_lb_gel_legend = []
    for n_clnk_lb_gel_indx in range(bimodal_n_17_33_n_clnks_lb_gel_num):
        bimodal_n_17_33_n_clnks_lb_gel_legend.extend(
            n_clnks_legend_func(
                np.atleast_2d(bimodal_n_17_33_n_clnks_lb_gel[n_clnk_lb_gel_indx])))

    bimodal_n_9_41_n_clnks_lb_gel_legend = []
    for n_clnk_lb_gel_indx in range(bimodal_n_9_41_n_clnks_lb_gel_num):
        bimodal_n_9_41_n_clnks_lb_gel_legend.extend(
            n_clnks_legend_func(
                np.atleast_2d(bimodal_n_9_41_n_clnks_lb_gel[n_clnk_lb_gel_indx])))

    mono_n_n_a_25_n_b_25 = np.array([25., 25.])
    bimodal_n_n_a_17_n_b_33 = np.array([17., 33.])
    bimodal_n_n_a_9_n_b_41 = np.array([9., 41.])
    bimodal_n = np.vstack(
        (mono_n_n_a_25_n_b_25, np.vstack(
            (bimodal_n_n_a_17_n_b_33, bimodal_n_n_a_9_n_b_41))))
    bimodal_n_legend = bimodal_n_legend_func(bimodal_n)

    bimodal_n_17_33_ntwrk_indx_0_p_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_0" + "-p" + ".npy"
    )
    bimodal_n_17_33_ntwrk_indx_1_p_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_1" + "-p" + ".npy"
    )
    bimodal_n_17_33_ntwrk_indx_2_p_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_2" + "-p" + ".npy"
    )
    bimodal_n_17_33_ntwrk_indx_3_p_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_3" + "-p" + ".npy"
    )
    bimodal_n_17_33_ntwrk_indx_4_p_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_4" + "-p" + ".npy"
    )
    bimodal_n_9_41_ntwrk_indx_0_p_filename = (
        bimodal_n_9_41_filename_prefix + f"-ntwrk_indx_0" + "-p" + ".npy"
    )

    bimodal_n_17_33_ntwrk_indx_0_p = (
        np.load(bimodal_n_17_33_ntwrk_indx_0_p_filename).item()
    )
    bimodal_n_17_33_ntwrk_indx_1_p = (
        np.load(bimodal_n_17_33_ntwrk_indx_1_p_filename).item()
    )
    bimodal_n_17_33_ntwrk_indx_2_p = (
        np.load(bimodal_n_17_33_ntwrk_indx_2_p_filename).item()
    )
    bimodal_n_17_33_ntwrk_indx_3_p = (
        np.load(bimodal_n_17_33_ntwrk_indx_3_p_filename).item()
    )
    bimodal_n_17_33_ntwrk_indx_4_p = (
        np.load(bimodal_n_17_33_ntwrk_indx_4_p_filename).item()
    )
    bimodal_n_9_41_ntwrk_indx_0_p = (
        np.load(bimodal_n_9_41_ntwrk_indx_0_p_filename).item()
    )

    bimodal_n_17_33_p = np.array(
        [
            bimodal_n_17_33_ntwrk_indx_0_p,
            bimodal_n_17_33_ntwrk_indx_1_p,
            bimodal_n_17_33_ntwrk_indx_2_p,
            bimodal_n_17_33_ntwrk_indx_3_p,
            bimodal_n_17_33_ntwrk_indx_4_p
        ]
    )
    bimodal_n_9_41_p = np.array([bimodal_n_9_41_ntwrk_indx_0_p])
    p, p_half = bimodal_n_17_33_p, bimodal_n_9_41_p
    p_half_indx = np.where(p==0.5)[0][0]
    assert p_half_indx == 2
    p_legend = p_legend_func(p)
    p_num = np.shape(p)[0]

    mono_n_25_25_ntwrk_indx_0_p_clnks_lb_gel_filename = (
        mono_n_25_25_filename_prefix + f"-ntwrk_indx_0" + "-p_clnks_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_ntwrk_indx_0_p_clnks_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_0" + "-p_clnks_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_ntwrk_indx_1_p_clnks_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_1" + "-p_clnks_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_ntwrk_indx_2_p_clnks_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_2" + "-p_clnks_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_ntwrk_indx_3_p_clnks_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_3" + "-p_clnks_lb_gel"
        + ".npy"
    )
    bimodal_n_17_33_ntwrk_indx_4_p_clnks_lb_gel_filename = (
        bimodal_n_17_33_filename_prefix + f"-ntwrk_indx_4" + "-p_clnks_lb_gel"
        + ".npy"
    )
    bimodal_n_9_41_ntwrk_indx_0_p_clnks_lb_gel_filename = (
        bimodal_n_9_41_filename_prefix + f"-ntwrk_indx_0" + "-p_clnks_lb_gel"
        + ".npy"
    )

    mono_n_25_25_ntwrk_indx_0_p_clnks_lb_gel = np.load(
        mono_n_25_25_ntwrk_indx_0_p_clnks_lb_gel_filename)
    bimodal_n_17_33_ntwrk_indx_0_p_clnks_lb_gel = np.load(
        bimodal_n_17_33_ntwrk_indx_0_p_clnks_lb_gel_filename)
    bimodal_n_17_33_ntwrk_indx_1_p_clnks_lb_gel = np.load(
        bimodal_n_17_33_ntwrk_indx_1_p_clnks_lb_gel_filename)
    bimodal_n_17_33_ntwrk_indx_2_p_clnks_lb_gel = np.load(
        bimodal_n_17_33_ntwrk_indx_2_p_clnks_lb_gel_filename)
    bimodal_n_17_33_ntwrk_indx_3_p_clnks_lb_gel = np.load(
        bimodal_n_17_33_ntwrk_indx_3_p_clnks_lb_gel_filename)
    bimodal_n_17_33_ntwrk_indx_4_p_clnks_lb_gel = np.load(
        bimodal_n_17_33_ntwrk_indx_4_p_clnks_lb_gel_filename)
    bimodal_n_9_41_ntwrk_indx_0_p_clnks_lb_gel = np.load(
        bimodal_n_9_41_ntwrk_indx_0_p_clnks_lb_gel_filename)
    assert mono_n_25_25_n_clnks_lb_gel_num == np.shape(mono_n_25_25_ntwrk_indx_0_p_clnks_lb_gel)[0]
    assert bimodal_n_17_33_n_clnks_lb_gel_num == np.shape(bimodal_n_17_33_ntwrk_indx_0_p_clnks_lb_gel)[0]
    assert bimodal_n_17_33_n_clnks_lb_gel_num == np.shape(bimodal_n_17_33_ntwrk_indx_1_p_clnks_lb_gel)[0]
    assert bimodal_n_17_33_n_clnks_lb_gel_num == np.shape(bimodal_n_17_33_ntwrk_indx_2_p_clnks_lb_gel)[0]
    assert bimodal_n_17_33_n_clnks_lb_gel_num == np.shape(bimodal_n_17_33_ntwrk_indx_3_p_clnks_lb_gel)[0]
    assert bimodal_n_17_33_n_clnks_lb_gel_num == np.shape(bimodal_n_17_33_ntwrk_indx_4_p_clnks_lb_gel)[0]
    assert bimodal_n_9_41_n_clnks_lb_gel_num == np.shape(bimodal_n_9_41_ntwrk_indx_0_p_clnks_lb_gel)[0]

    mono_n_25_25_ntwrk_p_clnks_lb_gel = mono_n_25_25_ntwrk_indx_0_p_clnks_lb_gel.copy()
    bimodal_n_17_33_ntwrks_p_clnks_lb_gel = np.asarray(
        [
            bimodal_n_17_33_ntwrk_indx_0_p_clnks_lb_gel,
            bimodal_n_17_33_ntwrk_indx_1_p_clnks_lb_gel,
            bimodal_n_17_33_ntwrk_indx_2_p_clnks_lb_gel,
            bimodal_n_17_33_ntwrk_indx_3_p_clnks_lb_gel,
            bimodal_n_17_33_ntwrk_indx_4_p_clnks_lb_gel
        ]
    )
    bimodal_n_9_41_ntwrk_p_clnks_lb_gel = bimodal_n_9_41_ntwrk_indx_0_p_clnks_lb_gel.copy()
    assert p_num == np.shape(bimodal_n_17_33_ntwrks_p_clnks_lb_gel)[0]
    print("mono_n_25_25_n_clnks_lb_gel = {}".format(mono_n_25_25_n_clnks_lb_gel))
    print("mono_n_25_25_ntwrk_p_clnks_lb_gel = {}".format(mono_n_25_25_ntwrk_p_clnks_lb_gel))
    assert np.allclose(np.sum(mono_n_25_25_ntwrk_p_clnks_lb_gel), 1.)
    print("\n")
    print("bimodal_n_17_33_n_clnks_lb_gel = {}".format(bimodal_n_17_33_n_clnks_lb_gel))
    for ntwrk_indx in range(p_num):
        print("bimodal_n_17_33_ntwrk_{}_p_clnks_lb_gel = {}".format(ntwrk_indx, bimodal_n_17_33_ntwrks_p_clnks_lb_gel[ntwrk_indx]))
        assert np.allclose(np.sum(bimodal_n_17_33_ntwrks_p_clnks_lb_gel[ntwrk_indx]), 1.)
    print("\n")
    print("bimodal_n_9_41_n_clnks_lb_gel = {}".format(bimodal_n_9_41_n_clnks_lb_gel))
    print("bimodal_n_9_41_ntwrk_p_clnks_lb_gel = {}".format(bimodal_n_9_41_ntwrk_p_clnks_lb_gel))
    assert np.allclose(np.sum(bimodal_n_9_41_ntwrk_p_clnks_lb_gel), 1.)
    print("\n")

    mono_n_25_25_lmbda_filename = (
        mono_n_25_25_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_25_25_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_25_filename_prefix
        + "-W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_25_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_25_filename_prefix
        + "-W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    
    mono_n_25_25_lmbda = np.load(mono_n_25_25_lmbda_filename)
    mono_n_25_25_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_25_25_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_filename))
    mono_n_25_25_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_25_25_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_filename))

    bimodal_n_17_33_lmbda_filename = (
        bimodal_n_17_33_filename_prefix + "-lmbda" + ".npy"
    )
    bimodal_n_17_33_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_filename = (
        bimodal_n_17_33_filename_prefix
        + "-W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    bimodal_n_17_33_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        bimodal_n_17_33_filename_prefix
        + "-W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    
    bimodal_n_17_33_lmbda = np.load(bimodal_n_17_33_lmbda_filename)
    bimodal_n_17_33_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            bimodal_n_17_33_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_filename))
    bimodal_n_17_33_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            bimodal_n_17_33_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_filename))

    bimodal_n_9_41_lmbda_filename = (
        bimodal_n_9_41_filename_prefix + "-lmbda" + ".npy"
    )
    bimodal_n_9_41_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_filename = (
        bimodal_n_9_41_filename_prefix
        + "-W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    bimodal_n_9_41_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        bimodal_n_9_41_filename_prefix
        + "-W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    
    bimodal_n_9_41_lmbda = np.load(bimodal_n_9_41_lmbda_filename)
    bimodal_n_9_41_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            bimodal_n_9_41_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda_filename))
    bimodal_n_9_41_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            bimodal_n_9_41_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda_filename))

    print("mono_n_25_25_lmbda_end = {:.2f}".format(mono_n_25_25_lmbda[-1]))
    print("bimodal_n_17_33_lmbda_end = {:.2f}".format(bimodal_n_17_33_lmbda[-1]))
    print("bimodal_n_9_41_lmbda_end = {:.2f}".format(bimodal_n_9_41_lmbda[-1]))
    print("\n")

    mono_n_25_25_lmbda_1 = np.empty_like(mono_n_25_25_lmbda)
    mono_n_25_25_lmbda_3 = np.empty_like(mono_n_25_25_lmbda)
    for lmbda_indx in range(np.shape(mono_n_25_25_lmbda_1)[0]):
        _, Lmbda = uniaxial_F_func(mono_n_25_25_lmbda[lmbda_indx])
        mono_n_25_25_lmbda_1[lmbda_indx] = Lmbda[0]
        mono_n_25_25_lmbda_3[lmbda_indx] = Lmbda[2]

    bimodal_n_17_33_lmbda_1 = np.empty_like(bimodal_n_17_33_lmbda)
    bimodal_n_17_33_lmbda_3 = np.empty_like(bimodal_n_17_33_lmbda)
    for lmbda_indx in range(np.shape(bimodal_n_17_33_lmbda_1)[0]):
        _, Lmbda = uniaxial_F_func(bimodal_n_17_33_lmbda[lmbda_indx])
        bimodal_n_17_33_lmbda_1[lmbda_indx] = Lmbda[0]
        bimodal_n_17_33_lmbda_3[lmbda_indx] = Lmbda[2]

    bimodal_n_9_41_lmbda_1 = np.empty_like(bimodal_n_9_41_lmbda)
    bimodal_n_9_41_lmbda_3 = np.empty_like(bimodal_n_9_41_lmbda)
    for lmbda_indx in range(np.shape(bimodal_n_9_41_lmbda_1)[0]):
        _, Lmbda = uniaxial_F_func(bimodal_n_9_41_lmbda[lmbda_indx])
        bimodal_n_9_41_lmbda_1[lmbda_indx] = Lmbda[0]
        bimodal_n_9_41_lmbda_3[lmbda_indx] = Lmbda[2]

    mono_n_25_25_sigma_11_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda = (
        np.gradient(
            mono_n_25_25_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda,
            mono_n_25_25_lmbda_1, axis=1, edge_order=2)
        - mono_n_25_25_lmbda_3 / mono_n_25_25_lmbda_1
        * np.gradient(
            mono_n_25_25_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda,
            mono_n_25_25_lmbda_3, axis=1, edge_order=2)
    )
    mono_n_25_25_sigma_11_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = (
        np.gradient(
            mono_n_25_25_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda,
            mono_n_25_25_lmbda_1, axis=1, edge_order=2)
        - mono_n_25_25_lmbda_3 / mono_n_25_25_lmbda_1
        * np.gradient(
            mono_n_25_25_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda,
            mono_n_25_25_lmbda_3, axis=1, edge_order=2)
    )
    mono_n_25_25_sigma_11_clnks_ntwrk_lb_gel_chns_frame_avrg_so3_quad_lmbda = (
        mono_n_25_25_ntwrk_p_clnks_lb_gel[:, np.newaxis]
        * mono_n_25_25_sigma_11_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda
    )
    mono_n_25_25_sigma_11_clnks_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = (
        mono_n_25_25_ntwrk_p_clnks_lb_gel[:, np.newaxis]
        * mono_n_25_25_sigma_11_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda
    )
    mono_n_25_25_sigma_11_ntwrk_lb_gel_chns_frame_avrg_so3_quad_lmbda = np.sum(
        mono_n_25_25_sigma_11_clnks_ntwrk_lb_gel_chns_frame_avrg_so3_quad_lmbda,
        axis=0
    )
    mono_n_25_25_sigma_11_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = np.sum(
        mono_n_25_25_sigma_11_clnks_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda,
        axis=0
    )
    mono_n_25_25_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda = (
        mono_n_25_25_sigma_11_ntwrk_lb_gel_chns_frame_avrg_so3_quad_lmbda
        + mono_n_25_25_sigma_11_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda
    )
    mono_n_25_25_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda_ss = (
        make_smoothing_spline(
            mono_n_25_25_lmbda,
            mono_n_25_25_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_25_sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_25_25_sigma_11_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda[1:]
        / mono_n_25_25_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda[1:]
    )
    mono_n_25_25_sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss = (
        make_smoothing_spline(
            mono_n_25_25_lmbda[1:],
            mono_n_25_25_sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    bimodal_n_17_33_sigma_11_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda = (
        np.gradient(
            bimodal_n_17_33_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda,
            bimodal_n_17_33_lmbda_1, axis=1, edge_order=2)
        - bimodal_n_17_33_lmbda_3 / bimodal_n_17_33_lmbda_1
        * np.gradient(
            bimodal_n_17_33_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda,
            bimodal_n_17_33_lmbda_3, axis=1, edge_order=2)
    )
    bimodal_n_17_33_sigma_11_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = (
        np.gradient(
            bimodal_n_17_33_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda,
            bimodal_n_17_33_lmbda_1, axis=1, edge_order=2)
        - bimodal_n_17_33_lmbda_3 / bimodal_n_17_33_lmbda_1
        * np.gradient(
            bimodal_n_17_33_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda,
            bimodal_n_17_33_lmbda_3, axis=1, edge_order=2)
    )
    bimodal_n_17_33_lmbda_num = np.shape(bimodal_n_17_33_lmbda)[0]
    bimodal_n_17_33_sigma_11_clnks_ntwrks_lb_gel_chns_frame_avrg_so3_quad_lmbda = (
        np.empty((p_num, bimodal_n_17_33_n_clnks_lb_gel_num, bimodal_n_17_33_lmbda_num))
    )
    bimodal_n_17_33_sigma_11_clnks_ntwrks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = (
        np.empty((p_num, bimodal_n_17_33_n_clnks_lb_gel_num, bimodal_n_17_33_lmbda_num))
    )
    bimodal_n_17_33_sigma_11_ntwrks_lb_gel_chns_frame_avrg_so3_quad_lmbda = (
        np.empty((p_num, bimodal_n_17_33_lmbda_num))
    )
    bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = (
        np.empty((p_num, bimodal_n_17_33_lmbda_num))
    )
    for ntwrk_indx in range(p_num):
        bimodal_n_17_33_sigma_11_clnks_ntwrks_lb_gel_chns_frame_avrg_so3_quad_lmbda[ntwrk_indx] = (
            bimodal_n_17_33_ntwrks_p_clnks_lb_gel[ntwrk_indx][:, np.newaxis]
            * bimodal_n_17_33_sigma_11_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda
        )
        bimodal_n_17_33_sigma_11_clnks_ntwrks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda[ntwrk_indx] = (
            bimodal_n_17_33_ntwrks_p_clnks_lb_gel[ntwrk_indx][:, np.newaxis]
            * bimodal_n_17_33_sigma_11_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda
        )
        bimodal_n_17_33_sigma_11_ntwrks_lb_gel_chns_frame_avrg_so3_quad_lmbda[ntwrk_indx] = (
            np.sum(
                bimodal_n_17_33_sigma_11_clnks_ntwrks_lb_gel_chns_frame_avrg_so3_quad_lmbda[ntwrk_indx],
                axis=0)
        )
        bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda[ntwrk_indx] = (
            np.sum(
                bimodal_n_17_33_sigma_11_clnks_ntwrks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda[ntwrk_indx],
                axis=0)
        )
    bimodal_n_17_33_sigma_11_ntwrks_lb_gel_frame_avrg_so3_quad_lmbda = (
        bimodal_n_17_33_sigma_11_ntwrks_lb_gel_chns_frame_avrg_so3_quad_lmbda
        + bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda
    )
    bimodal_n_17_33_sigma_11_ntwrks_lb_gel_frame_avrg_so3_quad_lmbda_ss = []
    for ntwrk_indx in range(p_num):
        bimodal_n_17_33_sigma_11_ntwrks_lb_gel_frame_avrg_so3_quad_lmbda_ss.append(
            make_smoothing_spline(
                bimodal_n_17_33_lmbda,
                bimodal_n_17_33_sigma_11_ntwrks_lb_gel_frame_avrg_so3_quad_lmbda[ntwrk_indx],
                lam=lam)
        )
    bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda = (
        bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda[:, 1:]
        / bimodal_n_17_33_sigma_11_ntwrks_lb_gel_frame_avrg_so3_quad_lmbda[:, 1:]
    )
    bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss = []
    for ntwrk_indx in range(p_num):
        bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss.append(
            make_smoothing_spline(
                bimodal_n_17_33_lmbda[1:],
                bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda[ntwrk_indx],
                lam=lam)
        )

    bimodal_n_9_41_sigma_11_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda = (
        np.gradient(
            bimodal_n_9_41_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda,
            bimodal_n_9_41_lmbda_1, axis=1, edge_order=2)
        - bimodal_n_9_41_lmbda_3 / bimodal_n_9_41_lmbda_1
        * np.gradient(
            bimodal_n_9_41_W_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda,
            bimodal_n_9_41_lmbda_3, axis=1, edge_order=2)
    )
    bimodal_n_9_41_sigma_11_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = (
        np.gradient(
            bimodal_n_9_41_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda,
            bimodal_n_9_41_lmbda_1, axis=1, edge_order=2)
        - bimodal_n_9_41_lmbda_3 / bimodal_n_9_41_lmbda_1
        * np.gradient(
            bimodal_n_9_41_W_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda,
            bimodal_n_9_41_lmbda_3, axis=1, edge_order=2)
    )
    bimodal_n_9_41_sigma_11_clnks_ntwrk_lb_gel_chns_frame_avrg_so3_quad_lmbda = (
        bimodal_n_9_41_ntwrk_p_clnks_lb_gel[:, np.newaxis]
        * bimodal_n_9_41_sigma_11_clnks_lb_gel_chns_frame_avrg_so3_quad_lmbda
    )
    bimodal_n_9_41_sigma_11_clnks_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = (
        bimodal_n_9_41_ntwrk_p_clnks_lb_gel[:, np.newaxis]
        * bimodal_n_9_41_sigma_11_clnks_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda
    )
    bimodal_n_9_41_sigma_11_ntwrk_lb_gel_chns_frame_avrg_so3_quad_lmbda = np.sum(
        bimodal_n_9_41_sigma_11_clnks_ntwrk_lb_gel_chns_frame_avrg_so3_quad_lmbda,
        axis=0
    )
    bimodal_n_9_41_sigma_11_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda = np.sum(
        bimodal_n_9_41_sigma_11_clnks_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda,
        axis=0
    )
    bimodal_n_9_41_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda = (
        bimodal_n_9_41_sigma_11_ntwrk_lb_gel_chns_frame_avrg_so3_quad_lmbda
        + bimodal_n_9_41_sigma_11_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda
    )
    bimodal_n_9_41_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda_ss = (
        make_smoothing_spline(
            bimodal_n_9_41_lmbda,
            bimodal_n_9_41_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    bimodal_n_9_41_sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda = (
        bimodal_n_9_41_sigma_11_ntwrk_lb_gel_y_flucts_frame_avrg_so3_quad_lmbda[1:]
        / bimodal_n_9_41_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda[1:]
    )
    bimodal_n_9_41_sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss = (
        make_smoothing_spline(
            bimodal_n_9_41_lmbda[1:],
            bimodal_n_9_41_sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    ntwrks_lmbda = [mono_n_25_25_lmbda, bimodal_n_17_33_lmbda, bimodal_n_9_41_lmbda]

    fig_6a_sigma_11_ntwrk_lb_gel_p_half_bimodal_n_ntwrk_dfrmtn_plot_fig_filename = (
        filepath
        + "fig_6a_sigma_11_ntwrk_lb_gel_p_half_bimodal_n_ntwrk_dfrmtn_plot"
        + ".pdf"
    )
    fig, ax = plt.subplots()
    sigma_11_ntwrks_lb_gel_frame_avrg_so3_quad_lmbda_ss = [
        mono_n_25_25_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda_ss,
        bimodal_n_17_33_sigma_11_ntwrks_lb_gel_frame_avrg_so3_quad_lmbda_ss[p_half_indx],
        bimodal_n_9_41_sigma_11_ntwrk_lb_gel_frame_avrg_so3_quad_lmbda_ss
    ]
    for ntwrk_indx in range(np.shape(bimodal_n)[0]):
        ax.plot(
            ntwrks_lmbda[ntwrk_indx],
            sigma_11_ntwrks_lb_gel_frame_avrg_so3_quad_lmbda_ss[ntwrk_indx](ntwrks_lmbda[ntwrk_indx]),
            linestyle=ntwrk_linestyle[ntwrk_indx], linewidth=linewidth,
            color=ntwrk_color[ntwrk_indx], label=bimodal_n_legend[ntwrk_indx])
    ax.legend(fontsize=14, framealpha=1.0, loc="upper left")
    # ax.set_xlim([0.9, 4.7])
    # ax.set_ylim([-1.0, 35.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, direction="in",
        labelsize=16)
    ax.set_xticks([1.0, 2.0, 3.0, 4.0, 5.0])
    ax.set_yticks([0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0])
    ax.set_xticklabels(["$1$", "$2$", "$3$", "$4$", "$5$"])
    ax.set_yticklabels(["$0~$", "$20~$", "$40~$", "$60~$", "$80~$", "$100~$", "$120~$"])
    # ax.set_xlabel("$\\lambda$", fontsize=16)
    ax.set_ylabel("$\\Sigma_{11}/\\leftparen Mk_BT/2\\rightparen$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_6a_sigma_11_ntwrk_lb_gel_p_half_bimodal_n_ntwrk_dfrmtn_plot_fig_filename)
    plt.close()

    fig_6b_sigma_11_ntwrk_lb_gel_p_bimodal_n_ntwrk_dfrmtn_plot_fig_filename = (
        filepath
        + "fig_6b_sigma_11_ntwrk_lb_gel_p_bimodal_n_ntwrk_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    for ntwrk_indx in range(p_num):
        ax.plot(
            bimodal_n_17_33_lmbda,
            bimodal_n_17_33_sigma_11_ntwrks_lb_gel_frame_avrg_so3_quad_lmbda_ss[ntwrk_indx](bimodal_n_17_33_lmbda),
            linestyle=ntwrk_linestyle[ntwrk_indx], linewidth=linewidth,
            color=ntwrk_color[ntwrk_indx], label=p_legend[ntwrk_indx])
    ax.legend(fontsize=14, framealpha=1.0, loc="upper left")
    # ax.set_xlim([0.9, 4.7])
    # ax.set_ylim([-1.0, 35.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, direction="in",
        labelsize=16)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_yticks([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    ax.set_xticklabels(["$1$", "$1.5$", "$2$", "$2.5$", "$3$", "$3.5$", "$4$"])
    ax.set_yticklabels(["$0~$", "$10~$", "$20~$", "$30~$", "$40~$", "$50~$", "$60~$", "$70~$", "$80~$"])
    # ax.set_xlabel("$\\lambda$", fontsize=16)
    # ax.set_ylabel("$\\Sigma_{11}/\\leftparen Mk_BT/2\\rightparen$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_6b_sigma_11_ntwrk_lb_gel_p_bimodal_n_ntwrk_dfrmtn_plot_fig_filename)
    plt.close()

    fig_6c_sigma_11_ntwrk_lb_gel_y_flucts_prop_p_half_bimodal_n_ntwrk_dfrmtn_plot_fig_filename = (
        filepath
        + "fig_6c_sigma_11_ntwrk_lb_gel_y_flucts_prop_p_half_bimodal_n_ntwrk_dfrmtn_plot"
        + ".pdf"
    )
    fig, ax = plt.subplots()
    sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss = [
        mono_n_25_25_sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss,
        bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss[p_half_indx],
        bimodal_n_9_41_sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss
    ]
    for ntwrk_indx in range(np.shape(bimodal_n)[0]):
        ax.plot(
            ntwrks_lmbda[ntwrk_indx][1:],
            sigma_11_ntwrk_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss[ntwrk_indx](ntwrks_lmbda[ntwrk_indx][1:]),
            linestyle=ntwrk_linestyle[ntwrk_indx], linewidth=linewidth,
            color=ntwrk_color[ntwrk_indx], label=bimodal_n_legend[ntwrk_indx])
    # ax.legend(fontsize=14, framealpha=1.0, loc="upper left")
    # ax.set_xlim([0.9, 4.7])
    # ax.set_ylim([0.0, 8.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, direction="in",
        labelsize=16)
    ax.set_xticks([1.0, 2.0, 3.0, 4.0, 5.0])
    ax.set_yticks([0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    ax.set_xticklabels(["$1$", "$2$", "$3$", "$4$", "$5$"])
    ax.set_yticklabels(["$0~$", "$0.01~$", "$0.02~$", "$0.03~$", "$0.04~$", "$0.05~$", "$0.06~$"])
    ax.set_xlabel("$\\lambda$", fontsize=16)
    ax.set_ylabel("$\\leftparen\\Sigma_{11}\\rightparen_{\\text{fl}} / \\Sigma_{11}$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_6c_sigma_11_ntwrk_lb_gel_y_flucts_prop_p_half_bimodal_n_ntwrk_dfrmtn_plot_fig_filename)
    plt.close()

    fig_6d_sigma_11_ntwrk_lb_gel_y_flucts_prop_percnt_p_bimodal_n_ntwrk_dfrmtn_plot_fig_filename = (
        filepath
        + "fig_6d_sigma_11_ntwrk_lb_gel_y_flucts_prop_percnt_p_bimodal_n_ntwrk_dfrmtn_plot"
        + ".pdf"
    )
    fig, ax = plt.subplots()
    for ntwrk_indx in range(p_num):
        ax.plot(
            bimodal_n_17_33_lmbda[1:],
            bimodal_n_17_33_sigma_11_ntwrks_lb_gel_y_flucts_prop_frame_avrg_so3_quad_lmbda_ss[ntwrk_indx](bimodal_n_17_33_lmbda[1:]),
            linestyle=ntwrk_linestyle[ntwrk_indx], linewidth=linewidth,
            color=ntwrk_color[ntwrk_indx], label=p_legend[ntwrk_indx])
    # ax.legend(fontsize=14, framealpha=1.0, loc="upper left")
    # ax.set_xlim([0.9, 4.7])
    # ax.set_ylim([0.0, 8.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, direction="in",
        labelsize=16)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_yticks([0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    ax.set_xticklabels(["$1$", "$1.5$", "$2$", "$2.5$", "$3$", "$3.5$", "$4$"])
    ax.set_yticklabels(["$0~$", "$0.01~$", "$0.02~$", "$0.03~$", "$0.04~$", "$0.05~$"])
    ax.set_xlabel("$\\lambda$", fontsize=16)
    # ax.set_ylabel("$\\leftparen\\Sigma_{11}\\rightparen_{\\text{fl}} / \\Sigma_{11},~(\\%)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_6d_sigma_11_ntwrk_lb_gel_y_flucts_prop_percnt_p_bimodal_n_ntwrk_dfrmtn_plot_fig_filename)
    plt.close()

if __name__ == "__main__":
    import time
    
    start_time = time.perf_counter()
    main()
    end_time = time.perf_counter()

    execution_time = end_time - start_time
    print(f"Bimodal Morovati-Dargazany polymer network cross-link RVE deformation plotting analysis took {execution_time} seconds to run")