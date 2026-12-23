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
import matplotlib.ticker as ticker
mpl.rcParams["mathtext.fontset"] = "cm"
from src.file_io.file_io import (
    filename_str,
    filepath_str
)
from src.helpers.means import (
    mean_func,
    geo_mean_func,
    efficiency_func
)
from scipy.interpolate import make_smoothing_spline
from clnk_flucts.curve_formatting_funcs import smooth_monotonic

@hydra.main(
        version_base=None,
        config_path="../configs/clnk_flucts",
        config_name="config")
def main(cfg: DictConfig) -> None:
    kappa_linestyle = ["--", ":", "-"]
    linewidth = 1.
    lam = 0.001
    window, iterations = 3, 4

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

    def clnk_rve_mechanical_response_data_load(filename_prefix):
        lmbda_filename = filename_prefix + "-lmbda" + ".npy"
        W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
        )
        W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix
            + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
        )
        y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
        )
        nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix
            + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
        )
        eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix
            + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
        )
    
        lmbda = np.load(lmbda_filename)
        W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
            W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
        W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
            W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
        y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
            y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
        nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
            nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
        eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
            np.load(
                eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

        return (
            lmbda, W_clnk_chns_frame_avrg_so3_quad_lmbda,
            W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
            y_clnk_norm_frame_avrg_so3_quad_lmbda,
            nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
            eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda
        )

    def clnk_rve_core_analysis_mechanical_response_data_load(filename_prefix):
        lmbda_filename = filename_prefix + "-lmbda" + ".npy"
        W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
        )
        W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
            filename_prefix
            + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
        )
    
        lmbda = np.load(lmbda_filename)
        W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
            W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
        W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
            W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)

        return (
            lmbda, W_clnk_chns_frame_avrg_so3_quad_lmbda,
            W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        )
    
    def lmbda_rescld_func(lmbda): return (lmbda-lmbda[0]) / (lmbda[-1]-lmbda[0])

    filepath = filepath_str("clnk_flucts")

    mono_n_25_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_1"
    )
    n_15_30_30_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_0"
    )
    n_5_35_35_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_1"
    )
    n_19_19_37_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_2"
    )
    n_11_11_53_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_3"
    )

    mono_n_25_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_4"
    )
    n_13_29_29_29_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_4"
    )
    n_4_32_32_32_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_5"
    )
    n_17_17_33_33_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_6"
    )
    n_9_9_41_41_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_7"
    )
    n_20_20_20_40_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_8"
    )
    n_13_13_13_61_filename_prefix = (
        filename_str(cfg.label.workdir, "20261203", "A", 0)
        + f"-clnk_indx_9"
    )

    mono_n_5_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_0"
    )
    n_4_5_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_0"
    )
    n_3_4_8_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_1"
    )
    n_4_4_7_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_2"
    )
    n_3_3_9_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_3"
    )

    mono_n_100_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_2"
    )
    n_40_130_130_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_4"
    )
    n_10_145_145_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_5"
    )
    n_50_50_200_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_6"
    )
    n_25_25_250_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_7"
    )

    mono_n_5_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_3"
    )
    n_4_5_5_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_8"
    )
    n_3_4_6_7_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_9"
    )
    n_4_4_6_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_10"
    )
    n_3_3_7_7_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_11"
    )
    n_4_4_4_8_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_12"
    )
    n_3_3_3_11_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_13"
    )
    
    mono_n_100_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_5"
    )
    n_40_120_120_120_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_14"
    )
    n_10_130_130_130_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_15"
    )
    n_50_50_150_150_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_16"
    )
    n_25_25_175_175_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_17"
    )
    n_50_50_50_250_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_18"
    )
    n_25_25_25_325_filename_prefix = (
        filename_str(cfg.label.workdir, "20261204", "A", 0)
        + f"-clnk_indx_19"
    )

    mono_n_25_k_3_n_clnk_filename = (
        mono_n_25_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    n_15_30_30_n_clnk_filename = (
        n_15_30_30_filename_prefix + "-n_clnk" + ".npy"
    )
    n_5_35_35_n_clnk_filename = (
        n_5_35_35_filename_prefix + "-n_clnk" + ".npy"
    )
    n_19_19_37_n_clnk_filename = (
        n_19_19_37_filename_prefix + "-n_clnk" + ".npy"
    )
    n_11_11_53_n_clnk_filename = (
        n_11_11_53_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_25_k_4_n_clnk_filename = (
        mono_n_25_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    n_13_29_29_29_n_clnk_filename = (
        n_13_29_29_29_filename_prefix + "-n_clnk" + ".npy"
    )
    n_4_32_32_32_n_clnk_filename = (
        n_4_32_32_32_filename_prefix + "-n_clnk" + ".npy"
    )
    n_17_17_33_33_n_clnk_filename = (
        n_17_17_33_33_filename_prefix + "-n_clnk" + ".npy"
    )
    n_9_9_41_41_n_clnk_filename = (
        n_9_9_41_41_filename_prefix + "-n_clnk" + ".npy"
    )
    n_20_20_20_40_n_clnk_filename = (
        n_20_20_20_40_filename_prefix + "-n_clnk" + ".npy"
    )
    n_13_13_13_61_n_clnk_filename = (
        n_13_13_13_61_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_5_k_3_n_clnk_filename = (
        mono_n_5_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    n_4_5_6_n_clnk_filename = (
        n_4_5_6_filename_prefix + "-n_clnk" + ".npy"
    )
    n_3_4_8_n_clnk_filename = (
        n_3_4_8_filename_prefix + "-n_clnk" + ".npy"
    )
    n_4_4_7_n_clnk_filename = (
        n_4_4_7_filename_prefix + "-n_clnk" + ".npy"
    )
    n_3_3_9_n_clnk_filename = (
        n_3_3_9_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_100_k_3_n_clnk_filename = (
        mono_n_100_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    n_40_130_130_n_clnk_filename = (
        n_40_130_130_filename_prefix + "-n_clnk" + ".npy"
    )
    n_10_145_145_n_clnk_filename = (
        n_10_145_145_filename_prefix + "-n_clnk" + ".npy"
    )
    n_50_50_200_n_clnk_filename = (
        n_50_50_200_filename_prefix + "-n_clnk" + ".npy"
    )
    n_25_25_250_n_clnk_filename = (
        n_25_25_250_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_5_k_4_n_clnk_filename = (
        mono_n_5_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    n_4_5_5_6_n_clnk_filename = (
        n_4_5_5_6_filename_prefix + "-n_clnk" + ".npy"
    )
    n_3_4_6_7_n_clnk_filename = (
        n_3_4_6_7_filename_prefix + "-n_clnk" + ".npy"
    )
    n_4_4_6_6_n_clnk_filename = (
        n_4_4_6_6_filename_prefix + "-n_clnk" + ".npy"
    )
    n_3_3_7_7_n_clnk_filename = (
        n_3_3_7_7_filename_prefix + "-n_clnk" + ".npy"
    )
    n_4_4_4_8_n_clnk_filename = (
        n_4_4_4_8_filename_prefix + "-n_clnk" + ".npy"
    )
    n_3_3_3_11_n_clnk_filename = (
        n_3_3_3_11_filename_prefix + "-n_clnk" + ".npy"
    )
    
    mono_n_100_k_4_n_clnk_filename = (
        mono_n_100_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    n_40_120_120_120_n_clnk_filename = (
        n_40_120_120_120_filename_prefix + "-n_clnk" + ".npy"
    )
    n_10_130_130_130_n_clnk_filename = (
        n_10_130_130_130_filename_prefix + "-n_clnk" + ".npy"
    )
    n_50_50_150_150_n_clnk_filename = (
        n_50_50_150_150_filename_prefix + "-n_clnk" + ".npy"
    )
    n_25_25_175_175_n_clnk_filename = (
        n_25_25_175_175_filename_prefix + "-n_clnk" + ".npy"
    )
    n_50_50_50_250_n_clnk_filename = (
        n_50_50_50_250_filename_prefix + "-n_clnk" + ".npy"
    )
    n_25_25_25_325_n_clnk_filename = (
        n_25_25_25_325_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_25_k_3_n_clnk = np.load(mono_n_25_k_3_n_clnk_filename)
    n_15_30_30_n_clnk = np.load(n_15_30_30_n_clnk_filename)
    n_5_35_35_n_clnk = np.load(n_5_35_35_n_clnk_filename)
    n_19_19_37_n_clnk = np.load(n_19_19_37_n_clnk_filename)
    n_11_11_53_n_clnk = np.load(n_11_11_53_n_clnk_filename)

    mono_n_25_k_4_n_clnk = np.load(mono_n_25_k_4_n_clnk_filename)
    n_13_29_29_29_n_clnk = np.load(n_13_29_29_29_n_clnk_filename)
    n_4_32_32_32_n_clnk = np.load(n_4_32_32_32_n_clnk_filename)
    n_17_17_33_33_n_clnk = np.load(n_17_17_33_33_n_clnk_filename)
    n_9_9_41_41_n_clnk = np.load(n_9_9_41_41_n_clnk_filename)
    n_20_20_20_40_n_clnk = np.load(n_20_20_20_40_n_clnk_filename)
    n_13_13_13_61_n_clnk = np.load(n_13_13_13_61_n_clnk_filename)

    mono_n_5_k_3_n_clnk = np.load(mono_n_5_k_3_n_clnk_filename)
    n_4_5_6_n_clnk = np.load(n_4_5_6_n_clnk_filename)
    n_3_4_8_n_clnk = np.load(n_3_4_8_n_clnk_filename)
    n_4_4_7_n_clnk = np.load(n_4_4_7_n_clnk_filename)
    n_3_3_9_n_clnk = np.load(n_3_3_9_n_clnk_filename)

    mono_n_100_k_3_n_clnk = np.load(mono_n_100_k_3_n_clnk_filename)
    n_40_130_130_n_clnk = np.load(n_40_130_130_n_clnk_filename)
    n_10_145_145_n_clnk = np.load(n_10_145_145_n_clnk_filename)
    n_50_50_200_n_clnk = np.load(n_50_50_200_n_clnk_filename)
    n_25_25_250_n_clnk = np.load(n_25_25_250_n_clnk_filename)

    mono_n_5_k_4_n_clnk = np.load(mono_n_5_k_4_n_clnk_filename)
    n_4_5_5_6_n_clnk = np.load(n_4_5_5_6_n_clnk_filename)
    n_3_4_6_7_n_clnk = np.load(n_3_4_6_7_n_clnk_filename)
    n_4_4_6_6_n_clnk = np.load(n_4_4_6_6_n_clnk_filename)
    n_3_3_7_7_n_clnk = np.load(n_3_3_7_7_n_clnk_filename)
    n_4_4_4_8_n_clnk = np.load(n_4_4_4_8_n_clnk_filename)
    n_3_3_3_11_n_clnk = np.load(n_3_3_3_11_n_clnk_filename)
    
    mono_n_100_k_4_n_clnk = np.load(mono_n_100_k_4_n_clnk_filename)
    n_40_120_120_120_n_clnk = np.load(n_40_120_120_120_n_clnk_filename)
    n_10_130_130_130_n_clnk = np.load(n_10_130_130_130_n_clnk_filename)
    n_50_50_150_150_n_clnk = np.load(n_50_50_150_150_n_clnk_filename)
    n_25_25_175_175_n_clnk = np.load(n_25_25_175_175_n_clnk_filename)
    n_50_50_50_250_n_clnk = np.load(n_50_50_50_250_n_clnk_filename)
    n_25_25_25_325_n_clnk = np.load(n_25_25_25_325_n_clnk_filename)

    mono_n_25_k_3_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(mono_n_25_k_3_n_clnk))[0]
    )
    n_15_30_30_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_15_30_30_n_clnk))[0]
    )
    n_5_35_35_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_5_35_35_n_clnk))[0]
    )
    n_19_19_37_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_19_19_37_n_clnk))[0]
    )
    n_11_11_53_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_11_11_53_n_clnk))[0]
    )

    mono_n_25_k_4_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(mono_n_25_k_4_n_clnk))[0]
    )
    n_13_29_29_29_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_13_29_29_29_n_clnk))[0]
    )
    n_4_32_32_32_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_4_32_32_32_n_clnk))[0]
    )
    n_17_17_33_33_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_17_17_33_33_n_clnk))[0]
    )
    n_9_9_41_41_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_9_9_41_41_n_clnk))[0]
    )
    n_20_20_20_40_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_20_20_20_40_n_clnk))[0]
    )
    n_13_13_13_61_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_13_13_13_61_n_clnk))[0]
    )

    mono_n_5_k_3_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(mono_n_5_k_3_n_clnk))[0]
    )
    n_4_5_6_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_4_5_6_n_clnk))[0]
    )
    n_3_4_8_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_3_4_8_n_clnk))[0]
    )
    n_4_4_7_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_4_4_7_n_clnk))[0]
    )
    n_3_3_9_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_3_3_9_n_clnk))[0]
    )

    mono_n_100_k_3_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(mono_n_100_k_3_n_clnk))[0]
    )
    n_40_130_130_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_40_130_130_n_clnk))[0]
    )
    n_10_145_145_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_10_145_145_n_clnk))[0]
    )
    n_50_50_200_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_50_50_200_n_clnk))[0]
    )
    n_25_25_250_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_25_25_250_n_clnk))[0]
    )

    mono_n_5_k_4_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(mono_n_5_k_4_n_clnk))[0]
    )
    n_4_5_5_6_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_4_5_5_6_n_clnk))[0]
    )
    n_3_4_6_7_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_3_4_6_7_n_clnk))[0]
    )
    n_4_4_6_6_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_4_4_6_6_n_clnk))[0]
    )
    n_3_3_7_7_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_3_3_7_7_n_clnk))[0]
    )
    n_4_4_4_8_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_4_4_4_8_n_clnk))[0]
    )
    n_3_3_3_11_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_3_3_3_11_n_clnk))[0]
    )

    mono_n_100_k_4_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(mono_n_100_k_4_n_clnk))[0]
    )
    n_40_120_120_120_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_40_120_120_120_n_clnk))[0]
    )
    n_10_130_130_130_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_10_130_130_130_n_clnk))[0]
    )
    n_50_50_150_150_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_50_50_150_150_n_clnk))[0]
    )
    n_25_25_175_175_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_25_25_175_175_n_clnk))[0]
    )
    n_50_50_50_250_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_50_50_50_250_n_clnk))[0]
    )
    n_25_25_25_325_n_clnk_legend_label = (
        n_clnks_legend_func(np.atleast_2d(n_25_25_25_325_n_clnk))[0]
    )

    mean_n_15_30_30_n_clnk = mean_func(n_15_30_30_n_clnk)
    mean_n_5_35_35_n_clnk = mean_func(n_5_35_35_n_clnk)
    mean_n_19_19_37_n_clnk = mean_func(n_19_19_37_n_clnk)
    mean_n_11_11_53_n_clnk = mean_func(n_11_11_53_n_clnk)
    assert mean_n_15_30_30_n_clnk == mean_n_5_35_35_n_clnk == mean_n_19_19_37_n_clnk == mean_n_11_11_53_n_clnk == mono_n_25_k_3_n_clnk[0]
    print("k = 3, n_mean = 25")

    eta_n_15_30_30_n_clnk = efficiency_func(n_15_30_30_n_clnk)
    eta_n_5_35_35_n_clnk = efficiency_func(n_5_35_35_n_clnk)
    eta_n_19_19_37_n_clnk = efficiency_func(n_19_19_37_n_clnk)
    eta_n_11_11_53_n_clnk = efficiency_func(n_11_11_53_n_clnk)
    print("S1L2 cross-links structures:")
    print("eta_n_15_30_30_n_clnk = {:.3f}, eta_n_5_35_35_n_clnk = {:.3f}".format(eta_n_15_30_30_n_clnk, eta_n_5_35_35_n_clnk))
    print("S2L1 cross-links structures:")
    print("eta_n_19_19_37_n_clnk = {:.3f}, eta_n_11_11_53_n_clnk = {:.3f}".format(eta_n_19_19_37_n_clnk, eta_n_11_11_53_n_clnk))
    print("\n")

    mean_n_13_29_29_29_n_clnk = mean_func(n_13_29_29_29_n_clnk)
    mean_n_4_32_32_32_n_clnk = mean_func(n_4_32_32_32_n_clnk)
    mean_n_17_17_33_33_n_clnk = mean_func(n_17_17_33_33_n_clnk)
    mean_n_9_9_41_41_n_clnk = mean_func(n_9_9_41_41_n_clnk)
    mean_n_20_20_20_40_n_clnk = mean_func(n_20_20_20_40_n_clnk)
    mean_n_13_13_13_61_n_clnk = mean_func(n_13_13_13_61_n_clnk)
    assert mean_n_13_29_29_29_n_clnk == mean_n_4_32_32_32_n_clnk == mean_n_17_17_33_33_n_clnk == mean_n_9_9_41_41_n_clnk == mean_n_20_20_20_40_n_clnk == mean_n_13_13_13_61_n_clnk == mono_n_25_k_4_n_clnk[0]
    print("k = 4, n_mean = 25")

    eta_n_13_29_29_29_n_clnk = efficiency_func(n_13_29_29_29_n_clnk)
    eta_n_4_32_32_32_n_clnk = efficiency_func(n_4_32_32_32_n_clnk)
    eta_n_17_17_33_33_n_clnk = efficiency_func(n_17_17_33_33_n_clnk)
    eta_n_9_9_41_41_n_clnk = efficiency_func(n_9_9_41_41_n_clnk)
    eta_n_20_20_20_40_n_clnk = efficiency_func(n_20_20_20_40_n_clnk)
    eta_n_13_13_13_61_n_clnk = efficiency_func(n_13_13_13_61_n_clnk)
    print("S1L3 cross-links structures:")
    print("eta_n_13_29_29_29_n_clnk = {:.3f}, eta_n_4_32_32_32_n_clnk = {:.3f}".format(eta_n_13_29_29_29_n_clnk, eta_n_4_32_32_32_n_clnk))
    print("S2L2 cross-links structures:")
    print("eta_n_17_17_33_33_n_clnk = {:.3f}, eta_n_9_9_41_41_n_clnk = {:.3f}".format(eta_n_17_17_33_33_n_clnk, eta_n_9_9_41_41_n_clnk))
    print("S3L1 cross-links structures:")
    print("eta_n_20_20_20_40_n_clnk = {:.3f}, eta_n_13_13_13_61_n_clnk = {:.3f}".format(eta_n_20_20_20_40_n_clnk, eta_n_13_13_13_61_n_clnk))
    print("\n")

    mean_n_4_5_6_n_clnk = mean_func(n_4_5_6_n_clnk)
    mean_n_3_4_8_n_clnk = mean_func(n_3_4_8_n_clnk)
    mean_n_4_4_7_n_clnk = mean_func(n_4_4_7_n_clnk)
    mean_n_3_3_9_n_clnk = mean_func(n_3_3_9_n_clnk)
    assert mean_n_4_5_6_n_clnk == mean_n_3_4_8_n_clnk == mean_n_4_4_7_n_clnk == mean_n_3_3_9_n_clnk == mono_n_5_k_3_n_clnk[0]
    print("k = 3, n_mean = 5")

    eta_n_4_5_6_n_clnk = efficiency_func(n_4_5_6_n_clnk)
    eta_n_3_4_8_n_clnk = efficiency_func(n_3_4_8_n_clnk)
    eta_n_4_4_7_n_clnk = efficiency_func(n_4_4_7_n_clnk)
    eta_n_3_3_9_n_clnk = efficiency_func(n_3_3_9_n_clnk)
    print("S1L2 cross-links structures:")
    print("eta_n_4_5_6_n_clnk = {:.3f}, eta_n_3_4_8_n_clnk = {:.3f}".format(eta_n_4_5_6_n_clnk, eta_n_3_4_8_n_clnk))
    print("S2L1 cross-links structures:")
    print("eta_n_4_4_7_n_clnk = {:.3f}, eta_n_3_3_9_n_clnk = {:.3f}".format(eta_n_4_4_7_n_clnk, eta_n_3_3_9_n_clnk))
    print("\n")

    mean_n_40_130_130_n_clnk = mean_func(n_40_130_130_n_clnk)
    mean_n_10_145_145_n_clnk = mean_func(n_10_145_145_n_clnk)
    mean_n_50_50_200_n_clnk = mean_func(n_50_50_200_n_clnk)
    mean_n_25_25_250_n_clnk = mean_func(n_25_25_250_n_clnk)
    assert mean_n_40_130_130_n_clnk == mean_n_10_145_145_n_clnk == mean_n_50_50_200_n_clnk == mean_n_25_25_250_n_clnk == mono_n_100_k_3_n_clnk[0]
    print("k = 3, n_mean = 100")

    eta_n_40_130_130_n_clnk = efficiency_func(n_40_130_130_n_clnk)
    eta_n_10_145_145_n_clnk = efficiency_func(n_10_145_145_n_clnk)
    eta_n_50_50_200_n_clnk = efficiency_func(n_50_50_200_n_clnk)
    eta_n_25_25_250_n_clnk = efficiency_func(n_25_25_250_n_clnk)
    print("S1L2 cross-links structures:")
    print("eta_n_40_130_130_n_clnk = {:.3f}, eta_n_10_145_145_n_clnk = {:.3f}".format(eta_n_40_130_130_n_clnk, eta_n_10_145_145_n_clnk))
    print("S2L1 cross-links structures:")
    print("eta_n_50_50_200_n_clnk = {:.3f}, eta_n_25_25_250_n_clnk = {:.3f}".format(eta_n_50_50_200_n_clnk, eta_n_25_25_250_n_clnk))
    print("\n")

    mean_n_4_5_5_6_n_clnk = mean_func(n_4_5_5_6_n_clnk)
    mean_n_3_4_6_7_n_clnk = mean_func(n_3_4_6_7_n_clnk)
    mean_n_4_4_6_6_n_clnk = mean_func(n_4_4_6_6_n_clnk)
    mean_n_3_3_7_7_n_clnk = mean_func(n_3_3_7_7_n_clnk)
    mean_n_4_4_4_8_n_clnk = mean_func(n_4_4_4_8_n_clnk)
    mean_n_3_3_3_11_n_clnk = mean_func(n_3_3_3_11_n_clnk)
    assert mean_n_4_5_5_6_n_clnk == mean_n_3_4_6_7_n_clnk == mean_n_4_4_6_6_n_clnk == mean_n_3_3_7_7_n_clnk == mean_n_4_4_4_8_n_clnk == mean_n_3_3_3_11_n_clnk == mono_n_5_k_4_n_clnk[0]
    print("k = 4, n_mean = 5")

    eta_n_4_5_5_6_n_clnk = efficiency_func(n_4_5_5_6_n_clnk)
    eta_n_3_4_6_7_n_clnk = efficiency_func(n_3_4_6_7_n_clnk)
    eta_n_4_4_6_6_n_clnk = efficiency_func(n_4_4_6_6_n_clnk)
    eta_n_3_3_7_7_n_clnk = efficiency_func(n_3_3_7_7_n_clnk)
    eta_n_4_4_4_8_n_clnk = efficiency_func(n_4_4_4_8_n_clnk)
    eta_n_3_3_3_11_n_clnk = efficiency_func(n_3_3_3_11_n_clnk)
    print("S1L3 cross-links structures:")
    print("eta_n_4_5_5_6_n_clnk = {:.3f}, eta_n_3_4_6_7_n_clnk = {:.3f}".format(eta_n_4_5_5_6_n_clnk, eta_n_3_4_6_7_n_clnk))
    print("S2L2 cross-links structures:")
    print("eta_n_4_4_6_6_n_clnk = {:.3f}, eta_n_3_3_7_7_n_clnk = {:.3f}".format(eta_n_4_4_6_6_n_clnk, eta_n_3_3_7_7_n_clnk))
    print("S3L1 cross-links structures:")
    print("eta_n_4_4_4_8_n_clnk = {:.3f}, eta_n_3_3_3_11_n_clnk = {:.3f}".format(eta_n_4_4_4_8_n_clnk, eta_n_3_3_3_11_n_clnk))
    print("\n")

    mean_n_40_120_120_120_n_clnk = mean_func(n_40_120_120_120_n_clnk)
    mean_n_10_130_130_130_n_clnk = mean_func(n_10_130_130_130_n_clnk)
    mean_n_50_50_150_150_n_clnk = mean_func(n_50_50_150_150_n_clnk)
    mean_n_25_25_175_175_n_clnk = mean_func(n_25_25_175_175_n_clnk)
    mean_n_50_50_50_250_n_clnk = mean_func(n_50_50_50_250_n_clnk)
    mean_n_25_25_25_325_n_clnk = mean_func(n_25_25_25_325_n_clnk)
    assert mean_n_40_120_120_120_n_clnk == mean_n_10_130_130_130_n_clnk == mean_n_50_50_150_150_n_clnk == mean_n_25_25_175_175_n_clnk == mean_n_50_50_50_250_n_clnk == mean_n_25_25_25_325_n_clnk == mono_n_100_k_4_n_clnk[0]
    print("k = 4, n_mean = 100")

    eta_n_40_120_120_120_n_clnk = efficiency_func(n_40_120_120_120_n_clnk)
    eta_n_10_130_130_130_n_clnk = efficiency_func(n_10_130_130_130_n_clnk)
    eta_n_50_50_150_150_n_clnk = efficiency_func(n_50_50_150_150_n_clnk)
    eta_n_25_25_175_175_n_clnk = efficiency_func(n_25_25_175_175_n_clnk)
    eta_n_50_50_50_250_n_clnk = efficiency_func(n_50_50_50_250_n_clnk)
    eta_n_25_25_25_325_n_clnk = efficiency_func(n_25_25_25_325_n_clnk)
    print("S1L3 cross-links structures:")
    print("eta_n_40_120_120_120_n_clnk = {:.3f}, eta_n_10_130_130_130_n_clnk = {:.3f}".format(eta_n_40_120_120_120_n_clnk, eta_n_10_130_130_130_n_clnk))
    print("S2L2 cross-links structures:")
    print("eta_n_50_50_150_150_n_clnk = {:.3f}, eta_n_25_25_175_175_n_clnk = {:.3f}".format(eta_n_50_50_150_150_n_clnk, eta_n_25_25_175_175_n_clnk))
    print("S3L1 cross-links structures:")
    print("eta_n_50_50_50_250_n_clnk = {:.3f}, eta_n_25_25_25_325_n_clnk = {:.3f}".format(eta_n_50_50_50_250_n_clnk, eta_n_25_25_25_325_n_clnk))
    print("\n")

    mono_n_25_k_3_b_clnk_filename = (
        mono_n_25_k_3_filename_prefix + "-b_clnk" + ".npy"
    )
    n_15_30_30_b_clnk_filename = (
        n_15_30_30_filename_prefix + "-b_clnk" + ".npy"
    )
    n_5_35_35_b_clnk_filename = (
        n_5_35_35_filename_prefix + "-b_clnk" + ".npy"
    )
    n_19_19_37_b_clnk_filename = (
        n_19_19_37_filename_prefix + "-b_clnk" + ".npy"
    )
    n_11_11_53_b_clnk_filename = (
        n_11_11_53_filename_prefix + "-b_clnk" + ".npy"
    )

    mono_n_25_k_4_b_clnk_filename = (
        mono_n_25_k_4_filename_prefix + "-b_clnk" + ".npy"
    )
    n_13_29_29_29_b_clnk_filename = (
        n_13_29_29_29_filename_prefix + "-b_clnk" + ".npy"
    )
    n_4_32_32_32_b_clnk_filename = (
        n_4_32_32_32_filename_prefix + "-b_clnk" + ".npy"
    )
    n_17_17_33_33_b_clnk_filename = (
        n_17_17_33_33_filename_prefix + "-b_clnk" + ".npy"
    )
    n_9_9_41_41_b_clnk_filename = (
        n_9_9_41_41_filename_prefix + "-b_clnk" + ".npy"
    )
    n_20_20_20_40_b_clnk_filename = (
        n_20_20_20_40_filename_prefix + "-b_clnk" + ".npy"
    )
    n_13_13_13_61_b_clnk_filename = (
        n_13_13_13_61_filename_prefix + "-b_clnk" + ".npy"
    )

    mono_n_25_k_3_b_clnk = np.load(mono_n_25_k_3_b_clnk_filename)
    n_15_30_30_b_clnk = np.load(n_15_30_30_b_clnk_filename)
    n_5_35_35_b_clnk = np.load(n_5_35_35_b_clnk_filename)
    n_19_19_37_b_clnk = np.load(n_19_19_37_b_clnk_filename)
    n_11_11_53_b_clnk = np.load(n_11_11_53_b_clnk_filename)

    mono_n_25_k_4_b_clnk = np.load(mono_n_25_k_4_b_clnk_filename)
    n_13_29_29_29_b_clnk = np.load(n_13_29_29_29_b_clnk_filename)
    n_4_32_32_32_b_clnk = np.load(n_4_32_32_32_b_clnk_filename)
    n_17_17_33_33_b_clnk = np.load(n_17_17_33_33_b_clnk_filename)
    n_9_9_41_41_b_clnk = np.load(n_9_9_41_41_b_clnk_filename)
    n_20_20_20_40_b_clnk = np.load(n_20_20_20_40_b_clnk_filename)
    n_13_13_13_61_b_clnk = np.load(n_13_13_13_61_b_clnk_filename)

    mono_n_25_k_3_b_clnk_geo_mean = geo_mean_func(mono_n_25_k_3_b_clnk)
    n_15_30_30_b_clnk_geo_mean = geo_mean_func(n_15_30_30_b_clnk)
    n_5_35_35_b_clnk_geo_mean = geo_mean_func(n_5_35_35_b_clnk)
    n_19_19_37_b_clnk_geo_mean = geo_mean_func(n_19_19_37_b_clnk)
    n_11_11_53_b_clnk_geo_mean = geo_mean_func(n_11_11_53_b_clnk)
    assert mono_n_25_k_3_b_clnk_geo_mean == n_15_30_30_b_clnk_geo_mean == n_5_35_35_b_clnk_geo_mean == n_19_19_37_b_clnk_geo_mean == n_11_11_53_b_clnk_geo_mean == 1.

    mono_n_25_k_4_b_clnk_geo_mean = geo_mean_func(mono_n_25_k_4_b_clnk)
    n_13_29_29_29_b_clnk_geo_mean = geo_mean_func(n_13_29_29_29_b_clnk)
    n_4_32_32_32_b_clnk_geo_mean = geo_mean_func(n_4_32_32_32_b_clnk)
    n_17_17_33_33_b_clnk_geo_mean = geo_mean_func(n_17_17_33_33_b_clnk)
    n_9_9_41_41_b_clnk_geo_mean = geo_mean_func(n_9_9_41_41_b_clnk)
    n_20_20_20_40_b_clnk_geo_mean = geo_mean_func(n_20_20_20_40_b_clnk)
    n_13_13_13_61_b_clnk_geo_mean = geo_mean_func(n_13_13_13_61_b_clnk)
    assert mono_n_25_k_4_b_clnk_geo_mean == n_13_29_29_29_b_clnk_geo_mean == n_4_32_32_32_b_clnk_geo_mean == n_17_17_33_33_b_clnk_geo_mean == n_9_9_41_41_b_clnk_geo_mean == n_20_20_20_40_b_clnk_geo_mean == n_13_13_13_61_b_clnk_geo_mean == 1.

    mono_n_25_k_3_V_clnk_filename = (
        mono_n_25_k_3_filename_prefix + "-V_clnk" + ".npy"
    )
    n_15_30_30_V_clnk_filename = (
        n_15_30_30_filename_prefix + "-V_clnk" + ".npy"
    )
    n_5_35_35_V_clnk_filename = (
        n_5_35_35_filename_prefix + "-V_clnk" + ".npy"
    )
    n_19_19_37_V_clnk_filename = (
        n_19_19_37_filename_prefix + "-V_clnk" + ".npy"
    )
    n_11_11_53_V_clnk_filename = (
        n_11_11_53_filename_prefix + "-V_clnk" + ".npy"
    )

    mono_n_25_k_4_V_clnk_filename = (
        mono_n_25_k_4_filename_prefix + "-V_clnk" + ".npy"
    )
    n_13_29_29_29_V_clnk_filename = (
        n_13_29_29_29_filename_prefix + "-V_clnk" + ".npy"
    )
    n_4_32_32_32_V_clnk_filename = (
        n_4_32_32_32_filename_prefix + "-V_clnk" + ".npy"
    )
    n_17_17_33_33_V_clnk_filename = (
        n_17_17_33_33_filename_prefix + "-V_clnk" + ".npy"
    )
    n_9_9_41_41_V_clnk_filename = (
        n_9_9_41_41_filename_prefix + "-V_clnk" + ".npy"
    )
    n_20_20_20_40_V_clnk_filename = (
        n_20_20_20_40_filename_prefix + "-V_clnk" + ".npy"
    )
    n_13_13_13_61_V_clnk_filename = (
        n_13_13_13_61_filename_prefix + "-V_clnk" + ".npy"
    )

    mono_n_25_k_3_V_clnk = np.load(mono_n_25_k_3_V_clnk_filename)
    n_15_30_30_V_clnk = np.load(n_15_30_30_V_clnk_filename)
    n_5_35_35_V_clnk = np.load(n_5_35_35_V_clnk_filename)
    n_19_19_37_V_clnk = np.load(n_19_19_37_V_clnk_filename)
    n_11_11_53_V_clnk = np.load(n_11_11_53_V_clnk_filename)

    mono_n_25_k_4_V_clnk = np.load(mono_n_25_k_4_V_clnk_filename)
    n_13_29_29_29_V_clnk = np.load(n_13_29_29_29_V_clnk_filename)
    n_4_32_32_32_V_clnk = np.load(n_4_32_32_32_V_clnk_filename)
    n_17_17_33_33_V_clnk = np.load(n_17_17_33_33_V_clnk_filename)
    n_9_9_41_41_V_clnk = np.load(n_9_9_41_41_V_clnk_filename)
    n_20_20_20_40_V_clnk = np.load(n_20_20_20_40_V_clnk_filename)
    n_13_13_13_61_V_clnk = np.load(n_13_13_13_61_V_clnk_filename)

    (mono_n_25_k_3_lmbda, mono_n_25_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     mono_n_25_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     mono_n_25_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(mono_n_25_k_3_filename_prefix)
    )
    (n_15_30_30_lmbda, n_15_30_30_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_15_30_30_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_15_30_30_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_15_30_30_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_15_30_30_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_15_30_30_filename_prefix)
    )
    (n_5_35_35_lmbda, n_5_35_35_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_5_35_35_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_5_35_35_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_5_35_35_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_5_35_35_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_5_35_35_filename_prefix)
    )
    (n_19_19_37_lmbda, n_19_19_37_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_19_19_37_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_19_19_37_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_19_19_37_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_19_19_37_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_19_19_37_filename_prefix)
    )
    (n_11_11_53_lmbda, n_11_11_53_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_11_11_53_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_11_11_53_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_11_11_53_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_11_11_53_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_11_11_53_filename_prefix)
    )

    (mono_n_25_k_4_lmbda, mono_n_25_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     mono_n_25_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     mono_n_25_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(mono_n_25_k_4_filename_prefix)
    )
    (n_13_29_29_29_lmbda, n_13_29_29_29_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_13_29_29_29_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_13_29_29_29_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_13_29_29_29_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_13_29_29_29_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_13_29_29_29_filename_prefix)
    )
    (n_4_32_32_32_lmbda, n_4_32_32_32_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_4_32_32_32_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_4_32_32_32_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_4_32_32_32_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_4_32_32_32_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_4_32_32_32_filename_prefix)
    )
    (n_17_17_33_33_lmbda, n_17_17_33_33_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_17_17_33_33_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_17_17_33_33_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_17_17_33_33_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_17_17_33_33_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_17_17_33_33_filename_prefix)
    )
    (n_9_9_41_41_lmbda, n_9_9_41_41_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_9_9_41_41_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_9_9_41_41_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_9_9_41_41_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_9_9_41_41_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_9_9_41_41_filename_prefix)
    )
    (n_20_20_20_40_lmbda, n_20_20_20_40_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_20_20_20_40_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_20_20_20_40_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_20_20_20_40_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_20_20_20_40_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_20_20_20_40_filename_prefix)
    )
    (n_13_13_13_61_lmbda, n_13_13_13_61_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_13_13_13_61_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda,
     n_13_13_13_61_y_clnk_norm_frame_avrg_so3_quad_lmbda,
     n_13_13_13_61_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
     n_13_13_13_61_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_mechanical_response_data_load(n_13_13_13_61_filename_prefix)
    )

    (mono_n_5_k_3_lmbda, mono_n_5_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     mono_n_5_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(mono_n_5_k_3_filename_prefix)
    )
    (n_4_5_6_lmbda, n_4_5_6_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_4_5_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_4_5_6_filename_prefix)
    )
    (n_3_4_8_lmbda, n_3_4_8_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_3_4_8_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_3_4_8_filename_prefix)
    )
    (n_4_4_7_lmbda, n_4_4_7_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_4_4_7_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_4_4_7_filename_prefix)
    )
    (n_3_3_9_lmbda, n_3_3_9_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_3_3_9_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_3_3_9_filename_prefix)
    )

    (mono_n_100_k_3_lmbda, mono_n_100_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     mono_n_100_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(mono_n_100_k_3_filename_prefix)
    )
    (n_40_130_130_lmbda, n_40_130_130_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_40_130_130_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_40_130_130_filename_prefix)
    )
    (n_10_145_145_lmbda, n_10_145_145_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_10_145_145_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_10_145_145_filename_prefix)
    )
    (n_50_50_200_lmbda, n_50_50_200_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_50_50_200_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_50_50_200_filename_prefix)
    )
    (n_25_25_250_lmbda, n_25_25_250_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_25_25_250_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_25_25_250_filename_prefix)
    )

    (mono_n_5_k_4_lmbda, mono_n_5_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     mono_n_5_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(mono_n_5_k_4_filename_prefix)
    )
    (n_4_5_5_6_lmbda, n_4_5_5_6_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_4_5_5_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_4_5_5_6_filename_prefix)
    )
    (n_3_4_6_7_lmbda, n_3_4_6_7_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_3_4_6_7_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_3_4_6_7_filename_prefix)
    )
    (n_4_4_6_6_lmbda, n_4_4_6_6_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_4_4_6_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_4_4_6_6_filename_prefix)
    )
    (n_3_3_7_7_lmbda, n_3_3_7_7_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_3_3_7_7_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_3_3_7_7_filename_prefix)
    )

    (n_4_4_4_8_lmbda, n_4_4_4_8_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_4_4_4_8_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_4_4_4_8_filename_prefix)
    )
    (n_3_3_3_11_lmbda, n_3_3_3_11_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_3_3_3_11_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_3_3_3_11_filename_prefix)
    )

    (mono_n_100_k_4_lmbda, mono_n_100_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     mono_n_100_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(mono_n_100_k_4_filename_prefix)
    )
    (n_40_120_120_120_lmbda, n_40_120_120_120_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_40_120_120_120_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_40_120_120_120_filename_prefix)
    )
    (n_10_130_130_130_lmbda, n_10_130_130_130_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_10_130_130_130_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_10_130_130_130_filename_prefix)
    )
    (n_50_50_150_150_lmbda, n_50_50_150_150_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_50_50_150_150_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_50_50_150_150_filename_prefix)
    )
    (n_25_25_175_175_lmbda, n_25_25_175_175_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_25_25_175_175_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_25_25_175_175_filename_prefix)
    )
    (n_50_50_50_250_lmbda, n_50_50_50_250_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_50_50_50_250_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_50_50_50_250_filename_prefix)
    )
    (n_25_25_25_325_lmbda, n_25_25_25_325_W_clnk_chns_frame_avrg_so3_quad_lmbda,
     n_25_25_25_325_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda) = (
        clnk_rve_core_analysis_mechanical_response_data_load(n_25_25_25_325_filename_prefix)
    )

    print("mono_n_25_k_3_lmbda_end = {:.2f}".format(mono_n_25_k_3_lmbda[-1]))
    print("n_15_30_30_lmbda_end = {:.2f}".format(n_15_30_30_lmbda[-1]))
    print("n_5_35_35_lmbda_end = {:.2f}".format(n_5_35_35_lmbda[-1]))
    print("n_19_19_37_lmbda_end = {:.2f}".format(n_19_19_37_lmbda[-1]))
    print("n_11_11_53_lmbda_end = {:.2f}".format(n_11_11_53_lmbda[-1]))
    print("\n")
    mono_n_25_k_3_lmbda_rescld = lmbda_rescld_func(mono_n_25_k_3_lmbda)
    n_15_30_30_lmbda_rescld = lmbda_rescld_func(n_15_30_30_lmbda)
    n_5_35_35_lmbda_rescld = lmbda_rescld_func(n_5_35_35_lmbda)
    n_19_19_37_lmbda_rescld = lmbda_rescld_func(n_19_19_37_lmbda)
    n_11_11_53_lmbda_rescld = lmbda_rescld_func(n_11_11_53_lmbda)

    print("mono_n_25_k_4_lmbda_end = {:.2f}".format(mono_n_25_k_4_lmbda[-1]))
    print("n_13_29_29_29_lmbda_end = {:.2f}".format(n_13_29_29_29_lmbda[-1]))
    print("n_4_32_32_32_lmbda_end = {:.2f}".format(n_4_32_32_32_lmbda[-1]))
    print("n_17_17_33_33_lmbda_end = {:.2f}".format(n_17_17_33_33_lmbda[-1]))
    print("n_9_9_41_41_lmbda_end = {:.2f}".format(n_9_9_41_41_lmbda[-1]))
    print("n_20_20_20_40_lmbda_end = {:.2f}".format(n_20_20_20_40_lmbda[-1]))
    print("n_13_13_13_61_lmbda_end = {:.2f}".format(n_13_13_13_61_lmbda[-1]))
    print("\n")
    mono_n_25_k_4_lmbda_rescld = lmbda_rescld_func(mono_n_25_k_4_lmbda)
    n_13_29_29_29_lmbda_rescld = lmbda_rescld_func(n_13_29_29_29_lmbda)
    n_4_32_32_32_lmbda_rescld = lmbda_rescld_func(n_4_32_32_32_lmbda)
    n_17_17_33_33_lmbda_rescld = lmbda_rescld_func(n_17_17_33_33_lmbda)
    n_9_9_41_41_lmbda_rescld = lmbda_rescld_func(n_9_9_41_41_lmbda)
    n_20_20_20_40_lmbda_rescld = lmbda_rescld_func(n_20_20_20_40_lmbda)
    n_13_13_13_61_lmbda_rescld = lmbda_rescld_func(n_13_13_13_61_lmbda)

    print("mono_n_5_k_3_lmbda_end = {:.2f}".format(mono_n_5_k_3_lmbda[-1]))
    print("n_4_5_6_lmbda_end = {:.2f}".format(n_4_5_6_lmbda[-1]))
    print("n_3_4_8_lmbda_end = {:.2f}".format(n_3_4_8_lmbda[-1]))
    print("n_4_4_7_lmbda_end = {:.2f}".format(n_4_4_7_lmbda[-1]))
    print("n_3_3_9_lmbda_end = {:.2f}".format(n_3_3_9_lmbda[-1]))
    print("\n")
    mono_n_5_k_3_lmbda_rescld = lmbda_rescld_func(mono_n_5_k_3_lmbda)
    n_4_5_6_lmbda_rescld = lmbda_rescld_func(n_4_5_6_lmbda)
    n_3_4_8_lmbda_rescld = lmbda_rescld_func(n_3_4_8_lmbda)
    n_4_4_7_lmbda_rescld = lmbda_rescld_func(n_4_4_7_lmbda)
    n_3_3_9_lmbda_rescld = lmbda_rescld_func(n_3_3_9_lmbda)

    print("mono_n_100_k_3_lmbda_end = {:.2f}".format(mono_n_100_k_3_lmbda[-1]))
    print("n_40_130_130_lmbda_end = {:.2f}".format(n_40_130_130_lmbda[-1]))
    print("n_10_145_145_lmbda_end = {:.2f}".format(n_10_145_145_lmbda[-1]))
    print("n_50_50_200_lmbda_end = {:.2f}".format(n_50_50_200_lmbda[-1]))
    print("n_25_25_250_lmbda_end = {:.2f}".format(n_25_25_250_lmbda[-1]))
    print("\n")
    mono_n_100_k_3_lmbda_rescld = lmbda_rescld_func(mono_n_100_k_3_lmbda)
    n_40_130_130_lmbda_rescld = lmbda_rescld_func(n_40_130_130_lmbda)
    n_10_145_145_lmbda_rescld = lmbda_rescld_func(n_10_145_145_lmbda)
    n_50_50_200_lmbda_rescld = lmbda_rescld_func(n_50_50_200_lmbda)
    n_25_25_250_lmbda_rescld = lmbda_rescld_func(n_25_25_250_lmbda)

    print("mono_n_5_k_4_lmbda_end = {:.2f}".format(mono_n_5_k_4_lmbda[-1]))
    print("n_4_5_5_6_lmbda_end = {:.2f}".format(n_4_5_5_6_lmbda[-1]))
    print("n_3_4_6_7_lmbda_end = {:.2f}".format(n_3_4_6_7_lmbda[-1]))
    print("n_4_4_6_6_lmbda_end = {:.2f}".format(n_4_4_6_6_lmbda[-1]))
    print("n_3_3_7_7_lmbda_end = {:.2f}".format(n_3_3_7_7_lmbda[-1]))
    print("n_4_4_4_8_lmbda_end = {:.2f}".format(n_4_4_4_8_lmbda[-1]))
    print("n_3_3_3_11_lmbda_end = {:.2f}".format(n_3_3_3_11_lmbda[-1]))
    print("\n")
    mono_n_5_k_4_lmbda_rescld = lmbda_rescld_func(mono_n_5_k_4_lmbda)
    n_4_5_5_6_lmbda_rescld = lmbda_rescld_func(n_4_5_5_6_lmbda)
    n_3_4_6_7_lmbda_rescld = lmbda_rescld_func(n_3_4_6_7_lmbda)
    n_4_4_6_6_lmbda_rescld = lmbda_rescld_func(n_4_4_6_6_lmbda)
    n_3_3_7_7_lmbda_rescld = lmbda_rescld_func(n_3_3_7_7_lmbda)
    n_4_4_4_8_lmbda_rescld = lmbda_rescld_func(n_4_4_4_8_lmbda)
    n_3_3_3_11_lmbda_rescld = lmbda_rescld_func(n_3_3_3_11_lmbda)

    print("mono_n_100_k_4_lmbda_end = {:.2f}".format(mono_n_100_k_4_lmbda[-1]))
    print("n_40_120_120_120_lmbda_end = {:.2f}".format(n_40_120_120_120_lmbda[-1]))
    print("n_10_130_130_130_lmbda_end = {:.2f}".format(n_10_130_130_130_lmbda[-1]))
    print("n_50_50_150_150_lmbda_end = {:.2f}".format(n_50_50_150_150_lmbda[-1]))
    print("n_25_25_175_175_lmbda_end = {:.2f}".format(n_25_25_175_175_lmbda[-1]))
    print("n_50_50_50_250_lmbda_end = {:.2f}".format(n_50_50_50_250_lmbda[-1]))
    print("n_25_25_25_325_lmbda_end = {:.2f}".format(n_25_25_25_325_lmbda[-1]))
    mono_n_100_k_4_lmbda_rescld = lmbda_rescld_func(mono_n_100_k_4_lmbda)
    n_40_120_120_120_lmbda_rescld = lmbda_rescld_func(n_40_120_120_120_lmbda)
    n_10_130_130_130_lmbda_rescld = lmbda_rescld_func(n_10_130_130_130_lmbda)
    n_50_50_150_150_lmbda_rescld = lmbda_rescld_func(n_50_50_150_150_lmbda)
    n_25_25_175_175_lmbda_rescld = lmbda_rescld_func(n_25_25_175_175_lmbda)
    n_50_50_50_250_lmbda_rescld = lmbda_rescld_func(n_50_50_50_250_lmbda)
    n_25_25_25_325_lmbda_rescld = lmbda_rescld_func(n_25_25_25_325_lmbda)

    mono_n_25_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_15_30_30_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_15_30_30_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_15_30_30_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_5_35_35_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_5_35_35_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_5_35_35_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_19_19_37_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_19_19_37_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_19_19_37_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_11_11_53_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_11_11_53_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_11_11_53_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_25_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_13_29_29_29_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_13_29_29_29_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_13_29_29_29_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_32_32_32_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_32_32_32_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_4_32_32_32_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_17_17_33_33_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_17_17_33_33_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_17_17_33_33_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_9_9_41_41_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_9_9_41_41_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_9_9_41_41_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_20_20_20_40_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_20_20_20_40_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_20_20_20_40_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_13_13_13_61_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_13_13_13_61_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_13_13_13_61_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_5_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_5_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_5_6_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_4_5_6_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_4_8_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_4_8_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_3_4_8_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_4_7_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_4_7_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_4_4_7_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_3_9_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_3_9_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_3_3_9_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_100_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_40_130_130_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_40_130_130_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_40_130_130_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_10_145_145_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_10_145_145_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_10_145_145_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_50_50_200_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_50_50_200_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_50_50_200_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_25_25_250_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_25_25_250_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_25_25_250_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_5_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_5_5_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_5_5_6_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_4_5_5_6_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_4_6_7_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_4_6_7_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_3_4_6_7_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_4_6_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_4_6_6_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_4_4_6_6_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_3_7_7_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_3_7_7_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_3_3_7_7_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_4_4_8_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_4_4_8_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_4_4_4_8_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_3_3_11_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_3_3_11_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_3_3_3_11_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_100_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_40_120_120_120_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_40_120_120_120_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_40_120_120_120_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_10_130_130_130_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_10_130_130_130_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_10_130_130_130_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_50_50_150_150_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_50_50_150_150_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_50_50_150_150_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_25_25_175_175_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_25_25_175_175_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_25_25_175_175_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_50_50_50_250_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_50_50_50_250_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_50_50_50_250_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    n_25_25_25_325_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_25_25_25_325_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - n_25_25_25_325_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_15_30_30_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_15_30_30_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_5_35_35_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_5_35_35_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_19_19_37_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_19_19_37_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_11_11_53_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_11_11_53_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_13_29_29_29_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_13_29_29_29_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_32_32_32_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_4_32_32_32_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_17_17_33_33_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_17_17_33_33_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_9_9_41_41_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_9_9_41_41_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_20_20_20_40_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_20_20_20_40_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_13_13_13_61_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_13_13_13_61_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_5_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_4_5_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_4_8_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_3_4_8_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_4_7_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_4_4_7_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_3_9_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_3_3_9_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_40_130_130_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_40_130_130_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_10_145_145_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_10_145_145_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_50_50_200_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_50_50_200_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_25_25_250_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_25_25_250_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_5_5_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_4_5_5_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_4_6_7_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_3_4_6_7_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_4_6_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_4_4_6_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_3_7_7_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_3_3_7_7_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_4_4_4_8_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_4_4_4_8_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_3_3_3_11_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_3_3_3_11_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_40_120_120_120_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_40_120_120_120_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_10_130_130_130_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_10_130_130_130_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_50_50_150_150_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_50_50_150_150_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_25_25_175_175_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_25_25_175_175_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_50_50_50_250_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_50_50_50_250_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        n_25_25_25_325_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - n_25_25_25_325_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )

    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_3_lmbda_rescld,
            mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_15_30_30_lmbda_rescld,
            n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_5_35_35_lmbda_rescld,
            n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_19_19_37_lmbda_rescld,
            n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_11_11_53_lmbda_rescld,
            n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_4_lmbda_rescld,
            mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_13_29_29_29_lmbda_rescld,
            n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_32_32_32_lmbda_rescld,
            n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_17_17_33_33_lmbda_rescld,
            n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_9_9_41_41_lmbda_rescld,
            n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_20_20_20_40_lmbda_rescld,
            n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_13_13_13_61_lmbda_rescld,
            n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_3_lmbda_rescld,
            mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_5_6_lmbda_rescld,
            n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_4_8_lmbda_rescld,
            n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_4_7_lmbda_rescld,
            n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_3_9_lmbda_rescld,
            n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_3_lmbda_rescld,
            mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_40_130_130_lmbda_rescld,
            n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_10_145_145_lmbda_rescld,
            n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_50_50_200_lmbda_rescld,
            n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_25_25_250_lmbda_rescld,
            n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_4_lmbda_rescld,
            mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_5_5_6_lmbda_rescld,
            n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_4_6_7_lmbda_rescld,
            n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_4_6_6_lmbda_rescld,
            n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_3_7_7_lmbda_rescld,
            n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_4_4_8_lmbda_rescld,
            n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_3_3_11_lmbda_rescld,
            n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_4_lmbda_rescld,
            mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_40_120_120_120_lmbda_rescld,
            n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_10_130_130_130_lmbda_rescld,
            n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_50_50_150_150_lmbda_rescld,
            n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_25_25_175_175_lmbda_rescld,
            n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_50_50_50_250_lmbda_rescld,
            n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_25_25_25_325_lmbda_rescld,
            n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_25_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_15_30_30_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_5_35_35_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_19_19_37_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_11_11_53_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_25_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_13_29_29_29_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_4_32_32_32_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_17_17_33_33_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_9_9_41_41_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_20_20_20_40_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_13_13_13_61_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    
    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_5_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_4_5_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_3_4_8_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_4_4_7_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_3_3_9_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_100_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_40_130_130_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_10_145_145_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_50_50_200_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_25_25_250_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    
    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_5_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_4_5_5_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_3_4_6_7_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_4_4_6_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_3_3_7_7_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_4_4_4_8_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_3_3_3_11_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_100_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_40_120_120_120_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_10_130_130_130_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_50_50_150_150_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_25_25_175_175_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_50_50_50_250_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (n_25_25_25_325_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )

    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_3_lmbda_rescld[1:],
            mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_15_30_30_lmbda_rescld[1:],
            n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_5_35_35_lmbda_rescld[1:],
            n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_19_19_37_lmbda_rescld[1:],
            n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_11_11_53_lmbda_rescld[1:],
            n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_4_lmbda_rescld[1:],
            mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_13_29_29_29_lmbda_rescld[1:],
            n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_32_32_32_lmbda_rescld[1:],
            n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_17_17_33_33_lmbda_rescld[1:],
            n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_9_9_41_41_lmbda_rescld[1:],
            n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_20_20_20_40_lmbda_rescld[1:],
            n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_13_13_13_61_lmbda_rescld[1:],
            n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_3_lmbda_rescld[1:],
            mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_5_6_lmbda_rescld[1:],
            n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_4_8_lmbda_rescld[1:],
            n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_4_7_lmbda_rescld[1:],
            n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_3_9_lmbda_rescld[1:],
            n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_3_lmbda_rescld[1:],
            mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_40_130_130_lmbda_rescld[1:],
            n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_10_145_145_lmbda_rescld[1:],
            n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_50_50_200_lmbda_rescld[1:],
            n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_25_25_250_lmbda_rescld[1:],
            n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_4_lmbda_rescld[1:],
            mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_5_5_6_lmbda_rescld[1:],
            n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_4_6_7_lmbda_rescld[1:],
            n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_4_6_6_lmbda_rescld[1:],
            n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_3_7_7_lmbda_rescld[1:],
            n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_4_4_8_lmbda_rescld[1:],
            n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_3_3_3_11_lmbda_rescld[1:],
            n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_4_lmbda_rescld[1:],
            mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_40_120_120_120_lmbda_rescld[1:],
            n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_10_130_130_130_lmbda_rescld[1:],
            n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_50_50_150_150_lmbda_rescld[1:],
            n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_25_25_175_175_lmbda_rescld[1:],
            n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_50_50_50_250_lmbda_rescld[1:],
            n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_25_25_25_325_lmbda_rescld[1:],
            n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_25_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_3_b_clnk_geo_mean
    )
    n_15_30_30_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_15_30_30_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_15_30_30_b_clnk_geo_mean
    )
    n_5_35_35_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_5_35_35_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_5_35_35_b_clnk_geo_mean
    )
    n_19_19_37_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_19_19_37_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_19_19_37_b_clnk_geo_mean
    )
    n_11_11_53_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_11_11_53_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_11_11_53_b_clnk_geo_mean
    )

    mono_n_25_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_4_b_clnk_geo_mean
    )
    n_13_29_29_29_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_13_29_29_29_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_13_29_29_29_b_clnk_geo_mean
    )
    n_4_32_32_32_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_4_32_32_32_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_4_32_32_32_b_clnk_geo_mean
    )
    n_17_17_33_33_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_17_17_33_33_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_17_17_33_33_b_clnk_geo_mean
    )
    n_9_9_41_41_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_9_9_41_41_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_9_9_41_41_b_clnk_geo_mean
    )
    n_20_20_20_40_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_20_20_20_40_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_20_20_20_40_b_clnk_geo_mean
    )
    n_13_13_13_61_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        n_13_13_13_61_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / n_13_13_13_61_b_clnk_geo_mean
    )

    mono_n_25_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_3_lmbda_rescld,
            mono_n_25_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_15_30_30_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_15_30_30_lmbda_rescld,
            n_15_30_30_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_5_35_35_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_5_35_35_lmbda_rescld,
            n_5_35_35_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_19_19_37_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_19_19_37_lmbda_rescld,
            n_19_19_37_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_11_11_53_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_11_11_53_lmbda_rescld,
            n_11_11_53_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_25_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_4_lmbda_rescld,
            mono_n_25_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_13_29_29_29_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_13_29_29_29_lmbda_rescld,
            n_13_29_29_29_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_4_32_32_32_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_4_32_32_32_lmbda_rescld,
            n_4_32_32_32_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_17_17_33_33_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_17_17_33_33_lmbda_rescld,
            n_17_17_33_33_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_9_9_41_41_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_9_9_41_41_lmbda_rescld,
            n_9_9_41_41_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_20_20_20_40_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_20_20_20_40_lmbda_rescld,
            n_20_20_20_40_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    n_13_13_13_61_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            n_13_13_13_61_lmbda_rescld,
            n_13_13_13_61_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_25_k_3_b_clnk_geo_mean)**3
        * mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_3_V_clnk
    )
    n_15_30_30_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_15_30_30_b_clnk_geo_mean)**3
        * n_15_30_30_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_15_30_30_V_clnk
    )
    n_5_35_35_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_5_35_35_b_clnk_geo_mean)**3
        * n_5_35_35_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_5_35_35_V_clnk
    )
    n_19_19_37_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_19_19_37_b_clnk_geo_mean)**3
        * n_19_19_37_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_19_19_37_V_clnk
    )
    n_11_11_53_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_11_11_53_b_clnk_geo_mean)**3
        * n_11_11_53_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_11_11_53_V_clnk
    )

    mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_25_k_4_b_clnk_geo_mean)**3
        * mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_4_V_clnk
    )
    n_13_29_29_29_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_13_29_29_29_b_clnk_geo_mean)**3
        * n_13_29_29_29_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_13_29_29_29_V_clnk
    )
    n_4_32_32_32_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_4_32_32_32_b_clnk_geo_mean)**3
        * n_4_32_32_32_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_4_32_32_32_V_clnk
    )
    n_17_17_33_33_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_17_17_33_33_b_clnk_geo_mean)**3
        * n_17_17_33_33_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_17_17_33_33_V_clnk
    )
    n_9_9_41_41_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_9_9_41_41_b_clnk_geo_mean)**3
        * n_9_9_41_41_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_9_9_41_41_V_clnk
    )
    n_20_20_20_40_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_20_20_20_40_b_clnk_geo_mean)**3
        * n_20_20_20_40_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_20_20_20_40_V_clnk
    )
    n_13_13_13_61_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*n_13_13_13_61_b_clnk_geo_mean)**3
        * n_13_13_13_61_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / n_13_13_13_61_V_clnk
    )

    mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_15_30_30_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_15_30_30_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_5_35_35_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_5_35_35_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_19_19_37_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_19_19_37_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_11_11_53_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_11_11_53_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    
    mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_13_29_29_29_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_13_29_29_29_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_4_32_32_32_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_4_32_32_32_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_17_17_33_33_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_17_17_33_33_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_9_9_41_41_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_9_9_41_41_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_20_20_20_40_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_20_20_20_40_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    n_13_13_13_61_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            n_13_13_13_61_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )

    for kappa_indx in range(3):
        mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_15_30_30_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_15_30_30_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_5_35_35_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_5_35_35_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_19_19_37_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_19_19_37_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_11_11_53_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_11_11_53_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        
        mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_13_29_29_29_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_13_29_29_29_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_4_32_32_32_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_4_32_32_32_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_17_17_33_33_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_17_17_33_33_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_9_9_41_41_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_9_9_41_41_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_20_20_20_40_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_20_20_20_40_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        n_13_13_13_61_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                n_13_13_13_61_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )

    fig_4a_poly_n_mean_25_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename = (
        filepath + "fig_4a_poly_n_mean_25_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld,
        mono_n_25_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-.", color="black")
    ax.semilogy(
        n_13_29_29_29_lmbda_rescld,
        n_13_29_29_29_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:blue")
    ax.semilogy(
        n_17_17_33_33_lmbda_rescld,
        n_17_17_33_33_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:orange")
    ax.semilogy(
        n_20_20_20_40_lmbda_rescld,
        n_20_20_20_40_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:green")
    ax.semilogy(
        n_4_32_32_32_lmbda_rescld,
        n_4_32_32_32_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:red")
    ax.semilogy(
        n_9_9_41_41_lmbda_rescld,
        n_9_9_41_41_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:purple")
    ax.semilogy(
        n_13_13_13_61_lmbda_rescld,
        n_13_13_13_61_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:brown")
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld,
        mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_4_lmbda_rescld),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_13_29_29_29_lmbda_rescld,
        n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_13_29_29_29_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_13_29_29_29_n_clnk_legend_label)
    ax.semilogy(
        n_17_17_33_33_lmbda_rescld,
        n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_17_17_33_33_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange",
        label=n_17_17_33_33_n_clnk_legend_label)
    ax.semilogy(
        n_20_20_20_40_lmbda_rescld,
        n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_20_20_20_40_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_20_20_20_40_n_clnk_legend_label)
    ax.semilogy(
        n_4_32_32_32_lmbda_rescld,
        n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_32_32_32_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_4_32_32_32_n_clnk_legend_label)
    ax.semilogy(
        n_9_9_41_41_lmbda_rescld,
        n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_9_9_41_41_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:purple",
        label=n_9_9_41_41_n_clnk_legend_label)
    ax.semilogy(
        n_13_13_13_61_lmbda_rescld,
        n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_13_13_13_61_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_13_13_13_61_n_clnk_legend_label)
    ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([4.e-6, 200.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-5, 1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.e0, 1.e1, 1.e2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-5}~$", "$10^{-4}~$", "$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$", "$10^0~$", "$10^1~$", "$10^2~$"])
    # ax.set_xlabel("$\\left[\\lambda - 1\\right] / \\left[\\lambda_{\\text{max}} - 1\\right]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{ch}}\\rceil\\rceil / k_B T~(-~\\cdot),~\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / k_B T~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_4a_poly_n_mean_25_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename)
    plt.close()

    fig_4b_poly_n_mean_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename = (
        filepath + "fig_4b_poly_n_mean_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld[1:],
        mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_4_lmbda_rescld[1:]),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_13_29_29_29_lmbda_rescld[1:],
        n_13_29_29_29_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_13_29_29_29_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_13_29_29_29_n_clnk_legend_label)
    ax.semilogy(
        n_17_17_33_33_lmbda_rescld[1:],
        n_17_17_33_33_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_17_17_33_33_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:orange",
        label=n_17_17_33_33_n_clnk_legend_label)
    ax.semilogy(
        n_20_20_20_40_lmbda_rescld[1:],
        n_20_20_20_40_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_20_20_20_40_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_20_20_20_40_n_clnk_legend_label)
    ax.semilogy(
        n_4_32_32_32_lmbda_rescld[1:],
        n_4_32_32_32_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_32_32_32_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_4_32_32_32_n_clnk_legend_label)
    ax.semilogy(
        n_9_9_41_41_lmbda_rescld[1:],
        n_9_9_41_41_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_9_9_41_41_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:purple",
        label=n_9_9_41_41_n_clnk_legend_label)
    ax.semilogy(
        n_13_13_13_61_lmbda_rescld[1:],
        n_13_13_13_61_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_13_13_13_61_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_13_13_13_61_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.002, 0.05])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-2}~$"])
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_4b_poly_n_mean_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename)
    plt.close()

    fig_4c_poly_n_mean_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename = (
        filepath + "fig_4c_poly_n_mean_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld,
        mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_13_29_29_29_lmbda_rescld,
        n_13_29_29_29_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_13_29_29_29_n_clnk_legend_label)
    ax.semilogy(
        n_17_17_33_33_lmbda_rescld,
        n_17_17_33_33_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:orange",
        label=n_17_17_33_33_n_clnk_legend_label)
    ax.semilogy(
        n_20_20_20_40_lmbda_rescld,
        n_20_20_20_40_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_20_20_20_40_n_clnk_legend_label)
    ax.semilogy(
        n_4_32_32_32_lmbda_rescld,
        n_4_32_32_32_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_4_32_32_32_n_clnk_legend_label)
    ax.semilogy(
        n_9_9_41_41_lmbda_rescld,
        n_9_9_41_41_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:purple",
        label=n_9_9_41_41_n_clnk_legend_label)
    ax.semilogy(
        n_13_13_13_61_lmbda_rescld,
        n_13_13_13_61_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_13_13_13_61_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.6, 4.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e0])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^0~$"])
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor V_{\\text{fl}} \\rceil\\rceil / \\leftparen \\sqrt{2 \\pi} b\\rightparen^3$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_4c_poly_n_mean_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename)
    plt.close()

    fig_4d_poly_n_mean_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename = (
        filepath + "fig_4d_poly_n_mean_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    for kappa_indx in range(3):
        ax.semilogy(
            mono_n_25_k_4_lmbda_rescld,
            mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
            linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
            color="black")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_13_29_29_29_lmbda_rescld,
                n_13_29_29_29_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue", label=n_13_29_29_29_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_13_29_29_29_lmbda_rescld,
                n_13_29_29_29_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_17_17_33_33_lmbda_rescld,
                n_17_17_33_33_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:orange", label=n_17_17_33_33_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_17_17_33_33_lmbda_rescld,
                n_17_17_33_33_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:orange")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_20_20_20_40_lmbda_rescld,
                n_20_20_20_40_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green", label=n_20_20_20_40_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_20_20_20_40_lmbda_rescld,
                n_20_20_20_40_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_4_32_32_32_lmbda_rescld,
                n_4_32_32_32_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:red", label=n_4_32_32_32_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_4_32_32_32_lmbda_rescld,
                n_4_32_32_32_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:red")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_9_9_41_41_lmbda_rescld,
                n_9_9_41_41_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:purple", label=n_9_9_41_41_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_9_9_41_41_lmbda_rescld,
                n_9_9_41_41_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:purple")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_13_13_13_61_lmbda_rescld,
                n_13_13_13_61_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:brown", label=n_13_13_13_61_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_13_13_13_61_lmbda_rescld,
                n_13_13_13_61_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:brown")
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([0.03, 40.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e0, 1.e1, 1.e2, 1.e3])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^0~$", "$10^1~$", "$10^2~$", "$10^3~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\kappa_1 \\rceil\\rceil~(--),~\\lfloor\\lfloor \\kappa_2 \\rceil\\rceil~(\\cdot\\cdot),~\\lfloor\\lfloor \\kappa_3 \\rceil\\rceil~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_4d_poly_n_mean_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename)
    plt.close()

    fig_4e_poly_n_mean_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename = (
        filepath + "fig_4e_poly_n_mean_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld,
        mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_13_29_29_29_lmbda_rescld,
        n_13_29_29_29_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_13_29_29_29_n_clnk_legend_label)
    ax.semilogy(
        n_17_17_33_33_lmbda_rescld,
        n_17_17_33_33_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:orange",
        label=n_17_17_33_33_n_clnk_legend_label)
    ax.semilogy(
        n_20_20_20_40_lmbda_rescld,
        n_20_20_20_40_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_20_20_20_40_n_clnk_legend_label)
    ax.semilogy(
        n_4_32_32_32_lmbda_rescld,
        n_4_32_32_32_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_4_32_32_32_n_clnk_legend_label)
    ax.semilogy(
        n_9_9_41_41_lmbda_rescld,
        n_9_9_41_41_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:purple",
        label=n_9_9_41_41_n_clnk_legend_label)
    ax.semilogy(
        n_13_13_13_61_lmbda_rescld,
        n_13_13_13_61_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_13_13_13_61_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([0.6, 4.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([2.e-1, 3.e-1, 4.e-1, 6.e-1, 8.e-1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$2\\times 10^{-1}~$", "$3\\times 10^{-1}~$", "$4\\times 10^{-1}~$", "$6\\times 10^{-1}~$", "$8\\times 10^{-1}~$"])
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor V_{\\text{fl}} \\rceil\\rceil / V_c$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_4e_poly_n_mean_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename)
    plt.close()

    fig_4f_poly_n_mean_25_k_4_nrmlzd_y_clnk_norm_plot_fig_filename = (
        filepath + "fig_4f_poly_n_mean_25_k_4_nrmlzd_y_clnk_norm_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        n_13_29_29_29_lmbda_rescld,
        n_13_29_29_29_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_13_29_29_29_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_13_29_29_29_n_clnk_legend_label)
    ax.semilogy(
        n_17_17_33_33_lmbda_rescld,
        n_17_17_33_33_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_17_17_33_33_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange",
        label=n_17_17_33_33_n_clnk_legend_label)
    ax.semilogy(
        n_20_20_20_40_lmbda_rescld,
        n_20_20_20_40_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_20_20_20_40_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_20_20_20_40_n_clnk_legend_label)
    ax.semilogy(
        n_4_32_32_32_lmbda_rescld,
        n_4_32_32_32_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_32_32_32_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_4_32_32_32_n_clnk_legend_label)
    ax.semilogy(
        n_9_9_41_41_lmbda_rescld,
        n_9_9_41_41_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_9_9_41_41_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:purple",
        label=n_9_9_41_41_n_clnk_legend_label)
    ax.semilogy(
        n_13_13_13_61_lmbda_rescld,
        n_13_13_13_61_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_13_13_13_61_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_13_13_13_61_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.e-2, 4.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-2, 1.e-1, 1.e0])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-2}~$", "$10^{-1}~$", "$10^0~$"])
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor |\\mathbf{y}_{\\mathbf{Q}_0}^{\\star}| \\rceil\\rceil/b$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_4f_poly_n_mean_25_k_4_nrmlzd_y_clnk_norm_plot_fig_filename)
    plt.close()

    fig_app3a_poly_n_mean_25_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename = (
        filepath + "fig_app3a_poly_n_mean_25_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld,
        mono_n_25_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-.", color="black")
    ax.semilogy(
        n_15_30_30_lmbda_rescld,
        n_15_30_30_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:blue")
    ax.semilogy(
        n_19_19_37_lmbda_rescld,
        n_19_19_37_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:green")
    ax.semilogy(
        n_5_35_35_lmbda_rescld,
        n_5_35_35_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:red")
    ax.semilogy(
        n_11_11_53_lmbda_rescld,
        n_11_11_53_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:brown")
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld,
        mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_3_lmbda_rescld),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_15_30_30_lmbda_rescld,
        n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_15_30_30_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_15_30_30_n_clnk_legend_label)
    ax.semilogy(
        n_19_19_37_lmbda_rescld,
        n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_19_19_37_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_19_19_37_n_clnk_legend_label)
    ax.semilogy(
        n_5_35_35_lmbda_rescld,
        n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_5_35_35_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_5_35_35_n_clnk_legend_label)
    ax.semilogy(
        n_11_11_53_lmbda_rescld,
        n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_11_11_53_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_11_11_53_n_clnk_legend_label)
    ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([4.e-6, 200.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-5, 1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.e0, 1.e1, 1.e2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-5}~$", "$10^{-4}~$", "$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$", "$10^0~$", "$10^1~$", "$10^2~$"])
    # ax.set_xlabel("$\\left[\\lambda - 1\\right] / \\left[\\lambda_{\\text{max}} - 1\\right]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{ch}}\\rceil\\rceil / k_B T~(-~\\cdot),~\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / k_B T~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app3a_poly_n_mean_25_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename)
    plt.close()

    fig_app3b_poly_n_mean_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename = (
        filepath + "fig_app3b_poly_n_mean_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld[1:],
        mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_3_lmbda_rescld[1:]),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_15_30_30_lmbda_rescld[1:],
        n_15_30_30_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_15_30_30_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_15_30_30_n_clnk_legend_label)
    ax.semilogy(
        n_19_19_37_lmbda_rescld[1:],
        n_19_19_37_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_19_19_37_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_19_19_37_n_clnk_legend_label)
    ax.semilogy(
        n_5_35_35_lmbda_rescld[1:],
        n_5_35_35_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_5_35_35_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_5_35_35_n_clnk_legend_label)
    ax.semilogy(
        n_11_11_53_lmbda_rescld[1:],
        n_11_11_53_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_11_11_53_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_11_11_53_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.e-4, 0.06])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-4, 1.e-3, 1.e-2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-4}~$", "$10^{-3}~$", "$10^{-2}~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app3b_poly_n_mean_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename)
    plt.close()

    fig_app3c_poly_n_mean_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename = (
        filepath + "fig_app3c_poly_n_mean_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld,
        mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_15_30_30_lmbda_rescld,
        n_15_30_30_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_15_30_30_n_clnk_legend_label)
    ax.semilogy(
        n_19_19_37_lmbda_rescld,
        n_19_19_37_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_19_19_37_n_clnk_legend_label)
    ax.semilogy(
        n_5_35_35_lmbda_rescld,
        n_5_35_35_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_5_35_35_n_clnk_legend_label)
    ax.semilogy(
        n_11_11_53_lmbda_rescld,
        n_11_11_53_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_11_11_53_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.0, 5.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e0, 2.e0, 3.e0, 4.e0])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^0~$", "$2\\times 10^0~$", "$3\\times 10^0~$", "$4\\times 10^0~$"])
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor V_{\\text{fl}} \\rceil\\rceil / \\leftparen \\sqrt{2 \\pi} b\\rightparen^3$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app3c_poly_n_mean_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename)
    plt.close()

    fig_app3d_poly_n_mean_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename = (
        filepath + "fig_app3d_poly_n_mean_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    for kappa_indx in range(3):
        ax.semilogy(
            mono_n_25_k_3_lmbda_rescld,
            mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
            linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
            color="black")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_15_30_30_lmbda_rescld,
                n_15_30_30_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue", label=n_15_30_30_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_15_30_30_lmbda_rescld,
                n_15_30_30_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_19_19_37_lmbda_rescld,
                n_19_19_37_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green", label=n_19_19_37_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_19_19_37_lmbda_rescld,
                n_19_19_37_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_5_35_35_lmbda_rescld,
                n_5_35_35_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:red", label=n_5_35_35_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_5_35_35_lmbda_rescld,
                n_5_35_35_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:red")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                n_11_11_53_lmbda_rescld,
                n_11_11_53_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:brown", label=n_11_11_53_n_clnk_legend_label)
        else:
            ax.semilogy(
                n_11_11_53_lmbda_rescld,
                n_11_11_53_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:brown")
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([0.03, 40.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e0, 1.e1, 1.e2, 1.e3])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^0~$", "$10^1~$", "$10^2~$", "$10^3~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\kappa_1 \\rceil\\rceil~(--),~\\lfloor\\lfloor \\kappa_2 \\rceil\\rceil~(\\cdot\\cdot),~\\lfloor\\lfloor \\kappa_3 \\rceil\\rceil~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app3d_poly_n_mean_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename)
    plt.close()

    fig_app3e_poly_n_mean_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename = (
        filepath + "fig_app3e_poly_n_mean_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld,
        mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_15_30_30_lmbda_rescld,
        n_15_30_30_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_15_30_30_n_clnk_legend_label)
    ax.semilogy(
        n_19_19_37_lmbda_rescld,
        n_19_19_37_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_19_19_37_n_clnk_legend_label)
    ax.semilogy(
        n_5_35_35_lmbda_rescld,
        n_5_35_35_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_5_35_35_n_clnk_legend_label)
    ax.semilogy(
        n_11_11_53_lmbda_rescld,
        n_11_11_53_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_11_11_53_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([0.6, 4.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-1, 2.e-1, 3.e-1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$2\\times 10^{-1}~$", "$2\\times 10^{-1}~$", "$3\\times 10^{-1}~$"])
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor V_{\\text{fl}} \\rceil\\rceil / V_c$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app3e_poly_n_mean_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename)
    plt.close()

    fig_app3f_poly_n_mean_25_k_3_nrmlzd_y_clnk_norm_plot_fig_filename = (
        filepath + "fig_app3f_poly_n_mean_25_k_3_nrmlzd_y_clnk_norm_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        n_15_30_30_lmbda_rescld,
        n_15_30_30_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_15_30_30_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_15_30_30_n_clnk_legend_label)
    ax.semilogy(
        n_19_19_37_lmbda_rescld,
        n_19_19_37_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_19_19_37_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_19_19_37_n_clnk_legend_label)
    ax.semilogy(
        n_5_35_35_lmbda_rescld,
        n_5_35_35_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_5_35_35_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_5_35_35_n_clnk_legend_label)
    ax.semilogy(
        n_11_11_53_lmbda_rescld,
        n_11_11_53_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(n_11_11_53_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_11_11_53_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.e-1, 4.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-1, 1.e0])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-1}~$", "$10^0~$"])
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor |\\mathbf{y}_{\\mathbf{Q}_0}^{\\star}| \\rceil\\rceil/b$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app3f_poly_n_mean_25_k_3_nrmlzd_y_clnk_norm_plot_fig_filename)
    plt.close()

    fig_app4a_poly_n_mean_5_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename = (
        filepath + "fig_app4a_poly_n_mean_5_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_4_lmbda_rescld,
        mono_n_5_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-.", color="black")
    ax.semilogy(
        n_4_5_5_6_lmbda_rescld,
        n_4_5_5_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:blue")
    ax.semilogy(
        n_4_4_6_6_lmbda_rescld,
        n_4_4_6_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:orange")
    ax.semilogy(
        n_4_4_4_8_lmbda_rescld,
        n_4_4_4_8_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:green")
    ax.semilogy(
        n_3_4_6_7_lmbda_rescld,
        n_3_4_6_7_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:red")
    ax.semilogy(
        n_3_3_7_7_lmbda_rescld,
        n_3_3_7_7_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:purple")
    ax.semilogy(
        n_3_3_3_11_lmbda_rescld,
        n_3_3_3_11_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:brown")
    ax.semilogy(
        mono_n_5_k_4_lmbda_rescld,
        mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_4_lmbda_rescld),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_4_5_5_6_lmbda_rescld,
        n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_5_5_6_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_4_5_5_6_n_clnk_legend_label)
    ax.semilogy(
        n_4_4_6_6_lmbda_rescld,
        n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_4_6_6_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange",
        label=n_4_4_6_6_n_clnk_legend_label)
    ax.semilogy(
        n_4_4_4_8_lmbda_rescld,
        n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_4_4_8_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_4_4_4_8_n_clnk_legend_label)
    ax.semilogy(
        n_3_4_6_7_lmbda_rescld,
        n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_4_6_7_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_3_4_6_7_n_clnk_legend_label)
    ax.semilogy(
        n_3_3_7_7_lmbda_rescld[15:],
        n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_3_7_7_lmbda_rescld[15:]),
        linewidth=linewidth, linestyle="-", color="tab:purple",
        label=n_3_3_7_7_n_clnk_legend_label)
    ax.semilogy(
        n_3_3_3_11_lmbda_rescld[15:],
        n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_3_3_11_lmbda_rescld[15:]),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_3_3_3_11_n_clnk_legend_label)
    ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([4.e-5, 20.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.e0, 1.e1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-4}~$", "$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$", "$10^0~$", "$10^1~$"])
    # ax.set_xlabel("$\\left[\\lambda - 1\\right] / \\left[\\lambda_{\\text{max}} - 1\\right]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{ch}}\\rceil\\rceil / k_B T~(-~\\cdot),~\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / k_B T~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app4a_poly_n_mean_5_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename)
    plt.close()

    fig_app4b_poly_n_mean_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename = (
        filepath + "fig_app4b_poly_n_mean_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_4_lmbda_rescld[1:],
        mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_4_lmbda_rescld[1:]),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_4_5_5_6_lmbda_rescld[1:],
        n_4_5_5_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_5_5_6_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_4_5_5_6_n_clnk_legend_label)
    ax.semilogy(
        n_4_4_6_6_lmbda_rescld[1:],
        n_4_4_6_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_4_6_6_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:orange",
        label=n_4_4_6_6_n_clnk_legend_label)
    ax.semilogy(
        n_4_4_4_8_lmbda_rescld[1:],
        n_4_4_4_8_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_4_4_8_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_4_4_4_8_n_clnk_legend_label)
    ax.semilogy(
        n_3_4_6_7_lmbda_rescld[1:],
        n_3_4_6_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_4_6_7_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_3_4_6_7_n_clnk_legend_label)
    ax.semilogy(
        n_3_3_7_7_lmbda_rescld[15:],
        n_3_3_7_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_3_7_7_lmbda_rescld[15:]),
        linewidth=linewidth, linestyle="-", color="tab:purple",
        label=n_3_3_7_7_n_clnk_legend_label)
    ax.semilogy(
        n_3_3_3_11_lmbda_rescld[15:],
        n_3_3_3_11_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_3_3_11_lmbda_rescld[15:]),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_3_3_3_11_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.01, 0.3])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-2, 1.e-1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-2}~$", "$10^{-1}~$"])
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app4b_poly_n_mean_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename)
    plt.close()

    fig_app4c_poly_n_mean_100_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename = (
        filepath + "fig_app4c_poly_n_mean_100_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_100_k_4_lmbda_rescld,
        mono_n_100_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-.", color="black")
    ax.semilogy(
        n_40_120_120_120_lmbda_rescld,
        n_40_120_120_120_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:blue")
    ax.semilogy(
        n_50_50_150_150_lmbda_rescld,
        n_50_50_150_150_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:orange")
    ax.semilogy(
        n_50_50_50_250_lmbda_rescld,
        n_50_50_50_250_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:green")
    ax.semilogy(
        n_10_130_130_130_lmbda_rescld,
        n_10_130_130_130_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:red")
    ax.semilogy(
        n_25_25_175_175_lmbda_rescld,
        n_25_25_175_175_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:purple")
    ax.semilogy(
        n_25_25_25_325_lmbda_rescld,
        n_25_25_25_325_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:brown")
    ax.semilogy(
        mono_n_100_k_4_lmbda_rescld,
        mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_4_lmbda_rescld),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_40_120_120_120_lmbda_rescld,
        n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_40_120_120_120_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_40_120_120_120_n_clnk_legend_label)
    ax.semilogy(
        n_50_50_150_150_lmbda_rescld,
        n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_50_50_150_150_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange",
        label=n_50_50_150_150_n_clnk_legend_label)
    ax.semilogy(
        n_50_50_50_250_lmbda_rescld,
        n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_50_50_50_250_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_50_50_50_250_n_clnk_legend_label)
    ax.semilogy(
        n_10_130_130_130_lmbda_rescld,
        n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_10_130_130_130_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_10_130_130_130_n_clnk_legend_label)
    ax.semilogy(
        n_25_25_175_175_lmbda_rescld,
        n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_25_25_175_175_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:purple",
        label=n_25_25_175_175_n_clnk_legend_label)
    ax.semilogy(
        n_25_25_25_325_lmbda_rescld,
        n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_25_25_25_325_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_25_25_25_325_n_clnk_legend_label)
    ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([6.e-6, 500.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-5, 1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.e0, 1.e1, 1.e2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-5}~$", "$10^{-4}~$", "$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$", "$10^0~$", "$10^1~$", "$10^2~$"])
    ax.set_xlabel("$\\left[\\lambda - 1\\right] / \\left[\\lambda_{\\text{max}} - 1\\right]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{ch}}\\rceil\\rceil / k_B T~(-~\\cdot),~\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / k_B T~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app4c_poly_n_mean_100_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename)
    plt.close()

    fig_app4d_poly_n_mean_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename = (
        filepath + "fig_app4d_poly_n_mean_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_100_k_4_lmbda_rescld[1:],
        mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_4_lmbda_rescld[1:]),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_40_120_120_120_lmbda_rescld[1:],
        n_40_120_120_120_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_40_120_120_120_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_40_120_120_120_n_clnk_legend_label)
    ax.semilogy(
        n_50_50_150_150_lmbda_rescld[1:],
        n_50_50_150_150_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_50_50_150_150_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:orange",
        label=n_50_50_150_150_n_clnk_legend_label)
    ax.semilogy(
        n_50_50_50_250_lmbda_rescld[1:],
        n_50_50_50_250_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_50_50_50_250_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_50_50_50_250_n_clnk_legend_label)
    ax.semilogy(
        n_10_130_130_130_lmbda_rescld[1:],
        n_10_130_130_130_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_10_130_130_130_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_10_130_130_130_n_clnk_legend_label)
    ax.semilogy(
        n_25_25_175_175_lmbda_rescld[1:],
        n_25_25_175_175_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_25_25_175_175_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:purple",
        label=n_25_25_175_175_n_clnk_legend_label)
    ax.semilogy(
        n_25_25_25_325_lmbda_rescld[1:],
        n_25_25_25_325_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_25_25_25_325_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_25_25_25_325_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([2.e-4, 0.03])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-3, 1.e-2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-3}~$", "$10^{-2}~$"])
    # ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app4d_poly_n_mean_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename)
    plt.close()
    
    fig_app5a_poly_n_mean_5_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename = (
        filepath + "fig_app5a_poly_n_mean_5_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_3_lmbda_rescld,
        mono_n_5_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-.", color="black")
    ax.semilogy(
        n_4_5_6_lmbda_rescld,
        n_4_5_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:blue")
    ax.semilogy(
        n_4_4_7_lmbda_rescld,
        n_4_4_7_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:green")
    ax.semilogy(
        n_3_4_8_lmbda_rescld,
        n_3_4_8_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:red")
    ax.semilogy(
        n_3_3_9_lmbda_rescld,
        n_3_3_9_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:brown")
    ax.semilogy(
        mono_n_5_k_3_lmbda_rescld,
        mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_3_lmbda_rescld),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_4_5_6_lmbda_rescld,
        n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_5_6_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_4_5_6_n_clnk_legend_label)
    ax.semilogy(
        n_4_4_7_lmbda_rescld,
        n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_4_7_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_4_4_7_n_clnk_legend_label)
    ax.semilogy(
        n_3_4_8_lmbda_rescld,
        n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_4_8_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_3_4_8_n_clnk_legend_label)
    ax.semilogy(
        n_3_3_9_lmbda_rescld[15:],
        n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_3_9_lmbda_rescld[15:]),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_3_3_9_n_clnk_legend_label)
    ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([4.e-6, 20.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-5, 1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.e0, 1.e1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-5}~$", "$10^{-4}~$", "$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$", "$10^0~$", "$10^1~$"])
    # ax.set_xlabel("$\\left[\\lambda - 1\\right] / \\left[\\lambda_{\\text{max}} - 1\\right]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{ch}}\\rceil\\rceil / k_B T~(-~\\cdot),~\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / k_B T~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app5a_poly_n_mean_5_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename)
    plt.close()

    fig_app5b_poly_n_mean_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename = (
        filepath + "fig_app5b_poly_n_mean_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_3_lmbda_rescld[1:],
        mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_3_lmbda_rescld[1:]),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_4_5_6_lmbda_rescld[1:],
        n_4_5_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_5_6_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_4_5_6_n_clnk_legend_label)
    ax.semilogy(
        n_4_4_7_lmbda_rescld[1:],
        n_4_4_7_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_4_4_7_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_4_4_7_n_clnk_legend_label)
    ax.semilogy(
        n_3_4_8_lmbda_rescld[1:],
        n_3_4_8_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_4_8_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_3_4_8_n_clnk_legend_label)
    ax.semilogy(
        n_3_3_9_lmbda_rescld[15:],
        n_3_3_9_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_3_3_9_lmbda_rescld[15:]),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_3_3_9_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.01, 0.3])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-2, 1.e-1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-2}~$", "$10^{-1}~$"])
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app5b_poly_n_mean_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename)
    plt.close()

    fig_app5c_poly_n_mean_100_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename = (
        filepath + "fig_app5c_poly_n_mean_100_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_100_k_3_lmbda_rescld,
        mono_n_100_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth*0.75, linestyle="-.", color="black")
    ax.semilogy(
        n_40_130_130_lmbda_rescld,
        n_40_130_130_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:blue")
    ax.semilogy(
        n_50_50_200_lmbda_rescld,
        n_50_50_200_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:green")
    ax.semilogy(
        n_10_145_145_lmbda_rescld,
        n_10_145_145_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:red")
    ax.semilogy(
        n_25_25_250_lmbda_rescld,
        n_25_25_250_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:brown")
    ax.semilogy(
        mono_n_100_k_3_lmbda_rescld,
        mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_3_lmbda_rescld),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_40_130_130_lmbda_rescld,
        n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_40_130_130_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_40_130_130_n_clnk_legend_label)
    ax.semilogy(
        n_50_50_200_lmbda_rescld,
        n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_50_50_200_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_50_50_200_n_clnk_legend_label)
    ax.semilogy(
        n_10_145_145_lmbda_rescld,
        n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_10_145_145_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_10_145_145_n_clnk_legend_label)
    ax.semilogy(
        n_25_25_250_lmbda_rescld,
        n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(n_25_25_250_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_25_25_250_n_clnk_legend_label)
    ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([6.e-6, 500.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-5, 1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.e0, 1.e1, 1.e2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-5}~$", "$10^{-4}~$", "$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$", "$10^0~$", "$10^1~$", "$10^2~$"])
    ax.set_xlabel("$\\left[\\lambda - 1\\right] / \\left[\\lambda_{\\text{max}} - 1\\right]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{ch}}\\rceil\\rceil / k_B T~(-~\\cdot),~\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / k_B T~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app5c_poly_n_mean_100_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename)
    plt.close()

    fig_app5d_poly_n_mean_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename = (
        filepath + "fig_app5d_poly_n_mean_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_100_k_3_lmbda_rescld[1:],
        mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_3_lmbda_rescld[1:]),
        linewidth=linewidth*0.75, linestyle="-", color="black")
    ax.semilogy(
        n_40_130_130_lmbda_rescld[1:],
        n_40_130_130_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_40_130_130_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:blue",
        label=n_40_130_130_n_clnk_legend_label)
    ax.semilogy(
        n_50_50_200_lmbda_rescld[1:],
        n_50_50_200_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_50_50_200_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:green",
        label=n_50_50_200_n_clnk_legend_label)
    ax.semilogy(
        n_10_145_145_lmbda_rescld[1:],
        n_10_145_145_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_10_145_145_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:red",
        label=n_10_145_145_n_clnk_legend_label)
    ax.semilogy(
        n_25_25_250_lmbda_rescld[1:],
        n_25_25_250_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(n_25_25_250_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:brown",
        label=n_25_25_250_n_clnk_legend_label)
    # ax.legend(ncols=2, fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([0.002, 0.05])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-3, 1.e-2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-3}~$", "$10^{-2}~$"])
    # ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app5d_poly_n_mean_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename)
    plt.close()

if __name__ == "__main__":
    import time
    
    start_time = time.perf_counter()
    main()
    end_time = time.perf_counter()

    execution_time = end_time - start_time
    print(f"Polydisperse Morovati-Dargazany polymer network cross-link RVE deformation plotting analysis took {execution_time} seconds to run")