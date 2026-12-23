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
from src.helpers.means import geo_mean_func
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
    window, iterations = 3, 2

    filepath = filepath_str("clnk_flucts")

    mono_n_5_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_0"
    )
    mono_n_25_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_1"
    )
    mono_n_100_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_2"
    )

    mono_n_5_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_3"
    )
    mono_n_25_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_4"
    )
    mono_n_100_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_5"
    )

    mono_n_5_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_6"
    )
    mono_n_25_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_7"
    )
    mono_n_100_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261201", "A", 0)
        + f"-clnk_indx_8"
    )

    mono_n_5_k_3_n_clnk_filename = (
        mono_n_5_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_25_k_3_n_clnk_filename = (
        mono_n_25_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_100_k_3_n_clnk_filename = (
        mono_n_100_k_3_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_5_k_4_n_clnk_filename = (
        mono_n_5_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_25_k_4_n_clnk_filename = (
        mono_n_25_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_100_k_4_n_clnk_filename = (
        mono_n_100_k_4_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_5_k_6_n_clnk_filename = (
        mono_n_5_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_25_k_6_n_clnk_filename = (
        mono_n_25_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_100_k_6_n_clnk_filename = (
        mono_n_100_k_6_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_5_k_3_n_clnk = np.load(mono_n_5_k_3_n_clnk_filename)
    mono_n_25_k_3_n_clnk = np.load(mono_n_25_k_3_n_clnk_filename)
    mono_n_100_k_3_n_clnk = np.load(mono_n_100_k_3_n_clnk_filename)

    mono_n_5_k_4_n_clnk = np.load(mono_n_5_k_4_n_clnk_filename)
    mono_n_25_k_4_n_clnk = np.load(mono_n_25_k_4_n_clnk_filename)
    mono_n_100_k_4_n_clnk = np.load(mono_n_100_k_4_n_clnk_filename)

    mono_n_5_k_6_n_clnk = np.load(mono_n_5_k_6_n_clnk_filename)
    mono_n_25_k_6_n_clnk = np.load(mono_n_25_k_6_n_clnk_filename)
    mono_n_100_k_6_n_clnk = np.load(mono_n_100_k_6_n_clnk_filename)

    mono_n_5_k_3_b_clnk_filename = (
        mono_n_5_k_3_filename_prefix + "-b_clnk" + ".npy"
    )
    mono_n_25_k_3_b_clnk_filename = (
        mono_n_25_k_3_filename_prefix + "-b_clnk" + ".npy"
    )
    mono_n_100_k_3_b_clnk_filename = (
        mono_n_100_k_3_filename_prefix + "-b_clnk" + ".npy"
    )

    mono_n_5_k_4_b_clnk_filename = (
        mono_n_5_k_4_filename_prefix + "-b_clnk" + ".npy"
    )
    mono_n_25_k_4_b_clnk_filename = (
        mono_n_25_k_4_filename_prefix + "-b_clnk" + ".npy"
    )
    mono_n_100_k_4_b_clnk_filename = (
        mono_n_100_k_4_filename_prefix + "-b_clnk" + ".npy"
    )

    mono_n_5_k_6_b_clnk_filename = (
        mono_n_5_k_6_filename_prefix + "-b_clnk" + ".npy"
    )
    mono_n_25_k_6_b_clnk_filename = (
        mono_n_25_k_6_filename_prefix + "-b_clnk" + ".npy"
    )
    mono_n_100_k_6_b_clnk_filename = (
        mono_n_100_k_6_filename_prefix + "-b_clnk" + ".npy"
    )

    mono_n_5_k_3_b_clnk = np.load(mono_n_5_k_3_b_clnk_filename)
    mono_n_25_k_3_b_clnk = np.load(mono_n_25_k_3_b_clnk_filename)
    mono_n_100_k_3_b_clnk = np.load(mono_n_100_k_3_b_clnk_filename)

    mono_n_5_k_4_b_clnk = np.load(mono_n_5_k_4_b_clnk_filename)
    mono_n_25_k_4_b_clnk = np.load(mono_n_25_k_4_b_clnk_filename)
    mono_n_100_k_4_b_clnk = np.load(mono_n_100_k_4_b_clnk_filename)

    mono_n_5_k_6_b_clnk = np.load(mono_n_5_k_6_b_clnk_filename)
    mono_n_25_k_6_b_clnk = np.load(mono_n_25_k_6_b_clnk_filename)
    mono_n_100_k_6_b_clnk = np.load(mono_n_100_k_6_b_clnk_filename)

    mono_n_5_k_3_b_clnk_geo_mean = geo_mean_func(mono_n_5_k_3_b_clnk)
    mono_n_25_k_3_b_clnk_geo_mean = geo_mean_func(mono_n_25_k_3_b_clnk)
    mono_n_100_k_3_b_clnk_geo_mean = geo_mean_func(mono_n_100_k_3_b_clnk)
    assert mono_n_5_k_3_b_clnk_geo_mean == mono_n_25_k_3_b_clnk_geo_mean == mono_n_100_k_3_b_clnk_geo_mean == 1.

    mono_n_5_k_4_b_clnk_geo_mean = geo_mean_func(mono_n_5_k_4_b_clnk)
    mono_n_25_k_4_b_clnk_geo_mean = geo_mean_func(mono_n_25_k_4_b_clnk)
    mono_n_100_k_4_b_clnk_geo_mean = geo_mean_func(mono_n_100_k_4_b_clnk)
    assert mono_n_5_k_4_b_clnk_geo_mean == mono_n_25_k_4_b_clnk_geo_mean == mono_n_100_k_4_b_clnk_geo_mean == 1.

    mono_n_5_k_6_b_clnk_geo_mean = geo_mean_func(mono_n_5_k_6_b_clnk)
    mono_n_25_k_6_b_clnk_geo_mean = geo_mean_func(mono_n_25_k_6_b_clnk)
    mono_n_100_k_6_b_clnk_geo_mean = geo_mean_func(mono_n_100_k_6_b_clnk)
    assert mono_n_5_k_6_b_clnk_geo_mean == mono_n_25_k_6_b_clnk_geo_mean == mono_n_100_k_6_b_clnk_geo_mean == 1.

    mono_n_5_k_3_V_clnk_filename = (
        mono_n_5_k_3_filename_prefix + "-V_clnk" + ".npy"
    )
    mono_n_25_k_3_V_clnk_filename = (
        mono_n_25_k_3_filename_prefix + "-V_clnk" + ".npy"
    )
    mono_n_100_k_3_V_clnk_filename = (
        mono_n_100_k_3_filename_prefix + "-V_clnk" + ".npy"
    )

    mono_n_5_k_4_V_clnk_filename = (
        mono_n_5_k_4_filename_prefix + "-V_clnk" + ".npy"
    )
    mono_n_25_k_4_V_clnk_filename = (
        mono_n_25_k_4_filename_prefix + "-V_clnk" + ".npy"
    )
    mono_n_100_k_4_V_clnk_filename = (
        mono_n_100_k_4_filename_prefix + "-V_clnk" + ".npy"
    )

    mono_n_5_k_6_V_clnk_filename = (
        mono_n_5_k_6_filename_prefix + "-V_clnk" + ".npy"
    )
    mono_n_25_k_6_V_clnk_filename = (
        mono_n_25_k_6_filename_prefix + "-V_clnk" + ".npy"
    )
    mono_n_100_k_6_V_clnk_filename = (
        mono_n_100_k_6_filename_prefix + "-V_clnk" + ".npy"
    )

    mono_n_5_k_3_V_clnk = np.load(mono_n_5_k_3_V_clnk_filename).item()
    mono_n_25_k_3_V_clnk = np.load(mono_n_25_k_3_V_clnk_filename).item()
    mono_n_100_k_3_V_clnk = np.load(mono_n_100_k_3_V_clnk_filename).item()

    mono_n_5_k_4_V_clnk = np.load(mono_n_5_k_4_V_clnk_filename).item()
    mono_n_25_k_4_V_clnk = np.load(mono_n_25_k_4_V_clnk_filename).item()
    mono_n_100_k_4_V_clnk = np.load(mono_n_100_k_4_V_clnk_filename).item()

    mono_n_5_k_6_V_clnk = np.load(mono_n_5_k_6_V_clnk_filename).item()
    mono_n_25_k_6_V_clnk = np.load(mono_n_25_k_6_V_clnk_filename).item()
    mono_n_100_k_6_V_clnk = np.load(mono_n_100_k_6_V_clnk_filename).item()

    mono_n_5_k_3_lmbda_filename = (
        mono_n_5_k_3_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_5_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_3_filename_prefix
        + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_3_filename_prefix
        + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_3_filename_prefix
        + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_3_filename_prefix
        + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_3_filename_prefix
        + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
    )

    mono_n_5_k_3_lmbda = np.load(mono_n_5_k_3_lmbda_filename)
    mono_n_5_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_5_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

    mono_n_25_k_3_lmbda_filename = (
        mono_n_25_k_3_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_25_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_3_filename_prefix
        + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_3_filename_prefix
        + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_3_filename_prefix
        + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_3_filename_prefix
        + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_3_filename_prefix
        + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
    )

    mono_n_25_k_3_lmbda = np.load(mono_n_25_k_3_lmbda_filename)
    mono_n_25_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

    mono_n_100_k_3_lmbda_filename = (
        mono_n_100_k_3_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_100_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_3_filename_prefix
        + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_3_filename_prefix
        + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_3_filename_prefix
        + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_3_filename_prefix
        + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_3_filename_prefix
        + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
    )

    mono_n_100_k_3_lmbda = np.load(mono_n_100_k_3_lmbda_filename)
    mono_n_100_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_100_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

    mono_n_5_k_4_lmbda_filename = (
        mono_n_5_k_4_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_5_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_4_filename_prefix
        + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_4_filename_prefix
        + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_4_filename_prefix
        + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_4_filename_prefix
        + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_4_filename_prefix
        + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
    )

    mono_n_5_k_4_lmbda = np.load(mono_n_5_k_4_lmbda_filename)
    mono_n_5_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_5_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

    mono_n_25_k_4_lmbda_filename = (
        mono_n_25_k_4_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_25_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_4_filename_prefix
        + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_4_filename_prefix
        + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_4_filename_prefix
        + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_4_filename_prefix
        + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_4_filename_prefix
        + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
    )

    mono_n_25_k_4_lmbda = np.load(mono_n_25_k_4_lmbda_filename)
    mono_n_25_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

    mono_n_100_k_4_lmbda_filename = (
        mono_n_100_k_4_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_100_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_4_filename_prefix
        + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_4_filename_prefix
        + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_4_filename_prefix
        + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_4_filename_prefix
        + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_4_filename_prefix
        + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
    )

    mono_n_100_k_4_lmbda = np.load(mono_n_100_k_4_lmbda_filename)
    mono_n_100_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_100_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

    mono_n_5_k_6_lmbda_filename = (
        mono_n_5_k_6_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_5_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_6_filename_prefix
        + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_6_filename_prefix
        + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_6_filename_prefix
        + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_6_filename_prefix
        + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_5_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_5_k_6_filename_prefix
        + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
    )

    mono_n_5_k_6_lmbda = np.load(mono_n_5_k_6_lmbda_filename)
    mono_n_5_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_5_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
    mono_n_5_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_5_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

    mono_n_25_k_6_lmbda_filename = (
        mono_n_25_k_6_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_25_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_6_filename_prefix
        + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_6_filename_prefix
        + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_6_filename_prefix
        + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_6_filename_prefix
        + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_25_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_25_k_6_filename_prefix
        + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
    )

    mono_n_25_k_6_lmbda = np.load(mono_n_25_k_6_lmbda_filename)
    mono_n_25_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_25_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
    mono_n_25_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_25_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

    mono_n_100_k_6_lmbda_filename = (
        mono_n_100_k_6_filename_prefix + "-lmbda" + ".npy"
    )
    mono_n_100_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_6_filename_prefix
        + "-W_clnk_chns_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_6_filename_prefix
        + "-W_clnk_y_flucts_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_6_filename_prefix
        + "-y_clnk_norm_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_6_filename_prefix
        + "-nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda" + ".npy"
    )
    mono_n_100_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename = (
        mono_n_100_k_6_filename_prefix
        + "-eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda" + ".npy"
    )

    mono_n_100_k_6_lmbda = np.load(mono_n_100_k_6_lmbda_filename)
    mono_n_100_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda = np.load(
        mono_n_100_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda_filename)
    mono_n_100_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda = np.transpose(
        np.load(
            mono_n_100_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_filename))

    print("mono_n_5_k_3_lmbda_end = {:.2f}".format(mono_n_5_k_3_lmbda[-1]))
    print("mono_n_25_k_3_lmbda_end = {:.2f}".format(mono_n_25_k_3_lmbda[-1]))
    print("mono_n_100_k_3_lmbda_end = {:.2f}".format(mono_n_100_k_3_lmbda[-1]))
    
    mono_n_5_k_3_lmbda_rescld = (
        (mono_n_5_k_3_lmbda-mono_n_5_k_3_lmbda[0])
        / (mono_n_5_k_3_lmbda[-1]-mono_n_5_k_3_lmbda[0])
    )
    mono_n_25_k_3_lmbda_rescld = (
        (mono_n_25_k_3_lmbda-mono_n_25_k_3_lmbda[0])
        / (mono_n_25_k_3_lmbda[-1]-mono_n_25_k_3_lmbda[0])
    )
    mono_n_100_k_3_lmbda_rescld = (
        (mono_n_100_k_3_lmbda-mono_n_100_k_3_lmbda[0])
        / (mono_n_100_k_3_lmbda[-1]-mono_n_100_k_3_lmbda[0])
    )
    
    print("\n")
    print("mono_n_5_k_4_lmbda_end = {:.2f}".format(mono_n_5_k_4_lmbda[-1]))
    print("mono_n_25_k_4_lmbda_end = {:.2f}".format(mono_n_25_k_4_lmbda[-1]))
    print("mono_n_100_k_4_lmbda_end = {:.2f}".format(mono_n_100_k_4_lmbda[-1]))
    mono_n_5_k_4_lmbda_rescld = (
        (mono_n_5_k_4_lmbda-mono_n_5_k_4_lmbda[0])
        / (mono_n_5_k_4_lmbda[-1]-mono_n_5_k_4_lmbda[0])
    )
    mono_n_25_k_4_lmbda_rescld = (
        (mono_n_25_k_4_lmbda-mono_n_25_k_4_lmbda[0])
        / (mono_n_25_k_4_lmbda[-1]-mono_n_25_k_4_lmbda[0])
    )
    mono_n_100_k_4_lmbda_rescld = (
        (mono_n_100_k_4_lmbda-mono_n_100_k_4_lmbda[0])
        / (mono_n_100_k_4_lmbda[-1]-mono_n_100_k_4_lmbda[0])
    )

    print("\n")
    print("mono_n_5_k_6_lmbda_end = {:.2f}".format(mono_n_5_k_6_lmbda[-1]))
    print("mono_n_25_k_6_lmbda_end = {:.2f}".format(mono_n_25_k_6_lmbda[-1]))
    print("mono_n_100_k_6_lmbda_end = {:.2f}".format(mono_n_100_k_6_lmbda[-1]))
    mono_n_5_k_6_lmbda_rescld = (
        (mono_n_5_k_6_lmbda-mono_n_5_k_6_lmbda[0])
        / (mono_n_5_k_6_lmbda[-1]-mono_n_5_k_6_lmbda[0])
    )
    mono_n_25_k_6_lmbda_rescld = (
        (mono_n_25_k_6_lmbda-mono_n_25_k_6_lmbda[0])
        / (mono_n_25_k_6_lmbda[-1]-mono_n_25_k_6_lmbda[0])
    )
    mono_n_100_k_6_lmbda_rescld = (
        (mono_n_100_k_6_lmbda-mono_n_100_k_6_lmbda[0])
        / (mono_n_100_k_6_lmbda[-1]-mono_n_100_k_6_lmbda[0])
    )

    mono_n_5_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_25_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_100_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_3_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )

    mono_n_5_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_25_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_100_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_4_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )

    mono_n_5_k_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_25_k_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_100_k_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_6_W_clnk_chns_frame_avrg_so3_quad_lmbda[0]
    )

    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_3_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )

    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_4_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )

    mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_5_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_25_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )
    mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda
        - mono_n_100_k_6_W_clnk_y_flucts_frame_avrg_so3_quad_lmbda[0]
    )

    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_3_lmbda_rescld,
            mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_3_lmbda_rescld,
            mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_3_lmbda_rescld,
            mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_4_lmbda_rescld,
            mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_4_lmbda_rescld,
            mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_4_lmbda_rescld,
            mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_6_lmbda_rescld,
            mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_6_lmbda_rescld,
            mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_6_lmbda_rescld,
            mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_5_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_25_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_100_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )

    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_5_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_25_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_100_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )

    mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_5_k_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_25_k_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )
    mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:]
        / (mono_n_100_k_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda[1:]+mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda[1:])
    )

    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_3_lmbda_rescld[1:],
            mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_3_lmbda_rescld[1:],
            mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_3_lmbda_rescld[1:],
            mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_4_lmbda_rescld[1:],
            mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_4_lmbda_rescld[1:],
            mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_4_lmbda_rescld[1:],
            mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_6_lmbda_rescld[1:],
            mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_6_lmbda_rescld[1:],
            mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_6_lmbda_rescld[1:],
            mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_5_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_5_k_3_b_clnk_geo_mean
    )
    mono_n_25_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_3_b_clnk_geo_mean
    )
    mono_n_100_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_3_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_100_k_3_b_clnk_geo_mean
    )

    mono_n_5_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_5_k_4_b_clnk_geo_mean
    )
    mono_n_25_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_4_b_clnk_geo_mean
    )
    mono_n_100_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_4_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_100_k_4_b_clnk_geo_mean
    )

    mono_n_5_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_5_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_5_k_6_b_clnk_geo_mean
    )
    mono_n_25_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_25_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_6_b_clnk_geo_mean
    )
    mono_n_100_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda = (
        mono_n_100_k_6_y_clnk_norm_frame_avrg_so3_quad_lmbda
        / mono_n_100_k_6_b_clnk_geo_mean
    )

    mono_n_5_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_3_lmbda_rescld,
            mono_n_5_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_3_lmbda_rescld,
            mono_n_25_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_100_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_3_lmbda_rescld,
            mono_n_100_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_5_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_4_lmbda_rescld,
            mono_n_5_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_4_lmbda_rescld,
            mono_n_25_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_100_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_4_lmbda_rescld,
            mono_n_100_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_5_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_5_k_6_lmbda_rescld,
            mono_n_5_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_25_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_25_k_6_lmbda_rescld,
            mono_n_25_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )
    mono_n_100_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss = (
        make_smoothing_spline(
            mono_n_100_k_6_lmbda_rescld,
            mono_n_100_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda,
            lam=lam)
    )

    mono_n_5_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_5_k_3_b_clnk_geo_mean)**3
        * mono_n_5_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_5_k_3_V_clnk
    )
    mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_25_k_3_b_clnk_geo_mean)**3
        * mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_3_V_clnk
    )
    mono_n_100_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_100_k_3_b_clnk_geo_mean)**3
        * mono_n_100_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_100_k_3_V_clnk
    )

    mono_n_5_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_5_k_4_b_clnk_geo_mean)**3
        * mono_n_5_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_5_k_4_V_clnk
    )
    mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_25_k_4_b_clnk_geo_mean)**3
        * mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_4_V_clnk
    )
    mono_n_100_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_100_k_4_b_clnk_geo_mean)**3
        * mono_n_100_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_100_k_4_V_clnk
    )

    mono_n_5_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_5_k_6_b_clnk_geo_mean)**3
        * mono_n_5_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_5_k_6_V_clnk
    )
    mono_n_25_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_25_k_6_b_clnk_geo_mean)**3
        * mono_n_25_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_25_k_6_V_clnk
    )
    mono_n_100_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda = (
        (np.sqrt(2*np.pi)*mono_n_100_k_6_b_clnk_geo_mean)**3
        * mono_n_100_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda
        / mono_n_100_k_6_V_clnk
    )
    
    mono_n_5_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_5_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    mono_n_100_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_100_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    for kappa_indx in range(3):
        mono_n_5_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_5_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        mono_n_100_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_100_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )

    mono_n_5_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_5_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    mono_n_100_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_100_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    for kappa_indx in range(3):
        mono_n_5_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_5_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        mono_n_100_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_100_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )

    mono_n_5_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_5_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    mono_n_25_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_25_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    mono_n_100_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm = (
        np.empty_like(
            mono_n_100_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda)
    )
    for kappa_indx in range(3):
        mono_n_5_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_5_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        mono_n_25_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_25_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )
        mono_n_100_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx] = (
            smooth_monotonic(
                mono_n_100_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda[kappa_indx],
                window=window, iterations=iterations)
        )

    fig_2a_mono_n_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename = (
        filepath + "fig_2a_mono_n_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_4_lmbda_rescld,
        mono_n_5_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:orange")
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld,
        mono_n_25_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:blue")
    ax.semilogy(
        mono_n_100_k_4_lmbda_rescld,
        mono_n_100_k_4_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:green")
    ax.semilogy(
        mono_n_5_k_4_lmbda_rescld,
        mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_4_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld,
        mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_4_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_4_lmbda_rescld,
        mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_4_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.e-6, 700.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-6, 1.e-4, 1.e-2, 1.e0, 1.e2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-6}~$", "$10^{-4}~$", "$10^{-2}~$", "$10^0~$", "$10^2~$"])
    # ax.set_xlabel("$\\left[\\lambda - 1\\right] / \\left[\\lambda_{\\text{max}} - 1\\right]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{ch}}\\rceil\\rceil / k_B T~(-~\\cdot),~\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / k_B T~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_2a_mono_n_k_4_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename)
    plt.close()

    fig_2b_mono_n_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename = (
        filepath + "fig_2b_mono_n_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_4_lmbda_rescld[1:],
        mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_4_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld[1:],
        mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_4_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_4_lmbda_rescld[1:],
        mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_4_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    ax.semilogy(1., 0.113, linewidth=linewidth, marker="*", color="tab:orange")
    ax.semilogy(1., 0.019, linewidth=linewidth, marker="*", color="tab:blue")
    ax.semilogy(1., 0.01, linewidth=linewidth, marker="v", color="tab:green")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.001, 0.2])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-3, 1.e-2, 1.e-1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_2b_mono_n_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename)
    plt.close()

    fig_2c_mono_n_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename = (
        filepath + "fig_2c_mono_n_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_4_lmbda_rescld,
        mono_n_5_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld,
        mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_4_lmbda_rescld,
        mono_n_100_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.05, 50.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-1, 1.e0, 1.e1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-1}~$", "$10^0~$", "$10^1~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor V_{\\text{fl}} \\rceil\\rceil / \\leftparen \\sqrt{2 \\pi} b\\rightparen^3$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_2c_mono_n_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename)
    plt.close()

    fig_2d_mono_n_k_4_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename = (
        filepath + "fig_2d_mono_n_k_4_eigvals_nrmlzd_clnk_eff_stiff_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                mono_n_5_k_4_lmbda_rescld,
                mono_n_5_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:orange", label="$n=5$")
        else:
            ax.semilogy(
                mono_n_5_k_4_lmbda_rescld,
                mono_n_5_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:orange")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                mono_n_25_k_4_lmbda_rescld,
                mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue", label="$n=25$")
        else:
            ax.semilogy(
                mono_n_25_k_4_lmbda_rescld,
                mono_n_25_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                mono_n_100_k_4_lmbda_rescld,
                mono_n_100_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green", label="$n=100$")
        else:
            ax.semilogy(
                mono_n_100_k_4_lmbda_rescld,
                mono_n_100_k_4_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([0.03, 40.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-1, 1.e0, 1.e1, 1.e2, 1.e3])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-1}~$", "$10^0~$", "$10^1~$", "$10^2~$", "$10^3~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\kappa_1 \\rceil\\rceil~(--),~\\lfloor\\lfloor \\kappa_2 \\rceil\\rceil~(\\cdot\\cdot),~\\lfloor\\lfloor \\kappa_3 \\rceil\\rceil~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_2d_mono_n_k_4_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename)
    plt.close()

    fig_2e_mono_n_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename = (
        filepath + "fig_2e_mono_n_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_4_lmbda_rescld,
        mono_n_5_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld,
        mono_n_25_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_4_lmbda_rescld,
        mono_n_100_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([20.0, 90.0])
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
    fig.savefig(fig_2e_mono_n_k_4_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename)
    plt.close()

    fig_2f_mono_n_k_4_nrmlzd_y_clnk_norm_plot_fig_filename = (
        filepath + "fig_2f_mono_n_k_4_nrmlzd_y_clnk_norm_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_4_lmbda_rescld,
        mono_n_5_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_4_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_4_lmbda_rescld,
        mono_n_25_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_4_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_4_lmbda_rescld,
        mono_n_100_k_4_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_4_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.e-4, 10.5])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.e0, 1.e1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-4}~$", "$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$", "$10^0~$", "$10^1~$"])
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor |\\mathbf{y}_{\\mathbf{Q}_0}^{\\star}| \\rceil\\rceil/b$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_2f_mono_n_k_4_nrmlzd_y_clnk_norm_plot_fig_filename)
    plt.close()

    fig_app1a_mono_n_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename = (
        filepath + "fig_app1a_mono_n_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_3_lmbda_rescld,
        mono_n_5_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:orange")
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld,
        mono_n_25_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:blue")
    ax.semilogy(
        mono_n_100_k_3_lmbda_rescld,
        mono_n_100_k_3_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:green")
    ax.semilogy(
        mono_n_5_k_3_lmbda_rescld,
        mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_3_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld,
        mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_3_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_3_lmbda_rescld,
        mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_3_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.e-6, 700.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-6, 1.e-4, 1.e-2, 1.e0, 1.e2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-6}~$", "$10^{-4}~$", "$10^{-2}~$", "$10^0~$", "$10^2~$"])
    # ax.set_xlabel("$\\left[\\lambda - 1\\right] / \\left[\\lambda_{\\text{max}} - 1\\right]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{ch}}\\rceil\\rceil / k_B T~(-~\\cdot),~\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / k_B T~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app1a_mono_n_k_3_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename)
    plt.close()

    fig_app1b_mono_n_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename = (
        filepath + "fig_app1b_mono_n_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_3_lmbda_rescld[1:],
        mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_3_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld[1:],
        mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_3_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_3_lmbda_rescld[1:],
        mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_3_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.001, 0.2])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-3, 1.e-2, 1.e-1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app1b_mono_n_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename)
    plt.close()

    fig_app1c_mono_n_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename = (
        filepath + "fig_app1c_mono_n_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_3_lmbda_rescld,
        mono_n_5_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld,
        mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_3_lmbda_rescld,
        mono_n_100_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.05, 50.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-1, 1.e0, 1.e1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-1}~$", "$10^0~$", "$10^1~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor V_{\\text{fl}} \\rceil\\rceil / \\leftparen \\sqrt{2 \\pi} b\\rightparen^3$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app1c_mono_n_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename)
    plt.close()

    fig_app1d_mono_n_k_3_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename = (
        filepath + "fig_app1d_mono_n_k_3_eigvals_nrmlzd_clnk_eff_stiff_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                mono_n_5_k_3_lmbda_rescld,
                mono_n_5_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:orange", label="$n=5$")
        else:
            ax.semilogy(
                mono_n_5_k_3_lmbda_rescld,
                mono_n_5_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:orange")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                mono_n_25_k_3_lmbda_rescld,
                mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue", label="$n=25$")
        else:
            ax.semilogy(
                mono_n_25_k_3_lmbda_rescld,
                mono_n_25_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                mono_n_100_k_3_lmbda_rescld,
                mono_n_100_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green", label="$n=100$")
        else:
            ax.semilogy(
                mono_n_100_k_3_lmbda_rescld,
                mono_n_100_k_3_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([0.03, 40.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-1, 1.e0, 1.e1, 1.e2, 1.e3])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-1}~$", "$10^0~$", "$10^1~$", "$10^2~$", "$10^3~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\kappa_1 \\rceil\\rceil~(--),~\\lfloor\\lfloor \\kappa_2 \\rceil\\rceil~(\\cdot\\cdot),~\\lfloor\\lfloor \\kappa_3 \\rceil\\rceil~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app1d_mono_n_k_3_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename)
    plt.close()

    fig_app1e_mono_n_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename = (
        filepath + "fig_app1e_mono_n_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_3_lmbda_rescld,
        mono_n_5_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld,
        mono_n_25_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_3_lmbda_rescld,
        mono_n_100_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([20.0, 90.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-1, 2.e-1, 3.e-1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-1}~$", "$2\\times 10^{-1}~$", "$3\\times 10^{-1}~$"])
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor V_{\\text{fl}} \\rceil\\rceil / V_c$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app1e_mono_n_k_3_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename)
    plt.close()

    fig_app1f_mono_n_k_3_nrmlzd_y_clnk_norm_plot_fig_filename = (
        filepath + "fig_app1f_mono_n_k_3_nrmlzd_y_clnk_norm_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_3_lmbda_rescld,
        mono_n_5_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_3_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_3_lmbda_rescld,
        mono_n_25_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_3_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_3_lmbda_rescld,
        mono_n_100_k_3_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_3_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.e-4, 10.5])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.e0, 1.e1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-4}~$", "$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$", "$10^0~$", "$10^1~$"])
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor |\\mathbf{y}_{\\mathbf{Q}_0}^{\\star}| \\rceil\\rceil/b$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app1f_mono_n_k_3_nrmlzd_y_clnk_norm_plot_fig_filename)
    plt.close()

    fig_app2a_mono_n_k_6_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename = (
        filepath + "fig_app2a_mono_n_k_6_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_6_lmbda_rescld,
        mono_n_5_k_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:orange")
    ax.semilogy(
        mono_n_25_k_6_lmbda_rescld,
        mono_n_25_k_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:blue")
    ax.semilogy(
        mono_n_100_k_6_lmbda_rescld,
        mono_n_100_k_6_Delta_W_clnk_chns_dfrmtn_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-.", color="tab:green")
    ax.semilogy(
        mono_n_5_k_6_lmbda_rescld,
        mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_6_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_6_lmbda_rescld,
        mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_6_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_6_lmbda_rescld,
        mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_6_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.e-6, 700.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-6, 1.e-4, 1.e-2, 1.e0, 1.e2])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-6}~$", "$10^{-4}~$", "$10^{-2}~$", "$10^0~$", "$10^2~$"])
    # ax.set_xlabel("$\\left[\\lambda - 1\\right] / \\left[\\lambda_{\\text{max}} - 1\\right]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{ch}}\\rceil\\rceil / k_B T~(-~\\cdot),~\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / k_B T~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app2a_mono_n_k_6_Delta_W_clnk_chns_Delta_W_clnk_y_flucts_dfrmtn_plot_fig_filename)
    plt.close()

    fig_app2b_mono_n_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename = (
        filepath + "fig_app2b_mono_n_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_6_lmbda_rescld[1:],
        mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_6_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_6_lmbda_rescld[1:],
        mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_6_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_6_lmbda_rescld[1:],
        mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_6_lmbda_rescld[1:]),
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.001, 0.2])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-3, 1.e-2, 1.e-1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-3}~$", "$10^{-2}~$", "$10^{-1}~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app2b_mono_n_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_plot_fig_filename)
    plt.close()

    fig_app2c_mono_n_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename = (
        filepath + "fig_app2c_mono_n_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_6_lmbda_rescld,
        mono_n_5_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_6_lmbda_rescld,
        mono_n_25_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_6_lmbda_rescld,
        mono_n_100_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.05, 50.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-1, 1.e0, 1.e1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-1}~$", "$10^0~$", "$10^1~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor V_{\\text{fl}} \\rceil\\rceil / \\leftparen \\sqrt{2 \\pi} b\\rightparen^3$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app2c_mono_n_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_plot_fig_filename)
    plt.close()

    fig_app2d_mono_n_k_6_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename = (
        filepath + "fig_app2d_mono_n_k_6_eigvals_nrmlzd_clnk_eff_stiff_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                mono_n_5_k_6_lmbda_rescld,
                mono_n_5_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:orange", label="$n=5$")
        else:
            ax.semilogy(
                mono_n_5_k_6_lmbda_rescld,
                mono_n_5_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:orange")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                mono_n_25_k_6_lmbda_rescld,
                mono_n_25_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue", label="$n=25$")
        else:
            ax.semilogy(
                mono_n_25_k_6_lmbda_rescld,
                mono_n_25_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:blue")
    for kappa_indx in range(3):
        if kappa_linestyle[kappa_indx] == "-":
            ax.semilogy(
                mono_n_100_k_6_lmbda_rescld,
                mono_n_100_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green", label="$n=100$")
        else:
            ax.semilogy(
                mono_n_100_k_6_lmbda_rescld,
                mono_n_100_k_6_eigvals_nrmlzd_clnk_eff_stiff_frame_avrg_so3_quad_lmbda_rescld_sm[kappa_indx],
                linewidth=linewidth, linestyle=kappa_linestyle[kappa_indx],
                color="tab:green")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([0.03, 40.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-1, 1.e0, 1.e1, 1.e2, 1.e3, 1.e4])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-1}~$", "$10^0~$", "$10^1~$", "$10^2~$", "$10^3~$", "$10^4~$"])
    # ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\kappa_1 \\rceil\\rceil~(--),~\\lfloor\\lfloor \\kappa_2 \\rceil\\rceil~(\\cdot\\cdot),~\\lfloor\\lfloor \\kappa_3 \\rceil\\rceil~(-)$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app2d_mono_n_k_6_eigvals_nrmlzd_clnk_eff_stiff_plot_fig_filename)
    plt.close()

    fig_app2e_mono_n_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename = (
        filepath + "fig_app2e_mono_n_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_6_lmbda_rescld,
        mono_n_5_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_6_lmbda_rescld,
        mono_n_25_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_6_lmbda_rescld,
        mono_n_100_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_prop_frame_avrg_so3_quad_lmbda,
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    # ax.set_ylim([20.0, 90.0])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([4.e-2, 6.e-2, 1.e-1])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$4\\times 10^{-2}~$", "$6\\times 10^{-2}~$", "$10^{-1}~$"])
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor V_{\\text{fl}} \\rceil\\rceil / V_c$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app2e_mono_n_k_6_nrmlzd_accssbl_clnk_y_flucts_vol_prop_plot_fig_filename)
    plt.close()

    fig_app2f_mono_n_k_6_nrmlzd_y_clnk_norm_plot_fig_filename = (
        filepath + "fig_app2f_mono_n_k_6_nrmlzd_y_clnk_norm_plot" + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.semilogy(
        mono_n_5_k_6_lmbda_rescld,
        mono_n_5_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_5_k_6_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:orange", label="$n=5$")
    ax.semilogy(
        mono_n_25_k_6_lmbda_rescld,
        mono_n_25_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_25_k_6_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:blue", label="$n=25$")
    ax.semilogy(
        mono_n_100_k_6_lmbda_rescld,
        mono_n_100_k_6_nrmlzd_y_clnk_norm_frame_avrg_so3_quad_lmbda_rescld_ss(mono_n_100_k_6_lmbda_rescld),
        linewidth=linewidth, linestyle="-", color="tab:green", label="$n=100$")
    # ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([1.e-8, 1.e-6])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([1.e-8, 1.e-7, 1.e-6])
    ax.set_xticklabels(["$~0$", "$0.2$", "$0.4$", "$0.6$", "$0.8$", "$1$"])
    ax.set_yticklabels(["$10^{-8}~$", "$10^{-7}~$", "$10^{-6}~$"])
    ax.set_xlabel("$[\\lambda - 1] / [\\lambda_{\\text{max}} - 1]$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor |\\mathbf{y}_{\\mathbf{Q}_0}^{\\star}| \\rceil\\rceil/b$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_app2f_mono_n_k_6_nrmlzd_y_clnk_norm_plot_fig_filename)
    plt.close()

if __name__ == "__main__":
    import time
    
    start_time = time.perf_counter()
    main()
    end_time = time.perf_counter()

    execution_time = end_time - start_time
    print(f"Monodisperse Morovati-Dargazany polymer network cross-link RVE deformation plotting analysis took {execution_time} seconds to run")