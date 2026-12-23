# Add current path to system path for direct execution
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

# Import modules
import hydra
from omegaconf import DictConfig
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import matplotlib as mpl
mpl.rcParams["mathtext.fontset"] = "cm"
from src.file_io.file_io import (
    filename_str,
    filepath_str
)

@hydra.main(
        version_base=None,
        config_path="../configs/clnk_flucts",
        config_name="config")
def main(cfg: DictConfig) -> None:
    kappa_linestyle = ["--", ":", "-"]
    mono_n_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_linestyle = kappa_linestyle[::-1]
    dark_cividis_color = mpl.colormaps["cividis"](0.0)
    linewidth = 1.

    filepath = filepath_str("clnk_flucts")

    mono_n_5_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_0"
    )
    mono_n_8_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_1"
    )
    mono_n_12_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_2"
    )
    mono_n_17_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_3"
    )
    mono_n_25_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_4"
    )
    mono_n_36_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_5"
    )
    mono_n_50_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_6"
    )
    mono_n_71_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_7"
    )
    mono_n_100_k_3_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_8"
    )

    mono_n_5_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_9"
    )
    mono_n_8_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_10"
    )
    mono_n_12_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_11"
    )
    mono_n_17_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_12"
    )
    mono_n_25_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_13"
    )
    mono_n_36_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_14"
    )
    mono_n_50_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_15"
    )
    mono_n_71_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_16"
    )
    mono_n_100_k_4_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_17"
    )

    mono_n_5_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_18"
    )
    mono_n_8_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_19"
    )
    mono_n_12_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_20"
    )
    mono_n_17_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_21"
    )
    mono_n_25_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_22"
    )
    mono_n_36_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_23"
    )
    mono_n_50_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_24"
    )
    mono_n_71_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_25"
    )
    mono_n_100_k_6_filename_prefix = (
        filename_str(cfg.label.workdir, "20261202", "A", 0)
        + f"-clnk_indx_26"
    )

    mono_n_5_k_3_n_clnk_filename = (
        mono_n_5_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_8_k_3_n_clnk_filename = (
        mono_n_8_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_12_k_3_n_clnk_filename = (
        mono_n_12_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_17_k_3_n_clnk_filename = (
        mono_n_17_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_25_k_3_n_clnk_filename = (
        mono_n_25_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_36_k_3_n_clnk_filename = (
        mono_n_36_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_50_k_3_n_clnk_filename = (
        mono_n_50_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_71_k_3_n_clnk_filename = (
        mono_n_71_k_3_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_100_k_3_n_clnk_filename = (
        mono_n_100_k_3_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_5_k_4_n_clnk_filename = (
        mono_n_5_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_8_k_4_n_clnk_filename = (
        mono_n_8_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_12_k_4_n_clnk_filename = (
        mono_n_12_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_17_k_4_n_clnk_filename = (
        mono_n_17_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_25_k_4_n_clnk_filename = (
        mono_n_25_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_36_k_4_n_clnk_filename = (
        mono_n_36_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_50_k_4_n_clnk_filename = (
        mono_n_50_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_71_k_4_n_clnk_filename = (
        mono_n_71_k_4_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_100_k_4_n_clnk_filename = (
        mono_n_100_k_4_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_5_k_6_n_clnk_filename = (
        mono_n_5_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_8_k_6_n_clnk_filename = (
        mono_n_8_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_12_k_6_n_clnk_filename = (
        mono_n_12_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_17_k_6_n_clnk_filename = (
        mono_n_17_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_25_k_6_n_clnk_filename = (
        mono_n_25_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_36_k_6_n_clnk_filename = (
        mono_n_36_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_50_k_6_n_clnk_filename = (
        mono_n_50_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_71_k_6_n_clnk_filename = (
        mono_n_71_k_6_filename_prefix + "-n_clnk" + ".npy"
    )
    mono_n_100_k_6_n_clnk_filename = (
        mono_n_100_k_6_filename_prefix + "-n_clnk" + ".npy"
    )

    mono_n_5_k_3_n_clnk = np.load(mono_n_5_k_3_n_clnk_filename)
    mono_n_8_k_3_n_clnk = np.load(mono_n_8_k_3_n_clnk_filename)
    mono_n_12_k_3_n_clnk = np.load(mono_n_12_k_3_n_clnk_filename)
    mono_n_17_k_3_n_clnk = np.load(mono_n_17_k_3_n_clnk_filename)
    mono_n_25_k_3_n_clnk = np.load(mono_n_25_k_3_n_clnk_filename)
    mono_n_36_k_3_n_clnk = np.load(mono_n_36_k_3_n_clnk_filename)
    mono_n_50_k_3_n_clnk = np.load(mono_n_50_k_3_n_clnk_filename)
    mono_n_71_k_3_n_clnk = np.load(mono_n_71_k_3_n_clnk_filename)
    mono_n_100_k_3_n_clnk = np.load(mono_n_100_k_3_n_clnk_filename)

    mono_n_5_k_4_n_clnk = np.load(mono_n_5_k_4_n_clnk_filename)
    mono_n_8_k_4_n_clnk = np.load(mono_n_8_k_4_n_clnk_filename)
    mono_n_12_k_4_n_clnk = np.load(mono_n_12_k_4_n_clnk_filename)
    mono_n_17_k_4_n_clnk = np.load(mono_n_17_k_4_n_clnk_filename)
    mono_n_25_k_4_n_clnk = np.load(mono_n_25_k_4_n_clnk_filename)
    mono_n_36_k_4_n_clnk = np.load(mono_n_36_k_4_n_clnk_filename)
    mono_n_50_k_4_n_clnk = np.load(mono_n_50_k_4_n_clnk_filename)
    mono_n_71_k_4_n_clnk = np.load(mono_n_71_k_4_n_clnk_filename)
    mono_n_100_k_4_n_clnk = np.load(mono_n_100_k_4_n_clnk_filename)

    mono_n_5_k_6_n_clnk = np.load(mono_n_5_k_6_n_clnk_filename)
    mono_n_8_k_6_n_clnk = np.load(mono_n_8_k_6_n_clnk_filename)
    mono_n_12_k_6_n_clnk = np.load(mono_n_12_k_6_n_clnk_filename)
    mono_n_17_k_6_n_clnk = np.load(mono_n_17_k_6_n_clnk_filename)
    mono_n_25_k_6_n_clnk = np.load(mono_n_25_k_6_n_clnk_filename)
    mono_n_36_k_6_n_clnk = np.load(mono_n_36_k_6_n_clnk_filename)
    mono_n_50_k_6_n_clnk = np.load(mono_n_50_k_6_n_clnk_filename)
    mono_n_71_k_6_n_clnk = np.load(mono_n_71_k_6_n_clnk_filename)
    mono_n_100_k_6_n_clnk = np.load(mono_n_100_k_6_n_clnk_filename)

    mono_n = np.asarray([5, 8, 12, 17, 25, 36, 50, 71, 100])

    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_5_k_3_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_8_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_8_k_3_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_12_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_12_k_3_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_17_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_17_k_3_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_25_k_3_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_36_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_36_k_3_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_50_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_50_k_3_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_71_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_71_k_3_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_100_k_3_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )

    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_5_k_4_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_8_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_8_k_4_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_12_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_12_k_4_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_17_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_17_k_4_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_25_k_4_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_36_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_36_k_4_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_50_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_50_k_4_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_71_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_71_k_4_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_100_k_4_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )

    mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_5_k_6_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_8_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_8_k_6_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_12_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_12_k_6_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_17_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_17_k_6_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_25_k_6_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_36_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_36_k_6_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_50_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_50_k_6_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_71_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_71_k_6_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )
    mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename = (
        mono_n_100_k_6_filename_prefix
        + "-Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad"
        + ".npy"
    )

    mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_8_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_8_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_12_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_12_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_17_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_17_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_36_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_36_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_50_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_50_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_71_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_71_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )

    mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_8_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_8_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_12_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_12_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_17_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_17_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_36_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_36_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_50_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_50_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_71_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_71_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )

    mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_8_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_8_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_12_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_12_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_17_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_17_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_36_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_36_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_50_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_50_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_71_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_71_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )
    mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = (
        np.load(mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_ext_lim_frame_avrg_so3_quad_filename).item()
        / 100.
    )

    mono_n_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = np.asarray(
        [
            mono_n_5_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_8_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_12_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_17_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_25_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_36_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_50_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_71_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_100_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad
        ])
    
    mono_n_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = np.asarray(
        [
            mono_n_5_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_8_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_12_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_17_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_25_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_36_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_50_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_71_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_100_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad
        ])

    mono_n_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad = np.asarray(
        [
            mono_n_5_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_8_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_12_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_17_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_25_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_36_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_50_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_71_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
            mono_n_100_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad
        ])    

    fig_3_mono_n_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_plot_fig_filename = (
        filepath
        + "fig_3_mono_n_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_plot"
        + ".pdf"
    )
    fig, ax = plt.subplots()
    ax.loglog(
        mono_n,
        mono_n_k_3_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
        linewidth=linewidth,
        linestyle=mono_n_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_linestyle[0],
        color=dark_cividis_color, label="$k=3$")
    ax.loglog(
        mono_n,
        mono_n_k_4_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
        linewidth=linewidth,
        linestyle=mono_n_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_linestyle[1],
        color=dark_cividis_color, label="$k=4$")
    ax.loglog(
        mono_n,
        mono_n_k_6_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_frame_avrg_so3_quad,
        linewidth=linewidth,
        linestyle=mono_n_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_linestyle[2],
        color=dark_cividis_color, label="$k=6$")
    x0, y0, k = 30., 0.03, 5. / 3.
    x1, y1 = x0 * k, y0 * (k ** -1)
    vertices = [(x0, y0), (x1, y0), (x1, y1)]
    triangle = Polygon(
        vertices, closed=True, facecolor="none", edgecolor="black", lw=1.2)
    ax.add_patch(triangle)
    ax.annotate(
        "$1$", xy=(np.sqrt(x0 * x1), y0), xytext=(0, 4),
        textcoords="offset points", ha="center", va="bottom", fontsize=12)
    ax.annotate(
        "$-1$", xy=(x1, np.sqrt(y0 * y1)), xytext=(5, 0),
        textcoords="offset points", ha="left", va="center", fontsize=12)
    ax.legend(fontsize=14, framealpha=1.0, loc="best")
    ax.set_xlim([4.0, 130.0])
    ax.set_ylim([0.003, 0.2])
    ax.tick_params(
        bottom=True, top=True, left=True, right=True, which="both",
        direction="in", labelsize=16)
    ax.set_xticks([1.e1, 1.e2])
    ax.set_yticks([1.e-2, 1.e-1])
    ax.set_xticklabels(["$10^1~$", "$10^2~$"])
    ax.set_yticklabels(["$10^{-2}~$", "$10^{-1}~$"])
    ax.set_xlabel("$n$", fontsize=16)
    ax.set_ylabel("$\\lfloor\\lfloor \\Delta W_{\\text{fl}}\\rceil\\rceil / \\lfloor\\lfloor \\Delta W_{\\text{ch}} + \\Delta W_{\\text{fl}}\\rceil\\rceil~\\text{@}~\\lambda_{\\text{max}}$", fontsize=16)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_3_mono_n_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim_plot_fig_filename)
    plt.close()
    ### lims and tick labels may need to be edited when the polydisperse results come back -- I want identical lims and tick labels between both plots

if __name__ == "__main__":
    import time
    
    start_time = time.perf_counter()
    main()
    end_time = time.perf_counter()

    execution_time = end_time - start_time
    print(f"Monodisperse and polydisperse Morovati-Dargazany polymer network cross-link RVE deformation plotting analysis took {execution_time} seconds to run")