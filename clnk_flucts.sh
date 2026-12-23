#!/bin/bash

# Exit immediately if a command fails
set -e

# Activate virtual environment
source bin/activate

cd clnk_flucts

# Run inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_uniaxial_tension_dfrmtn_multiprocess.py with proper configurations
cd ../configs/clnk_flucts
cat > config.yaml <<EOL
defaults:
  - topology: 20261201A
  - deformation: 20261201A
  - _self_
label:
  workdir: clnk_flucts
  date: !!str 20261201
  batch: A
  sample: 0
EOL
cd ../../clnk_flucts
python3 inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_uniaxial_tension_dfrmtn_multiprocess.py
##### Time benchmark: 29192 seconds

# Run inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_uniaxial_tension_ext_lim_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_multiprocess.py with proper configurations
cd ../configs/clnk_flucts
cat > config.yaml <<EOL
defaults:
  - topology: 20261202A
  - deformation: 20261202A
  - _self_
label:
  workdir: clnk_flucts
  date: !!str 20261202
  batch: A
  sample: 0
EOL
cd ../../clnk_flucts
python3 inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_uniaxial_tension_ext_lim_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_multiprocess.py
##### Time benchmark: 75023 seconds

# Run inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_uniaxial_tension_dfrmtn_multiprocess.py with proper configurations
cd ../configs/clnk_flucts
cat > config.yaml <<EOL
defaults:
  - topology: 20261203A
  - deformation: 20261203A
  - _self_
label:
  workdir: clnk_flucts
  date: !!str 20261203
  batch: A
  sample: 0
EOL
cd ../../clnk_flucts
python3 inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_uniaxial_tension_dfrmtn_multiprocess.py
##### Time benchmark: 24678 seconds

# Run inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_core_analysis_uniaxial_tension_dfrmtn_multiprocess.py with proper configurations
cd ../configs/clnk_flucts
cat > config.yaml <<EOL
defaults:
  - topology: 20261204A
  - deformation: 20261204A
  - _self_
label:
  workdir: clnk_flucts
  date: !!str 20261204
  batch: A
  sample: 0
EOL
cd ../../clnk_flucts
python3 inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_core_analysis_uniaxial_tension_dfrmtn_multiprocess.py
##### Time benchmark: 49579 seconds

# Run inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_uniaxial_tension_ext_lim_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_multiprocess.py with proper configurations
cd ../configs/clnk_flucts
cat > config.yaml <<EOL
defaults:
  - topology: 20261205A
  - deformation: 20261205A
  - _self_
label:
  workdir: clnk_flucts
  date: !!str 20261205
  batch: A
  sample: 0
EOL
cd ../../clnk_flucts
python3 inext_morovati_dargazany_fjc_clnk_rve_frame_avrg_uniaxial_tension_ext_lim_Delta_W_clnk_y_flucts_dfrmtn_prop_percnt_multiprocess.py
##### Time benchmark: XXX seconds

# Run inext_morovati_dargazany_fjc_clnk_rves_ntwrk_gel_frame_avrg_core_analysis_uniaxial_tension_dfrmtn_multiprocess.py with proper configurations
cd ../configs/clnk_flucts
cat > config.yaml <<EOL
defaults:
  - topology: 20261206A
  - deformation: 20261206A
  - _self_
label:
  workdir: clnk_flucts
  date: !!str 20261206
  batch: A
  sample: 0
EOL
cd ../../clnk_flucts
python3 inext_morovati_dargazany_fjc_clnk_rves_ntwrk_gel_frame_avrg_core_analysis_uniaxial_tension_dfrmtn_multiprocess.py
##### Time benchmark: 254163 seconds

# Run plotting codes
python3 plot_treloar_monodisperse_clnk_rves.py
python3 plot_Delta_W_clnk_y_flucts_dfrmtn_prop_ext_lim.py
python3 plot_polydisperse_clnk_rves.py
python3 plot_bimodal_ntwrk_frame_avrg_uniaxial_tension_dfrmtn.py

# Deactivate virtual environment
deactivate

# Total runtime: XXX seconds