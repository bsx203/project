#!/bin/bash
#PBS -N PINN_HEFUL2
#PBS -q gpuq6
#PBS -l select=1:ncpus=1:ngpus=1:host=cn6
#PBS -j oe

cd $PBS_O_WORKDIR
__conda_setup="$('/opt/ohpc/pub/apps/anaconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
if [ $? -eq 0 ]; then eval "$__conda_setup"; else
  if [ -f "/opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh" ]; then
    . "/opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh"
  else export PATH="/opt/ohpc/pub/apps/anaconda3/bin:$PATH"; fi
fi
unset __conda_setup
conda activate bsx
set -euo pipefail

# He-aligned dynamic FULL-FILM 10-outer diagnostic + q_Y conservation loss.
#   - corrected texture-angle sign: theta = 90 + arctan(kappa)
#   - --kappa-mode effective: one contact-averaged tilt (~0.06) instead of the
#     pointwise max (~0.87 at the asperity peak); reproduces He's u_t figure
#     effective slope and the positive P_f peak (~2 MPa at current mu).
#   - no --textured (statistical flow factors only; no explicit groove)
#   - no --jfo-base (the corrected sign selects the positive full-film branch)
#   - He scales: normal 2.0, tangential 2.47; thermal h_c = 200 W/(m^2 K)
python -u run_step1.py --device cuda \
    --fluid-mode pinn --full-film \
    --init-weights outputs/full_ffilm/pinn_final.pt \
    --init-state outputs/full_ffilm/step1_fields.npz \
    --outer-max 30 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 --angle-step-max 0.5 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 --kappa-mode effective \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 --qy-spread-tol 0.05 --qy-weight 10 --pde-weight 1.0 \
    --out-dir outputs/he_dynamic_full2 \
    | tee out_he_dynamic_full2.log
