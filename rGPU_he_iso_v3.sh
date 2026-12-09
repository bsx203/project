#!/bin/bash
#PBS -N PINN_HEISO3
#PBS -q gpuq7
#PBS -l select=1:ncpus=1:ngpus=1:host=cn7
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

# v3: start from the production baseline (uniform effective kappa=0.0434,
# mu=0.044, Q=1087), re-open the thermal loop with a strong mu(T) coupling,
# and keep the film substeps off.  Diagnostic traces (p_max/Q, h_min/floor
# count, Q_shear/Q_pres) are recorded per outer by run_step1.
python -u run_step1.py --device cuda \
    --y-features fourier \
    --fluid-mode pinn --full-film \
    --init-weights outputs/full_workflow_pos/pinn_final.pt \
    --init-state outputs/full_workflow_pos/step1_fields.npz \
    --init-mu 0.044 --mu-beta 0.3 \
    --film-substeps 0 \
    --outer-max 20 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --open-steps 4000 --lbfgs-steps 0 --log-every 250 --nx 64 \
    --angle-step-max 0.5 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 --kappa-mode effective \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --pde-weight 1.0 --qy-weight 10 --qy-spread-tol 0.05 \
    --loss-balance rom --rebalance-every 200 --balance-zero-ratio 1.0e-3 \
    --blow-min-steps 50 --blow-factor 30 \
    --adaptive-colloc --colloc-min-steps 200 --colloc-max-rounds 1 \
    --colloc-c-p 0.9 --colloc-c-grad 0.01 --colloc-max-points 10000 \
    --res-tol 2.0e-2 --post-tilt-res-gate 1.0e-3 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 \
    --out-dir outputs/he_iso_v3 \
    | tee out_he_iso_v3.log
