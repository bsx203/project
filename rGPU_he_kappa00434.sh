#!/bin/bash
#PBS -N PINN_HEK0043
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

# Prescribed-kappa control: the ONLY change vs the production baseline is
# kappa 0.0434 -> 0.00434 (theta 87.51 -> 89.751 deg).  Isothermal at the
# baseline mu=0.044, same h init.  The qy loss is OFF (weight 0): q_spread is
# recorded as a diagnostic only, not imposed.  Prediction from Q~28275*kappa:
# Q ~ 123 mm^3/s.  p_max is expected near 1.1 MPa (the psi field has a 1.0 MPa
# Dirichlet floor), NOT 0.24 -- p_max/Q is not linear in kappa because of it.
python -u run_step1.py --device cuda \
    --y-features fourier \
    --fluid-mode pinn --full-film \
    --init-weights outputs/full_workflow_pos/pinn_final.pt \
    --init-state outputs/full_workflow_pos/step1_fields.npz \
    --init-mu 0.044 --mu-beta 0 --kappa-uniform 0.00434 \
    --outer-max 10 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --open-steps 4000 --lbfgs-steps 0 --log-every 250 --nx 64 \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --pde-weight 1.0 --qy-weight 0 --qy-spread-tol 0.05 \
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
    --out-dir outputs/he_kappa00434_noqy \
    | tee out_he_kappa00434.log
