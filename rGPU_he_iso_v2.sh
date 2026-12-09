#!/bin/bash
#PBS -N PINN_HEISO2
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

# A-line: hard lift, second-order full-film, qy=10, with the four fixes:
#   1. post_tilt_res_gate=1e-3 (strictly below res_tol=2e-2)
#   2. rebalance_every=200 (EMA of the raw losses)
#   3. res_scaled on the full collocation pack (not only the base rows)
#   4. blow-up guard only after 50 steps and at 30x best_res
# plus the structural-zero rule for numerically-dead auxiliary terms.
python -u run_step1.py --device cuda \
    --y-features fourier \
    --fluid-mode pinn --full-film \
    --init-weights outputs/he_iso/pinn_final.pt \
    --init-state outputs/he_iso/step1_fields.npz \
    --init-mu 0.08 --mu-beta 0 \
    --outer-max 8 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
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
    --out-dir outputs/he_iso_v2 \
    | tee out_he_iso_v2.log
