#!/bin/bash
#PBS -N PINN_FULL_POS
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

# Full workflow with the corrected SINGLE-SURFACE phi_sc sign:
#   - no two-surface sign; phi_scx/phi_scy = phi_sc(lip), doc rotation
#   - fresh network (the old full_ffilm weights are incompatible with the
#     raw-x MLP and the corrected sign), full_ffilm geometry as h/psc init
#   - full-film, dynamic kappa + thermal loop, eta=1e12
#   - Rom phase-wise loss balancing + one adaptive-collocation round
python -u run_step1.py --device cuda \
    --fluid-mode pinn --full-film \
    --init-state outputs/full_ffilm/step1_fields.npz \
    --outer-max 40 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 --angle-step-max 0.5 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 --kappa-mode effective \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --pde-weight 1.0 --qy-weight 10 --loss-balance rom \
    --adaptive-colloc --colloc-min-steps 200 --colloc-max-rounds 1 \
    --colloc-max-points 10000 --colloc-c-p 0.9 --colloc-c-grad 0.01 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 --qy-spread-tol 0.05 \
    --out-dir outputs/full_possign \
    | tee out_full_possign.log
