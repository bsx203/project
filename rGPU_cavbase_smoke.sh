#!/bin/bash
#PBS -N PINN_CAVBASE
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

# Cavitated-branch smoke: after the first angle update, run_step1 installs the
# JFO base (clamped full-film profile, ~74% cavity at this h/angle), zeroes the
# F-Phi head, and the next opening pass trains from the cavitated branch.
# Short version: 500-step passes, 3 outers.  If res falls below 2e-2 and
# q_spread starts dropping, promote to the full 4000-step opening run.
python -u run_step1.py --device cuda \
    --fluid-mode pinn \
    --init-weights outputs/full_ffilm/pinn_final.pt \
    --init-state outputs/full_ffilm/step1_fields.npz \
    --outer-max 3 --inner-steps 500 --warm-steps 500 --inner-passes 1 \
    --open-steps 500 --lbfgs-steps 0 --log-every 100 --nx 64 \
    --angle-step-max 0.5 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 --qy-spread-tol 0.05 \
    --out-dir outputs/cavbase_gpu_smoke \
    | tee out_cavbase_gpu_smoke.log
