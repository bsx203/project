#!/bin/bash
#PBS -N PINN_TEXSMOK3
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

# 2-D textured-branch smoke: hold the dynamic angle from full_dynamic2 and add
# the groove to the flow gap.  run_step1 now passes a 2-D h_flow to train_inner,
# which selects pinn._stack's textured branch (2-D flow factors, conservative
# Couette).  Short passes (200 steps, 2 outers) to check that the branch runs
# and whether the 2-D cavity/flux behaves better than the 1-D homogenized run.
# --kappa-tol 10 holds the loaded angle without the freeze-angle zeroing it.
python -u run_step1.py --device cuda \
    --fluid-mode pinn --textured --jfo-base \
    --texture-depth-um 0.8 --texture-duty 0.3 --texture-edge 0.04 \
    --init-weights outputs/full_dynamic2/pinn_final.pt \
    --init-state outputs/full_dynamic2/step1_fields.npz \
    --outer-max 2 --inner-steps 300 --warm-steps 300 --inner-passes 1 \
    --open-steps 300 --lbfgs-steps 0 --log-every 50 --nx 64 \
    --angle-step-max 0.5 --kappa-tol 10.0 --omega-t 0.5 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 --qy-spread-tol 0.05 \
    --out-dir outputs/textured_smoke3 \
    | tee out_textured_smoke3.log
