#!/bin/bash
#PBS -N PINN
#PBS -q gpuq7 
#PBS -l select=1:ncpus=1:ngpus=1:host=cn7
#PBS -j oe

cd $PBS_O_WORKDIR

# >>> conda initialize >>>
# !! Contents within this block are managed by 'conda init' !!
__conda_setup="$('/opt/ohpc/pub/apps/anaconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
if [ $? -eq 0 ]; then
        eval "$__conda_setup"
   else
        if [ -f "/opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh" ]; then
        . "/opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh"
        else
        export PATH="/opt/ohpc/pub/apps/anaconda3/bin:$PATH"
        fi
fi
unset __conda_setup
# <<< conda initialize <<<

conda activate bsx

# Surface a python crash. Without pipefail the pipeline's exit status is tee's,
# which is always 0, so PBS records a dead run as "successful" and the only trace
# is a truncated out.log. -e also aborts on a failed conda activate instead of
# silently falling through to whatever `python` is on PATH.
# Placed *after* conda init/activate on purpose: set -u would otherwise hit
# unbound variables inside conda's own shell functions.
set -euo pipefail

# rGPU1.sh = rGPU.sh with a raised outer budget. rGPU.sh is left untouched.
#
# Why outer-max 150: the coupled (h, kappa) surrogate (exact 1D fluid,
# outputs/diag/kappa_h_coupled.py) reaches kappa ~0.17 and ~11% cavity only after
# ~100-200 outers; at outer 50 the run still sat at kappa ~0.035 (10% of the way)
# with the texture barely tilted and no cavitation. The stall exits and the
# res/load gates truncate this ceiling early once the loop is actually converged,
# so 150 is a ceiling, not a fixed cost.
#
# beta_max is NOT passed: it now defaults to 2e-3 (params.py / --beta-max), the
# measured stability bound of the coupled outer loop. The old 6e-3 limit-cycled
# (kappa in [0.14, 0.47], load 3.6e-1). --omega-t 1.0 injects the traction-implied
# kappa_eq in one step (it is a fixed point independent of kappa).
python -u run_step1.py --device cuda \
    --inner-steps 1500 --warm-steps 1500 --inner-passes 3 --outer-max 150 \
    --lbfgs-steps 20 \
    --omega-t 1.0 --angle-step-max 0.5 \
    --log-every 1000 | tee out.log
