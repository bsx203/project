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

# Step budget. The old settings were warm-steps 2500 x inner-passes 8 x 49 outers
# = 992,000 Adam steps (~829k actually ran, 25 h measured). 78% of that was idle:
# after the texture tilts, res plateaus near 9.7e-3, which is *below* the 2e-2 gate
# the outer loop acts on yet *above* the 1e-3 pass-level stop, so all 8 passes ran
# to completion while pass-to-pass improvement measured 1.004 (none).
# train_inner now early-stops at post_tilt_res_gate, and inner-passes is only a
# fallback when that gate is not met, so 3 is enough.
python -u run_step1.py --device cuda \
    --inner-steps 1500 --warm-steps 1500 --inner-passes 3 --outer-max 50 \
    --lbfgs-steps 20 \
    --omega-t 1.0 --angle-step-max 0.5 \
    --log-every 1000 | tee out.log

