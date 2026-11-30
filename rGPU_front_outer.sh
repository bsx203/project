#!/bin/bash
#PBS -N PINN_FRONT
#PBS -q gpuq7
#PBS -l select=1:ncpus=1:ngpus=1:host=cn7
#PBS -j oe

cd $PBS_O_WORKDIR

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

conda activate bsx

set -euo pipefail

# Phase 4: front-ansatz PINN inside the hierarchical (h, kappa) outer loop.
# Starts from the converged grid-coupled state and the xi-continuation weights,
# then lets run_step1 update h (and, when its gate opens, kappa/angle) while the
# PINN re-solves the continuous cavitating Reynolds equation each outer.
python -u run_step1.py --device cuda \
    --fluid-mode pinn-front \
    --init-weights outputs/pinn_continuation_fields_stage1.pt \
    --init-state outputs/coupled_ref_fields.npz \
    --outer-max 40 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 \
    --nx 64 --angle-step-max 0.5 \
    --front-stop-res 1.0e-2 --front-pass-res 2.0e-3 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 \
    --film-stop-tol 0.5 --applied-tol 2.0e-3 \
    | tee out_front_outer.log
