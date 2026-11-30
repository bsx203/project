#!/bin/bash
#PBS -N PINN_CONT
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

# Phase 1: continuous-PINN xi continuation at the frozen textured state.
# Autograd continuous PDE residual, F-Phi model, 1-D h -> 2-D textured h inside
# the script.  Weights carry across stages; the cavity is expected to appear as
# xi grows.  This is NOT rGPU.sh: it does not run run_step1.py.
python -u train_pinn_continuation.py --device cuda \
    --front --state step1 --texture none \
    --stages 0.10,0.18,0.25,0.35,0.5,0.7,0.85,1.0 --steps 3000 \
    --eps-start 0.1 --eps-end 0.02 \
    --lr-start 1.0e-3 --lr-end 1.0e-4 \
    --stop-res 1.0e-2 --stop-res-final 1.0e-3 \
    | tee out_cont.log
