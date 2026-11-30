#!/bin/bash
#PBS -N PINN_THERM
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

# Step 5: thermal-viscosity closure of the hierarchical iteration.
# Starts from the 10-outer A+B state (mu=0.08, cav 69.3%, load 1.37e-3) and
# repeats: fluid -> film/angle -> mechanical (Q, M) -> bulk T -> mu(T) until
# |mu_target - mu| <= mu_tol together with load/applied/dh/pressure.
# The previous code stopped inside the film branch on applied/dh, before the
# mechanical/thermal block, so mu stayed pinned at mu_ref and T=76.87 C was
# only a terminal report. This run closes that loop.
python -u run_step1.py --device cuda \
    --fluid-mode pinn-front \
    --init-weights outputs/pinn_final.pt \
    --init-state outputs/step1_fields.npz \
    --init-mu 0.08 \
    --outer-max 30 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 \
    --nx 64 --angle-step-max 0.5 \
    --front-stop-res 1.0e-2 --front-pass-res 2.0e-3 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 \
    --applied-tol 1.0e-3 --dh-tol 0.05 --dh-window 5 \
    --mu-relax 0.5 --mu-min 5.0e-3 --mu-tol 1.0e-3 --thermal-max 8 \
    | tee out_thermal.log
