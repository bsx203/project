#!/bin/bash
#PBS -N PINN_HEBASE2
#PBS -q gpuq7
#PBS -l select=1:ncpus=1:ngpus=1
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

# He-baseline continuation after fixing the front-ansatz residual gate.
# Stage 1 (PINN_HEBASE) reached a flooded, kappa=0 state (cav=0, load split
# 41/59, Q~320, M~1.16e5, T~58) but stalled at res=1.5e-2 because the frozen
# angle made `tilted=False` and the code demanded res_tol=1e-3, so the
# film/thermal block never ran.  The gate is now always front_stop_res for the
# front ansatz; here we also cap the film step (beta<=6e-5) so applied<=2e-4,
# allowing the thermal loop to run.
python -u run_step1.py --device cuda \
    --fluid-mode pinn-front \
    --freeze-angle \
    --init-weights outputs/he_base/pinn_final.pt \
    --init-state outputs/he_base/step1_fields.npz \
    --outer-max 10 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 \
    --omega-h 6.0e-5 --beta-min 3.0e-5 --beta-max 6.0e-5 \
    --front-stop-res 2.0e-2 --front-pass-res 2.0e-3 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 --kappa-tol 2.0e-3 \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --out-dir outputs/he_base2 \
    | tee out_he_base2.log
