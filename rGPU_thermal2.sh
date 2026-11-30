#!/bin/bash
#PBS -N PINN_THERM2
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

# Resume the thermal-viscosity fixed point from the stage-1 end state
# (mu=0.0380, T=72.99 C, mu_target=0.0253, load=6.6e-4, dh(5)=9.2e-4).
#
# Stage 1 did two heat updates (0.0800 -> 0.0515 -> 0.0380) and then deadlocked:
# at mu<=0.05 the continuous-PINN residual floor rises to ~1.1-1.2e-2, above the
# previous outer gate front_stop_res=1e-2. Outers 25-28 therefore stayed in the
# "inner" branch even though load/applied/dh were already converged, and the
# loop hit outer_max without a third heat update. Raise the outer gate to the
# known post-tilt floor (2e-2) so the mechanical/thermal block is reachable.
#
# Expected fixed point from the measured map mu_target(mu):
#   (0.080, 0.0230), (0.0515, 0.0246), (0.0380, 0.0253)  =>  mu* ~= 0.026,
#   T* ~= 72.6 C. With mu_relax=0.5 that is ~4 more heat updates.
python -u run_step1.py --device cuda \
    --fluid-mode pinn-front \
    --init-weights outputs/pinn_final.pt \
    --init-state outputs/step1_fields.npz \
    --outer-max 20 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 \
    --nx 64 --angle-step-max 0.5 \
    --front-stop-res 2.0e-2 --front-pass-res 2.0e-3 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 \
    --applied-tol 1.0e-3 --dh-tol 0.05 --dh-window 5 \
    --mu-relax 0.5 --mu-min 5.0e-3 --mu-tol 1.0e-3 --thermal-max 8 \
    | tee out_thermal2.log
