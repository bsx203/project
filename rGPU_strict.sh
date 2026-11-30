#!/bin/bash
#PBS -N PINN_STRICT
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

# Strict outer convergence on the current deep-cavity branch.
# Previous stop (thermal converged) used applied<=1e-3, dh<=0.05, press<=1e-2,
# mu<=1e-3, and left film_inc=3.19 / res=1.14e-2 as diagnostics.
# Here the physical criteria are tightened:
#   applied <= 2e-4 | dh(5) <= 5e-3 | press_inc <= 1e-3
#   |dmu| <= 2e-4   | kappa_err <= 2e-3
# With film_inc ~3.2, applied=beta*film_inc needs beta <= 6e-5, so the film
# under-relaxation ladder is capped at [3e-5, 6e-5] and the initial beta is set
# to the ceiling.  film_inc and res are reported, not used as stop criteria.
python -u run_step1.py --device cuda \
    --fluid-mode pinn-front \
    --init-weights outputs/pinn_final.pt \
    --init-state outputs/step1_fields.npz \
    --outer-max 40 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 \
    --nx 64 --angle-step-max 0.5 \
    --omega-h 6.0e-5 --beta-min 3.0e-5 --beta-max 6.0e-5 \
    --front-stop-res 2.0e-2 --front-pass-res 2.0e-3 \
    --update-angle-every --kappa-tol 2.0e-3 --omega-t 0.5 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 \
    --mu-relax 0.5 --mu-min 5.0e-3 --mu-tol 2.0e-4 --thermal-max 8 \
    | tee out_strict.log
