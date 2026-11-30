#!/bin/bash
#PBS -N PINN_FULLFF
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

# COMPLETE from-scratch FROZEN + FULL-FILM run using the F-Phi parameterisation
# (the front ansatz is designed for cavitation and stalls at res~0.21 when
# started from random weights; the F-Phi pre-tilt exact solution is
# representable and can reach res_tol=1e-3).
#   start: h0 (GW inversion), angle=90 deg, mu=mu_ref=0.08, kappa=0
#   --fluid-mode pinn : F-Phi, no front ansatz, no --front-flooded
#   --freeze-angle    : kappa=0, no tangential feedback
#   default beta (3e-3) for the initial load balance
#   strict-stop: press/dh/applied/|dmu| + He h_def/dT
python -u run_step1.py --device cuda \
    --fluid-mode pinn --freeze-angle \
    --outer-max 40 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 --kappa-tol 0.01 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --out-dir outputs/full_ffilm \
    | tee out_full_ffilm.log
