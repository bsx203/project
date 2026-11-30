#!/bin/bash
#PBS -N PINN_FULLDYN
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

# Dynamic-kappa baseline from the converged full-film F-Phi state:
#   init: outputs/full_ffilm (h, angle=90, kappa=0, mu=0.03636), F-Phi weights
#   --fluid-mode pinn : F-Phi (no front ansatz)
#   NO --freeze-angle: kappa evolves via traction -> u_t -> kappa -> angle
#   full film start; thermal loop; He + strict convergence.
#   default beta for the load response after the angle tilts.
python -u run_step1.py --device cuda \
    --fluid-mode pinn \
    --init-weights outputs/full_ffilm/pinn_final.pt \
    --init-state outputs/full_ffilm/step1_fields.npz \
    --outer-max 40 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 --angle-step-max 0.5 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --out-dir outputs/full_dynamic \
    | tee out_full_dynamic.log
