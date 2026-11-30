#!/bin/bash
#PBS -N PINN_FULLDYN2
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

# Dynamic-kappa baseline, take 2. Same state/weights as full_dynamic:
#   init: outputs/full_ffilm (h, angle=90, kappa=0, mu=0.03636), F-Phi weights
#   --fluid-mode pinn : F-Phi (no front ansatz)
#   --update-angle-every: kappa evolves via traction -> u_t -> kappa -> angle
#   full film start; thermal loop; He + strict convergence.
#
# FIX vs full_dynamic: the --update-angle-every paths committed the new shear
# source with shear_ramp=1 in the same outer as the angle change, so the next
# pass saw the full 6*xi*k*dphi_scy/dY as a step (res_scaled 1e-3 -> 3.9 on
# step 1) and never recovered. They now reset shear_ramp=0 and reopen=True,
# so the next outer runs the opening pass and ramps the source in over
# open_steps, exactly like the non-update-every path.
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
    --out-dir outputs/full_dynamic2 \
    | tee out_full_dynamic2.log
