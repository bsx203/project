#!/bin/bash
#PBS -N PINN_QYREL2
#PBS -q gpuq7
#PBS -l select=1:ncpus=1:ngpus=1:host=cn7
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

# Route (1): warm start on the qy-constrained baseline, then release qy and
# continue the FULL outer loop (film/angle/heat) with a gentle schedule.
#   5870900 (hold-film) showed the release is stable at lr 1e-4->1e-5:
#   res 0.019 -> 1e-3, psi_max 1.946 -> 1.950, model q_spread 0.008 -> 0.018.
#   Here the outer updates are slowed (mu_relax 0.3, h-step 0.03) so the
#   pressure peak is not knocked off the branch between passes.
python -u run_step1.py --device cuda \
    --y-features fourier \
    --fluid-mode pinn --full-film \
    --init-weights outputs/full_workflow_pos/pinn_final.pt \
    --init-state outputs/full_workflow_pos/step1_fields.npz \
    --init-mu 0.04404186191231084 \
    --outer-max 20 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --open-steps 4000 --lbfgs-steps 0 --log-every 250 --nx 64 \
    --angle-step-max 0.5 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 --kappa-mode effective \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --pde-weight 1.0 --qy-weight 0 --qy-spread-tol 0.05 \
    --loss-balance rom --adaptive-colloc --colloc-min-steps 200 --colloc-max-rounds 1 \
    --colloc-c-p 0.9 --colloc-c-grad 0.01 --colloc-max-points 10000 \
    --res-tol 5.0e-3 --post-tilt-res-gate 5.0e-3 \
    --lr-start 1.0e-4 --lr-end 1.0e-5 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.3 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.03 \
    --out-dir outputs/full_workflow_noqy_release \
    | tee out_noqy_release.log
