#!/bin/bash
#PBS -N PINN_FULLPOS7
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

# Full workflow after the single-surface sign correction:
#   - single rough lip: phi_scx/phi_scy = phi_sc(lip), no two-surface sign;
#     phi_scy keeps the printed Lo rotation formula -> q_Y and Q positive.
#   - warm start from he_iso (angle 87.5 deg, positive pressure, mu=0.08);
#     its old weights are migrated x-Fourier -> raw-x by run_step1.
#   - dynamic kappa, full-film, thermal-viscosity loop, He convergence gates.
#   - Rom phase-fixed loss balancing + adaptive collocation (cap 10k points).
#   - res_tol=2e-2: the full-film boundary layer plateaus near 1.9e-2; the
#     physical gates remain q_spread<=0.05, applied, dh and press_inc.
python -u run_step1.py --device cuda \
    --y-features fourier \
    --fluid-mode pinn --full-film \
    --init-weights outputs/he_iso/pinn_final.pt \
    --init-state outputs/he_iso/step1_fields.npz \
    --init-mu 0.08 \
    --outer-max 30 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --open-steps 4000 --lbfgs-steps 0 --log-every 250 --nx 64 \
    --angle-step-max 0.5 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 --kappa-mode effective \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --pde-weight 1.0 --qy-weight 10 --qy-spread-tol 0.05 \
    --loss-balance rom --adaptive-colloc --colloc-min-steps 200 --colloc-max-rounds 1 \
    --colloc-c-p 0.9 --colloc-c-grad 0.01 --colloc-max-points 10000 \
    --res-tol 2.0e-2 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 \
    --out-dir outputs/full_workflow_pos \
    | tee out_full_workflow_pos_cn7.log
