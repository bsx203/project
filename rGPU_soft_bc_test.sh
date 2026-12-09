#!/bin/bash
#PBS -N PINN_SOFTBC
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

# Diagnostic: Rom-style soft Dirichlet BCs (tanh-bounded output), so that
# L_pde, L_per and L_bc are all nonzero and the phase-wise balancing gives
# them nontrivial weights.  Short run (2 outers, hold-film) to inspect the
# balance log.
python -u run_step1.py --device cuda \
    --y-features fourier \
    --fluid-mode pinn --full-film --soft-bc --phi-scale 6.0 \
    --pretrain-softbc outputs/full_workflow_pos/step1_fields.npz --pretrain-ckpt outputs/full_workflow_pos/pinn_final.pt --pretrain-steps 1000 --pretrain-lr 1.0e-3 \
    --init-state outputs/full_workflow_pos/step1_fields.npz \
    --hold-film --kappa-tol 1.0e9 \
    --outer-max 2 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --eta 1.0e12 \
    --pde-weight 1.0 --qy-weight 0 --qy-spread-tol 1.0e9 \
    --loss-balance rom --balance-zero-ratio 1.0e-3 --adaptive-colloc --colloc-min-steps 200 --colloc-max-rounds 1 \
    --colloc-c-p 0.9 --colloc-c-grad 0.01 --colloc-max-points 10000 \
    --res-tol 1.0e-2 --post-tilt-res-gate 1.0e-2 \
    --lr-start 1.0e-3 --lr-end 1.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 \
    --out-dir outputs/soft_bc_test5 \
    | tee out_soft_bc_test5.log
