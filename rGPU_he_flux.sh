#!/bin/bash
#PBS -N PINN_HEFLUX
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

# First-order (first-integral) form of the same axisymmetric full-film PDE:
#   q_Y = -K_yy K dPsi/dY + 6 xi phi_scy = q (learned scalar).
# The second-order residual is ill-conditioned with the sharp mud-side
# phi_scy layer; the first-order form carries it in dPsi/dY.  Prescribed raw
# He h/kappa (0.141 -> -0.470), frozen angle/h/mu, qy=0, BL features.
python -u run_step1.py --device cuda \
    --y-features fourier --y-bl-scales 0.05,0.02,0.01 \
    --flux-form --q-flux-init 6.6 --q-flux-freeze --grad-clip 1.0 --y-only --focus-clamp 20 \
    --fluid-mode pinn --full-film \
    --init-weights outputs/full_workflow_pos/pinn_final.pt \
    --init-state outputs/he_prescribed/step1_fields.npz \
    --hold-film --kappa-tol 1.0e9 \
    --outer-max 8 --inner-steps 3000 --warm-steps 3000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --eta 1.0e12 \
    --pde-weight 1.0 --qy-weight 0 --qy-spread-tol 1.0e9 \
    --loss-balance rom --adaptive-colloc --colloc-min-steps 200 --colloc-max-rounds 1 \
    --colloc-c-p 0.9 --colloc-c-grad 0.01 --colloc-bl-frac 0.15 \
    --colloc-max-points 40000 \
    --res-tol 1.0e-2 --post-tilt-res-gate 1.0e-2 \
    --lr-start 3.0e-4 --lr-end 3.0e-5 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 \
    --out-dir outputs/he_flux6 \
    | tee out_he_flux6.log
