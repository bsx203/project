#!/bin/bash
#PBS -N PINN_FINALF2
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

# Corrected complete frozen+full-film run (two-stage chain, current code):
# start from the LOAD-BALANCED flooded state outputs/he_base/ (load 3.6e-5),
# freeze angle, small beta for the thermal continuation, He criteria.
# The previous PINN_FINALF started from the dynamic state with --front-flooded
# and the small beta, so the load (0.16) could not be corrected in 12 outers.
python -u run_step1.py --device cuda \
    --fluid-mode pinn-front --freeze-angle \
    --init-weights outputs/he_base/pinn_final.pt \
    --init-state outputs/he_base/step1_fields.npz \
    --outer-max 10 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 \
    --omega-h 6.0e-5 --beta-min 3.0e-5 --beta-max 6.0e-5 \
    --front-stop-res 2.0e-2 --front-pass-res 2.0e-3 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 --kappa-tol 2.0e-3 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --out-dir outputs/final_frozen2 \
    | tee out_final_frozen2.log
