#!/bin/bash
#PBS -N PINN_HEBASE
#PBS -q gpuq7
#PBS -l select=1:ncpus=1:ngpus=1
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

# He-baseline: frozen axial texture (a=90 deg, kappa=0, no tangential feedback)
# + flooded front (C~0) + full film/thermal loop.
#   S1 shows He's deformation model is the semi-infinite influence-coefficient
#   method (S6-S9), the same class as normal_matrix/tangential_matrix, and that
#   the shear deformation tau_def is computed.  This run isolates the contribution
#   of the dynamic orientation and the cavitated front branch:
#   frozen+flooded should approach He's full-film Q~122.8 mm3/s, M~79.3 kN.m,
#   T~45 C, H_min~1.2 sigma if those two are the main deviations.
python -u run_step1.py --device cuda \
    --fluid-mode pinn-front \
    --freeze-angle --front-flooded \
    --init-weights outputs/pinn_final.pt \
    --init-state outputs/step1_fields.npz \
    --outer-max 10 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 \
    --front-stop-res 2.0e-2 --front-pass-res 2.0e-3 \
    --applied-tol 1.0e-3 --dh-tol 0.05 --dh-window 5 \
    --mu-relax 0.5 --mu-min 5.0e-3 --mu-tol 1.0e-3 --thermal-max 8 \
    --out-dir outputs/he_base \
    | tee out_he_base.log
