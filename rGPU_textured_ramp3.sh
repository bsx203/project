#!/bin/bash
#PBS -N PINN_TEXRAM3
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

# 2-D textured convergence test, fluid-only:
#   - hold the dynamic angle from full_dynamic2 (kappa_tol=10, no update)
#   - hold h and mu (--hold-film): the film sweep would move the base
#   - ramp the groove depth 0 -> 0.8 um over 10 outers (depth=0 reduces to the
#     1-D problem, so the JFO base is a solution there; the groove comes in
#     gradually instead of as a step)
#   - 1000-step passes; watch res, cavity, 2-D q_spread.
python -u run_step1.py --device cuda \
    --fluid-mode pinn --textured --jfo-base \
    --texture-depth-um 0.8 --texture-duty 0.3 --texture-edge 0.04 \
    --texture-ramp --texture-ramp-outers 10 --texture-ramp-hold 2 --hold-film \
    --init-weights outputs/full_dynamic2/pinn_final.pt \
    --init-state outputs/full_dynamic2/step1_fields.npz \
    --outer-max 14 --inner-steps 4000 --warm-steps 4000 --inner-passes 1 \
    --open-steps 4000 --lbfgs-steps 0 --log-every 200 --nx 64 \
    --angle-step-max 0.5 --kappa-tol 10.0 --omega-t 0.5 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 --qy-spread-tol 0.05 \
    --out-dir outputs/textured_ramp3 \
    | tee out_textured_ramp3.log
