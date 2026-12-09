#!/bin/bash
#PBS -N PINN_HELOKAP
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

# local-kappa test: same coupled machinery as the baseline, but kappa comes
# from the model's own tangential solve (pointwise du_t/dy) instead of the
# contact-averaged effective slope.  Isothermal at the baseline mu=0.044 to
# isolate the kappa structure; qy loss removed (diagnostic only).
#
# GATE NOTE (2026-12-08): --post-tilt-res-gate MUST stay >= the attainable
# residual (~3-5e-3), otherwise angle_gate_ok = (res <= post_tilt_res_gate) is
# always false and the tangential update never fires -> kappa stays uniform and
# the run silently tests nothing.  A first submission with 1e-3 did exactly
# that; use 2e-2 (= --res-tol).
#
# Acceptance (see docs/Q线结论.md §5): read outputs/he_local_kappa/step1_fields.npz
#   kappa:  negative-region width 5-7%, |peak|~0.47, smooth vs ut  -> real
#           width ~1%, |peak|~0.87 (131 deg spurious tilt)         -> spurious
# plus Q (converged Y-mean) and p_max must stay physical (p_max ~ 2-3 MPa,
# not the offline one-step 17 MPa).
python -u run_step1.py --device cuda \
    --y-features fourier \
    --fluid-mode pinn --full-film \
    --init-weights outputs/full_workflow_pos/pinn_final.pt \
    --init-state outputs/full_workflow_pos/step1_fields.npz \
    --init-mu 0.044 --mu-beta 0 \
    --outer-max 20 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --open-steps 4000 --lbfgs-steps 0 --log-every 250 --nx 64 \
    --angle-step-max 0.5 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 --kappa-mode local \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --pde-weight 1.0 --qy-weight 0 --qy-spread-tol 0.05 \
    --loss-balance rom --rebalance-every 200 --balance-zero-ratio 1.0e-3 \
    --blow-min-steps 50 --blow-factor 30 \
    --adaptive-colloc --colloc-min-steps 200 --colloc-max-rounds 1 \
    --colloc-c-p 0.9 --colloc-c-grad 0.01 --colloc-max-points 10000 \
    --res-tol 2.0e-2 --post-tilt-res-gate 2.0e-2 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 \
    --out-dir outputs/he_local_kappa \
    | tee out_he_local_kappa.log
