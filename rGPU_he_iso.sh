#!/bin/bash
#PBS -N PINN_HEISO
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

# He Fig. (b) comparison: corrected model + ISOTHERMAL mu=0.08.
#   material-line angle theta0-arctan(kappa) + correlation-ellipse flow angle,
#   single rough surface: the shaft is smooth/rigid, so phi_scx/phi_scy use
#   phi_sc(lip) directly (no two-surface Vr1/Vr2 sign); phi_scy keeps the
#   printed Lo rotation sc*(scy-scx).  With kappa>0 this gives phi_scy>0,
#   q_Y>0 and Q>0, matching He S2's reverse-pumping sign.  Other signs follow
#   He: Table 1 numbering, S2 q_Y, S3 tau_f, tangential_scale=2.47 (He S7).
#   --init-mu 0.08 --mu-beta 0: mu fixed at 0.08 (He isothermal), no heat loop.
#   full-film, qy-weight 10, pde-weight 1, kappa effective.
python -u run_step1.py --device cuda \
    --y-features fourier \
    --fluid-mode pinn --full-film \
    --init-weights outputs/full_ffilm/pinn_final.pt \
    --init-state outputs/full_ffilm/step1_fields.npz \
    --init-mu 0.08 --mu-beta 0 \
    --outer-max 30 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --open-steps 4000 --lbfgs-steps 0 --log-every 250 --nx 64 \
    --angle-step-max 0.5 \
    --update-angle-every --kappa-tol 0.01 --omega-t 0.5 --kappa-mode effective \
    --normal-scale 2.0 --tangential-scale 2.47 --h-c 200 \
    --pde-weight 1.0 --qy-weight 10 --qy-spread-tol 0.05 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 --strict-stop \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --h-step-max 0.05 \
    --out-dir outputs/he_iso \
    | tee out_he_iso.log
