#!/bin/bash
#PBS -N PINN_HEK002
#PBS -q gpuq6
#PBS -l select=1:ncpus=1:ngpus=1:host=cn6
#PBS -j oe

cd $PBS_O_WORKDIR

# >>> conda initialize >>>
# !! Contents within this block are managed by 'conda init' !!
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
# <<< conda initialize <<<

conda activate bsx

# He-level fixed tilt: kappa = 0.02 (He Fig 9b/13a gives du_t/dy ~ 0.006-0.03),
# angle = 90 - arctan(0.02) ~= 88.85 deg, NO tangential feedback.
# This is the missing middle between the two extremes already tested:
#   kappa = 0     -> Q ~ 246 (front weak depression, phi_scy=0)
#   kappa = 0.45  -> Q ~ 4567 (dynamic branch)
# He = 122.82.  The sign is chosen so u_t increases toward the mud side (kappa>0),
# which makes phi_scy oppose the pressure-driven q_y and should lower Q.
python -u run_step1.py --device cuda \
    --fluid-mode pinn-front --kappa-uniform 0.02 \
    --normal-scale 2.0 --tangential-scale 2.47 \
    --init-weights outputs/he_base2/pinn_final.pt \
    --init-state outputs/he_base2/step1_fields.npz \
    --outer-max 8 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 \
    --omega-h 6.0e-5 --beta-min 3.0e-5 --beta-max 6.0e-5 \
    --front-stop-res 2.0e-2 --front-pass-res 2.0e-3 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 --kappa-tol 2.0e-3 \
    --hdef-tol-mm 0.01 --temp-tol-c 1.0 \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --out-dir outputs/he_k002 \
    | tee out_he_k002.log
