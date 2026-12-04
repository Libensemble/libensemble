#!/bin/bash
#SBATCH -A m4865
#SBATCH --qos=debug
#SBATCH --time=0:30:00
#SBATCH -N 1
#SBATCH -J Lib_CGYRO_replay
#SBATCH -C gpu
#SBATCH --mail-type=ALL
#SBATCH --mail-user=jmlarson@anl.gov
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err

# Regenerate the optimization trajectories used in the paper, plus the s = 0 case
# on the 14-wavenumber grid.
#
# Every (x, k) these runs need is already in the caches, so nothing launches
# CGYRO and all four finish in seconds. One node is enough. If a run turns out
# to need real work, it will say so ("No DB match") and take ~5 min per
# evaluation -- that would mean a cache is not what we expect, so check before
# letting it continue.
#
# Writes four history files into this directory:
#   run_opt_CGYRO_fixed_S_start0_0_ky0p15_dm0p6to0p6_history_length=21_*.npy
#   run_opt_CGYRO_variable_S_start0_0_ky0p1_dm0p4to0p4_history_length=30_*.npy
#   run_opt_CGYRO_variable_S_start0p3_m0p05_ky0p1_dm0p4to0p4_history_length=30_*.npy
#   run_opt_CGYRO_fixed_S_start0_0_ky0p1_dm0p6to0p6_history_length=21_*.npy

echo "========== JOB START =========="
date
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "================================"

nmpi=4
nomp=4

S_FIXED_CACHE=/global/u2/j/jmlarson/gamma_over_KY_feb_5_S_fixed.npy
S_VARY_CACHE=/global/u2/j/jmlarson/gamma_over_KY_feb_5.npy

echo "Loading modules..."
source /global/u2/j/jmlarson/research/libensemble/examples/run_libe_CGYRO_inputs_0/arash_gx_modules.sh
. $GACODE_ROOT/shared/bin/gacode_mpi_tool
export MPICH_MAX_THREAD_SAFETY=funneled
export OMP_NUM_THREADS=$nomp
export OMP_STACKSIZE=400M
export MPICH_GPU_SUPPORT_ENABLED=1
export SLURM_CPU_BIND="cores"
ulimit -c unlimited

python - <<'PYEOF' || { echo "FATAL: missing Python dependencies"; exit 1; }
import importlib.util, sys
missing = [m for m in ("numpy", "jinja2", "filelock", "libensemble", "ibcdfo")
           if not importlib.util.find_spec(m)]
if missing:
    print("missing modules:", ", ".join(missing)); sys.exit(1)
print("dependency check ok:", sys.executable)
PYEOF

COMMON="--cgyro-path $GACODE_ROOT/cgyro/src/cgyro \
        --wrapper $GACODE_ROOT/platform/exec/wrap.PERLMUTTER_GPU \
        --parse-cmd \"python $GACODE_ROOT/cgyro/bin/cgyro_parse.py\" \
        --nmpi $nmpi --nomp $nomp --kj-concurrency 1"

set -x

# 1. s = 0, published run: 13 wavenumbers, delta bounds +/-0.6, 21 evaluations.
eval python -u run_opt_CGYRO.py -n 1 --case fixed_S --start 0.0,0.0 \
    --ky-min 0.15 --sim-max 21 --lb=-0.6,-0.10 --ub 0.6,0.25 \
    --cache "$S_FIXED_CACHE" $COMMON

# 2. s varying, from the origin: 14 wavenumbers, delta bounds +/-0.4, 30 evaluations.
eval python -u run_opt_CGYRO.py -n 1 --case variable_S --start 0.0,0.0 \
    --ky-min 0.10 --sim-max 30 --lb=-0.4,-0.10 --ub 0.4,0.25 \
    --cache "$S_VARY_CACHE" $COMMON

# 3. s varying, from the high-G region: same settings, different start.
eval python -u run_opt_CGYRO.py -n 1 --case variable_S --start=0.3,-0.05 \
    --ky-min 0.10 --sim-max 30 --lb=-0.4,-0.10 --ub 0.4,0.25 \
    --cache "$S_VARY_CACHE" $COMMON

# 4. s = 0 again, now on the 14-wavenumber grid (k=0.10 added), everything else as
#    in run 1. k=0.10 never attains the max at any point run 1 visited, so this is
#    expected to retrace run 1 exactly; the run is what confirms it. The output name
#    carries ky0p1 rather than ky0p15, so it will not overwrite run 1.
eval python -u run_opt_CGYRO.py -n 1 --case fixed_S --start 0.0,0.0 \
    --ky-min 0.10 --sim-max 21 --lb=-0.6,-0.10 --ub 0.6,0.25 \
    --cache "$S_FIXED_CACHE" $COMMON

set +x
echo "========== JOB END =========="
date
ls -1 run_opt_CGYRO_*history_length=*.npy
