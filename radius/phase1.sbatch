#!/bin/bash
#SBATCH --job-name=radius1
#SBATCH --time=03:59:00
#SBATCH --gpus=nvidia_rtx_pro_4500_blackwell_server_edition:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --output=/cluster/scratch/msayfiddinov/antibiogo_runs/logs/%x_%j.log
# Run from radius/: a short check of both outputs, then 8 runs, 3 at a time.
source ../env.sh
export OMP_NUM_THREADS=2
export OUT=$RUNS/phase1_$SLURM_JOB_ID
mkdir -p "$OUT"

run "check_A --legacy --output gaussian --epochs 1 --limit 40" && run "check_B --epochs 1 --limit 40" || exit 1
echo "check passed $(date)"

# legacy: compare with xyr/results.json at commit 3efcae5
xargs -P 3 -I{} bash -c 'run "{}"' <<RUNS || status=1
A_s0 --output gaussian --seed 0
B_s0 --seed 0
legacy --legacy --output gaussian
B_visible_s0 --label visible
A_s1 --output gaussian --seed 1
B_s1 --seed 1
A_s2 --output gaussian --seed 2
B_s2 --seed 2
RUNS
echo "finished $(date), results in $OUT"
exit ${status:-0}
