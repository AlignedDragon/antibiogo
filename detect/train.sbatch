#!/bin/bash
#SBATCH --job-name=detect
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --gres=gpumem:30g
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --output=/cluster/scratch/msayfiddinov/antibiogo_runs/logs/%x_%j.log
# Usage, from detect/: sbatch train.sbatch RUNS, a file with "NAME train.py-options" on each line.
[ -r "$1" ] || { echo "no RUNS file"; exit 1; }
source ../env.sh
export OMP_NUM_THREADS=2 OUT=$RUNS/detect_$SLURM_JOB_ID
mkdir -p "$OUT"
run "check --overfit 16 --epochs 300" || exit 1         # can it learn 16 plates by heart?
tail -n 2 "$OUT/check.log"
xargs -P 3 -I{} bash -c 'run "{}"' < "$1" || status=1
echo "finished $(date)"
exit ${status:-0}
