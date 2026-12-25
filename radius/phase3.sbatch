#!/bin/bash
#SBATCH --job-name=radius_phone
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --gres=gpumem:30g
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --output=/cluster/scratch/msayfiddinov/antibiogo_runs/logs/%x_%j.log
# Phone models. Usage, from radius/: sbatch phase3.sbatch RUNS, a file with "NAME train.py-options" on each line.
[ -r "$1" ] || { echo "no RUNS file"; exit 1; }
source ../env.sh
export OMP_NUM_THREADS=2
export OUT=$RUNS/phase3_$SLURM_JOB_ID
mkdir -p "$OUT"
export COMMON="--model mobilenetv4_conv_small.e3600_r256_in1k --batch 128"
run "check --overfit 64 --limit 10 --batch 32 --lr 1e-3 --epochs 150" || exit 1
tail -n 1 "$OUT/check.log"
xargs -P 3 -I{} bash -c 'run "{}"' < "$1" || status=1
echo "finished $(date)"
exit ${status:-0}
