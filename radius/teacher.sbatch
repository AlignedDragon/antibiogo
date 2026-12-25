#!/bin/bash
#SBATCH --job-name=radius_teacher
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --gres=gpumem:30g
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12G
#SBATCH --output=/cluster/scratch/msayfiddinov/antibiogo_runs/logs/%x_%j.log
# Usage, from radius/: sbatch teacher.sbatch VIEWS.pt MODEL=best.pt ... A small trial with a student comes first.
set -e
source ../env.sh
out=$1; shift
$PYTHON teacher.py "$TMPDIR/trial.pt" "$@" --limit 5 --views 2
$PYTHON train.py --name trial --out "$TMPDIR" --teacher "$TMPDIR/trial.pt" --limit 5 --batch 16 --epochs 3 \
    --model mobilenetv4_conv_small.e3600_r256_in1k
echo "== trial passed"
$PYTHON teacher.py "$out" "$@"
date
