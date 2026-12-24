#!/bin/bash
#SBATCH --job-name=radius_big
#SBATCH --time=08:00:00
#SBATCH --gpus=nvidia_rtx_pro_4500_blackwell_server_edition:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --output=/cluster/scratch/msayfiddinov/antibiogo_runs/logs/%x_%j.log
# Usage, from radius/: sbatch phase2_big.sbatch V_s0 --model tf_efficientnetv2_xl.in21k (more train.py options may follow)
set -o pipefail
source /etc/profile
module load stack/2024-06 python/3.12.8 cuda/12.8.0
export HF_HOME=/cluster/scratch/msayfiddinov/hf_timm HF_HUB_OFFLINE=1
OUT=/cluster/scratch/msayfiddinov/antibiogo_runs/phase2_$SLURM_JOB_ID
mkdir -p "$OUT"
NAME=$1; shift
train() { /cluster/scratch/msayfiddinov/envs/torch/bin/python train.py --out "$OUT" --res 512 "$@"; }
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 30 > "$OUT/gpu_mib.txt" &
echo "== can it learn 64 crops by heart?"
train --name check --overfit 64 --limit 10 "$@" --epochs 150 | awk 'NR == 1 || NR % 30 == 1' || exit 1
echo "== training"
train --name $NAME "$@"
