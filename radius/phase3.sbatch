#!/bin/bash
#SBATCH --job-name=radius_phone
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --gres=gpumem:30g
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --output=/cluster/scratch/msayfiddinov/antibiogo_runs/logs/%x_%j.log
# Phone models. Usage, from radius/: sbatch phase3.sbatch RUNS, a file with "NAME train.py-options" on each line.
source /etc/profile
module load stack/2024-06 python/3.12.8 cuda/12.8.0
export HF_HOME=/cluster/scratch/msayfiddinov/hf_timm HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export OUT=/cluster/scratch/msayfiddinov/antibiogo_runs/phase3_$SLURM_JOB_ID
mkdir -p "$OUT"
run() {
    /cluster/scratch/msayfiddinov/envs/torch/bin/python train.py --out "$OUT" --model mobilenetv4_conv_small.e3600_r256_in1k \
        --batch 128 --name $1 > "$OUT/${1%% *}.log" 2>&1 || { echo "FAILED $1"; return 1; }
}
export -f run
run "check --overfit 64 --limit 10 --batch 32 --lr 1e-3 --epochs 150" || exit 1
tail -n 1 "$OUT/check.log"
xargs -P 3 -I{} bash -c 'run "{}"' < "$1"
echo "finished $(date)"
