#!/bin/bash
#SBATCH --job-name=detect
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --gres=gpumem:30g
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --output=/cluster/scratch/msayfiddinov/antibiogo_runs/logs/%x_%j.log
# Usage, from detect/: sbatch train.sbatch RUNS, a file with "NAME train.py-options" on each line.
source /etc/profile
module load stack/2024-06 python/3.12.8 cuda/12.8.0
export OMP_NUM_THREADS=2 OUT=/cluster/scratch/msayfiddinov/antibiogo_runs/detect_$SLURM_JOB_ID
mkdir -p "$OUT"
run() {
    /cluster/scratch/msayfiddinov/envs/torch/bin/python train.py --out "$OUT" --name $1 > "$OUT/${1%% *}.log" 2>&1 || { echo "FAILED $1"; return 1; }
}
export -f run
run "check --overfit 16 --epochs 300" || exit 1         # can it learn 16 plates by heart?
tail -n 2 "$OUT/check.log"
xargs -P 3 -I{} bash -c 'run "{}"' < "$1"
echo "finished $(date)"
