#!/bin/bash
#SBATCH --job-name=radius1
#SBATCH --time=03:59:00
#SBATCH --gpus=nvidia_rtx_pro_4500_blackwell_server_edition:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --output=/cluster/scratch/msayfiddinov/antibiogo_runs/logs/%x_%j.log
# Run from radius/: a short check of both outputs, then 8 runs, 3 at a time.
source /etc/profile
module load stack/2024-06 python/3.12.8 cuda/12.8.0
export OMP_NUM_THREADS=2
export OUT=/cluster/scratch/msayfiddinov/antibiogo_runs/phase1_$SLURM_JOB_ID
mkdir -p "$OUT"
run() {
    /cluster/scratch/msayfiddinov/envs/torch/bin/python train.py --out "$OUT" --name $1 > "$OUT/${1%% *}.log" 2>&1 || { echo "FAILED $1"; return 1; }
}
export -f run

run "check_A --legacy --output gaussian --epochs 1 --limit 40" && run "check_B --epochs 1 --limit 40" || exit 1
echo "check passed $(date)"

# legacy: compare with xyr/results.json
xargs -P 3 -I{} bash -c 'run "{}"' <<RUNS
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
