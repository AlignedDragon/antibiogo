# Shared by the job files. Everything here is on scratch, where files are deleted after 15 days;
# requirements-torch.txt and requirements-tf.txt list what the two Python environments need.
source /etc/profile
module load stack/2024-06 python/3.12.8 cuda/12.8.0
export SCRATCH_DIR=/cluster/scratch/msayfiddinov
export PYTHON=$SCRATCH_DIR/envs/torch/bin/python RUNS=$SCRATCH_DIR/antibiogo_runs
export HF_HOME=$SCRATCH_DIR/hf_timm HF_HUB_OFFLINE=1

# One training run with a log of its own: run "NAME train.py-options". COMMON holds options for all runs.
run() {
    $PYTHON train.py --out "$OUT" $COMMON --name $1 > "$OUT/${1%% *}.log" 2>&1 || { echo "FAILED $1"; return 1; }
}
export -f run
