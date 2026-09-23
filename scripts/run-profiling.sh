#!/bin/bash

#SBATCH -A m5031_g
#SBATCH -J stft-profiling
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 24:00:00
#SBATCH -N 8
#SBATCH --signal=USR1@360
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --image=nersc/pytorch:25.06.01
#SBATCH --module=gpu,nccl-plugin
#SBATCH -o /pscratch/sd/a/atrupe/StFT/slurm/stft-profiling-%j.out
#SBATCH -e /pscratch/sd/a/atrupe/StFT/slurm/stft-profiling-%j.err
#SBATCH --mail-type=END,FAIL,REQUEUE
#SBATCH --mail-user=adamrupe@lbl.gov

export OMP_NUM_THREADS=8
export MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="${MASTER_PORT:-$((10000 + SLURM_JOB_ID % 50000))}"

# export WANDB_MODE="disabled"

# One report per job attempt, written to scratch. nsys must be available
# inside the Shifter image used by the worker.
export PROFILE_OUTPUT="${PROFILE_OUTPUT:-${SCRATCH}/stft-profiles/job-${SLURM_JOB_ID}-restart-${SLURM_RESTART_COUNT:-0}-rank0}"
mkdir -p "$(dirname "$PROFILE_OUTPUT")" || exit 1

# Extra arguments are Hydra overrides, e.g. ++profiling.stop_after_capture=true.
srun --cpu-bind=cores shifter bash -c '
    unset NCCL_CROSS_NIC
    if [ "$SLURM_PROCID" = 0 ]; then
        exec nsys profile --trace=cuda,nvtx,osrt,cublas --sample=none --cpuctxsw=none \
            --capture-range=cudaProfilerApi --capture-range-end=stop \
            --output="$PROFILE_OUTPUT" python "$@"
    fi
    exec python "$@"
' bash /pscratch/sd/a/atrupe/StFT/train.py --config-name profile_ddp 
