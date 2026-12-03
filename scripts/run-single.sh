#!/bin/bash

#SBATCH -A m5031_g
#SBATCH -J stft-single
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 24:00:00
#SBATCH -n 1
#SBATCH --gpus-per-task=1
#SBATCH --image=nersc/pytorch:25.06.01
#SBATCH --module=gpu,nccl-plugin

#SBATCH -o /pscratch/sd/a/atrupe/StFT/slurm/stft-single-%j.out
#SBATCH -e /pscratch/sd/a/atrupe/StFT/slurm/stft-single-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=adamrupe@lbl.gov

set -euo pipefail

srun --cpu-bind=cores shifter python /pscratch/sd/a/atrupe/StFT/train.py --config-name compare_single