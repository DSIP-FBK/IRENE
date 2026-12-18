#!/bin/bash
# Slurm job for one of the paper's training runs. Adapt the #SBATCH lines to your cluster.
#
#   sbatch scripts/train.sh experiment                  # IRENE
#   sbatch scripts/train.sh gan_experiment              # IRENE-GAN
#   sbatch scripts/train.sh gan_rapsd_experiment path/to/irene-gan-training.ckpt
#
# A run that hits the time limit is continued with
#   sbatch scripts/train.sh <experiment> path/to/last/checkpoint.ckpt
#
#SBATCH --job-name=irene
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=6-00:00:00
#SBATCH --output=logs/slurm-%j.out

set -euo pipefail
EXPERIMENT=${1:-experiment}
CHECKPOINT=${2:-}

ARGS=(--config "config:${EXPERIMENT}")
if [ -n "$CHECKPOINT" ]; then
    ARGS+=(--config "set:checkpoint_path=\"${CHECKPOINT}\"")
fi

uv run python -m convgru_ensemble.train "${ARGS[@]}" "${@:3}"
