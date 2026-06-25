#!/bin/bash

#SBATCH -p normal
#SBATCH --qos gpu_batch
#SBATCH --gres=gpu:1
#SBATCH --job-name="yolo_hunter"
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=slurm_yolo_%j.log

echo "Starting SLURM job..."
echo "Assigned node: $(hostname)"
echo "-----------------------------------------------"
nvidia-smi
echo "-----------------------------------------------"

# Move to the project directory on the cluster.
cd /data/02/up202208591/VC/VC-PROJ

# Activate the Conda environment.
source /data/02/up202208591/miniconda3/bin/activate tese_chips

# Launch the YOLO training job.
python train_phase1_yolo.py

echo "Training finished successfully."
