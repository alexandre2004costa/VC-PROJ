#!/bin/bash

#SBATCH -p normal                      
#SBATCH --qos gpu_batch                
#SBATCH --gres=gpu:1                   
#SBATCH --job-name="resnet_counter"       
#SBATCH --time=02:00:00                
#SBATCH --cpus-per-task=4              
#SBATCH --mem=16G                      
#SBATCH --output=slurm_task2_%j.log     

cd /data/02/up202208591/VC/VC-PROJ
source /data/02/up202208591/miniconda3/bin/activate tese_chips

python train_task2_cnn.py