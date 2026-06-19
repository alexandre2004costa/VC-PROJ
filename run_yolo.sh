#!/bin/bash

#SBATCH -p normal                      
#SBATCH --qos gpu_batch                
#SBATCH --gres=gpu:1                   
#SBATCH --job-name="yolo_hunter"       
#SBATCH --time=12:00:00                
#SBATCH --cpus-per-task=8              
#SBATCH --mem=16G                      
#SBATCH --output=slurm_yolo_%j.log     

echo "A iniciar o trabalho SLURM..."
echo "Node atribuído: $(hostname)"
echo "-----------------------------------------------"
nvidia-smi
echo "-----------------------------------------------"

# 1. Ir para a pasta correta (onde está o código no cluster)
cd /data/02/up202208591/VC/VC-PROJ

# 2. Ativar o teu ambiente Conda
source /data/02/up202208591/miniconda3/bin/activate tese_chips

# 3. Correr o caçador de bolas!
python train_phase1_yolo.py

echo "Treino finalizado com sucesso!"