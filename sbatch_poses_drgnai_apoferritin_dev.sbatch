#!/bin/bash

#SBATCH -J cryogan          # Job name
#SBATCH -p gpu-a100-dev         # Queue (partition) name
#SBATCH -N 1                # Total # of nodes (must be 1 for serial)
#SBATCH -n 1                # Total # of mpi tasks (should be 1 for serial)
#SBATCH -t 2:00:00          # Run time (hh:mm:ss)
#SBATCH -A CCR25018         # Project/Allocation name

module purge 
module load gcc/13.2.0
module load cuda/12.2

export CUDA_HOME=/opt/apps/cuda/11.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

CONDA_BASE="$SCRATCH/anaconda3"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate /scratch/10785/nidhinthomas/conda_envs/drgnai

echo "--- Environment Verification ---"
echo "Which nvcc: $(which nvcc)"
echo "CUDA_HOME: $CUDA_HOME"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "Python executable: $(which python)"
echo "------------------------------"

WORKDIR=./Results/Apoferritin/

cryodrgn parse_pose_star ../EMPIAR_10424_apoferritin/bin4_job023/particles.star -o ./Datasets/Apoferritin/pose.pkl

drgnai setup "$WORKDIR" \
      --particles particle_stack_list.txt \
      --ctf ./Datasets/Apoferritin/ctf_new.pkl \
      --pose ./Datasets/Apoferritin/pose.pkl \
      --capture-setup spa \
      --reconstruction-type homo \
      --conf-estimation autodecoder \
      --pose-estimation abinit \
      --cfgs 'epochs_sgd=250' 'no_trans=True' 'group=O' 'order=4' 'axis=[1, 0, 0]' 'enforce=loss' 'softmin_tau=1.0'

drgnai train "$WORKDIR" --multigpu
