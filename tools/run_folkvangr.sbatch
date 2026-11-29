#!/bin/bash
#SBATCH --job-name=cantatas_1b_folkvangr
#SBATCH --account=chackoge-ic
#SBATCH --partition=folkvangr
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=450G
#SBATCH --time=7-00:00:00
#SBATCH --output=cantatas_folkvangr_%j.out
#
# Single-node 128-core OpenMP launch on folkvangr (ccc0417).
# Keep checkpoint_dir and outputs on /scratch (not /projects) for 1B runs.
# Ensure num_processors=128 in your config.ini matches --cpus-per-task.

CONFIG=${CONFIG:-$SLURM_SUBMIT_DIR/config.ini}
ABM=${ABM:-/projects/illinois/eng/cs/chackoge/illinoiscomputes/abm/cantatas/cantatas_opt/build/bin/abm}

module purge
module load gcc/13.3.0 openmpi/5.0.1-gcc-13.3.0

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

if [ -z "${SLURM_JOB_END_TIME:-}" ]; then
  export CANTATAS_DEADLINE_EPOCH=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)
fi

"$ABM" --config "$CONFIG" --resume auto
