#!/bin/bash
set -e

# Number of MPI processes from environment variable (default 4)
NPROCS="${GOL_NUM_MPI_PROCS:-4}"

# Run headless from /scratch so input/output files live in the mounted folder.
# OpenMPI refuses to run as root by default in containers, so allow it.
exec mpirun --allow-run-as-root --oversubscribe -np "$NPROCS" \
    /app/build/game_of_life --no-gui "$@"
