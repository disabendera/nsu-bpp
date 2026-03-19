#!/bin/bash
#PBS -l walltime=00:20:00
#PBS -l select=2:ncpus=8:mpiprocs=8
#PBS -m n

cd "$PBS_O_WORKDIR"

MPI_NP=$(wc -l "$PBS_NODEFILE" | awk '{print $1}')

echo "MPI processes: $MPI_NP"
echo "Nodefile:"
cat "$PBS_NODEFILE"
echo

rm -f lab3_mpe.clog2

mpirun -machinefile "$PBS_NODEFILE" -np "$MPI_NP" ./lab3_mpe 4096 4096 4096 4 4