#!/bin/bash
#PBS -l walltime=00:10:00
#PBS -l select=1:ncpus=8:mpiprocs=8
#PBS -m n

cd $PBS_O_WORKDIR

MPI_NP=$(wc -l $PBS_NODEFILE | awk '{ print $1 }')

echo "Running ./mpi1 with $MPI_NP MPI processes ..."
mpirun -machinefile $PBS_NODEFILE -np $MPI_NP ./mpi1
