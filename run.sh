#!/bin/bash
#PBS -l walltime=00:20:00
#PBS -l select=2:ncpus=8:mpiprocs=8
#PBS -m n

cd $PBS_O_WORKDIR

MPI_NP=$(wc -l < $PBS_NODEFILE)

echo "MPI_NP=$MPI_NP"
cat $PBS_NODEFILE
echo

mpirun -machinefile $PBS_NODEFILE -np $MPI_NP ./lab4_mpe 330 330 330 1e-8