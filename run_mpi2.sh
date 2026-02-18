#!/bin/bash
#PBS -l walltime=00:15:00
#PBS -l select=1:ncpus=1:mpiprocs=1
#PBS -m n
cd $PBS_O_WORKDIR
echo "mpi1: 1 node, np=1"
mpirun -machinefile $PBS_NODEFILE -np 1 ./mpi1
