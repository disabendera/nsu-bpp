#!/bin/bash
#PBS -l walltime=00:10:00
#PBS -l select=1:ncpus=1
#PBS -m n

cd $PBS_O_WORKDIR

echo "Running ./default ..."
./default
