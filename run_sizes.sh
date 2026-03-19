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

OUT="sizes_results.txt"
: > "$OUT"

for N in 1024 2048 3072 4096 5120
do
  echo "===== N=$N =====" | tee -a "$OUT"
  mpirun -machinefile "$PBS_NODEFILE" -np "$MPI_NP" ./lab3 "$N" "$N" "$N" 4 4 | tee -a "$OUT"
  echo | tee -a "$OUT"
done