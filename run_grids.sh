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

OUT="grids_results.txt"
: > "$OUT"

N=4096

for GRID in "1 16" "2 8" "4 4" "8 2" "16 1"
do
  set -- $GRID
  P1=$1
  P2=$2

  echo "===== Grid=${P1}x${P2}, N=$N =====" | tee -a "$OUT"
  for REP in 1 2 3
  do
    echo "Run $REP" | tee -a "$OUT"
    mpirun -machinefile "$PBS_NODEFILE" -np "$MPI_NP" ./lab3 "$N" "$N" "$N" "$P1" "$P2" | tee -a "$OUT"
  done
  echo | tee -a "$OUT"
done