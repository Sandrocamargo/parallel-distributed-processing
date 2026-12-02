rm -f resultados_mpi.csv

for np in $(seq 1 12); do
  for run in $(seq 1 15); do
    RUN_ID=$run mpirun -np $np python3 analise_mpi_sudoku.py
  done
done

python3 analise_mpi_sudoku.py
