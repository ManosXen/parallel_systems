all: mpi_Jacobi

mpi_Jacobi: mpi_Jacobi.o utils.o
		mpicc -O3 -o mpi_Jacobi mpi_Jacobi.o utils.o -lm

mpi_Jacobi.o: mpi_Jacobi.c
		mpicc -O3 -c mpi_Jacobi.c -o mpi_Jacobi.o

utils.o: utils.c
		mpicc -O3 -c utils.c -o utils.o

clean:
		rm -f *.o mpi_Jacobi
