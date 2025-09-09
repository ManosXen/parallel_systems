all: main

main: main.o kmeans.o file_io.o util.o
	mpicc -O3 -o main main.o kmeans.o file_io.o util.o -lm

main.o: main.c
	mpicc -O3 -c main.c -o main.o

kmeans.o: kmeans.c
	mpicc -O3 -c kmeans.c -o kmeans.o

file_io.o: file_io.c
	mpicc -O3 -c file_io.c -o file_io.o

util.o: util.c
	mpicc -O3 -c util.c -o util.o

clean:
	rm -f *.o main
