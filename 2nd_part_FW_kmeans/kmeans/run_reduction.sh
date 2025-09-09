#!/bin/bash

> omp_affinity.out

for nthreads in 1 2 4 8 16 32 64; do
     export OMP_NUM_THREADS=$nthreads
     export GOMP_CPU_AFFINITY="0-$(($nthreads - 1)):1"
     ./kmeans_seq -c 32 -s 256 -n 16 -t 0.001 -l 10 >> omp_affinity.out
done
