#!/bin/bash

> omp_reduction_2nd_no_opt.out
for nthreads in 1 2 4 8 16 32 64; do
     export OMP_NUM_THREADS=$nthreads
     export GOMP_CPU_AFFINITY="0-$(($nthreads - 1)):1"
     ./kmeans_omp_reduction -c 4 -s 256 -n 1 -t 0.001 -l 10 >> omp_reduction_2nd_no_opt.out
done
