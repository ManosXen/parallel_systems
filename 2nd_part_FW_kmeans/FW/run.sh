#!/bin/bash

## Give the Job a descriptive name
#PBS -N run_fw

## Output and error files
#PBS -o run_fw.out
#PBS -e run_fw.err

## How many machines should we get? 
#PBS -l nodes=1:ppn=8

##How long should the job run for?
#PBS -l walltime=00:10:00

## Start 
## Run make in the src folder (modify properly)

> run_fw.out

for nthreads in 1 2 4 8 16 32 64; do
    for size in 1024 2048 4096; do
        export OMP_NUM_THREADS=$nthreads
        ##export GOMP_CPU_AFFINITY="0-$(($nthreads - 1)):1"
        ./fw_sr $size 16 >> run_fw.out
    done
done

##./fw <SIZE>
## ./fw_sr <SIZE> <BSIZE>
## ./fw_tiled <SIZE> <BSIZE>
