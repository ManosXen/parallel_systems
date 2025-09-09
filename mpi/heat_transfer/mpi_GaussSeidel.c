#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>
#include "mpi.h"
#include "utils.h"

int main(int argc, char ** argv) {
    int rank,size;
    int global[2],local[2]; //global matrix dimensions and local matrix dimensions (2D-domain, 2D-subdomain)
    int global_padded[2];   //padded global matrix dimensions (if padding is not needed, global_padded=global)
    int grid[2];            //processor grid dimensions
    int i,j,t;
    int global_converged=0,converged=0; //flags for convergence, global and per process
    MPI_Datatype dummy;     //dummy datatype used to align user-defined datatypes in memory
    double omega;                       //relaxation factor - useless for Jacobi

    struct timeval tts,ttf,tcs,tcf;   //Timers: total-> tts,ttf, computation -> tcs,tcf
    double ttotal=0,tcomp=0,total_time,comp_time;

    double ** U, ** u_current, ** u_previous, ** swap; //Global matrix, local current and previous matrices, pointer to swap between current and previous


    MPI_Init(&argc,&argv);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);

    //----Read 2D-domain dimensions and process grid dimensions from stdin----//

    if (argc!=5) {
        fprintf(stderr,"Usage: mpirun .... ./exec X Y Px Py");
        exit(-1);
    }
    else {
        global[0]=atoi(argv[1]);
        global[1]=atoi(argv[2]);
        grid[0]=atoi(argv[3]);
        grid[1]=atoi(argv[4]);
    }

    //----Create 2D-cartesian communicator----//
        //----Usage of the cartesian communicator is optional----//

    MPI_Comm CART_COMM;         //CART_COMM: the new 2D-cartesian communicator
    int periods[2]={0,0};       //periods={0,0}: the 2D-grid is non-periodic
    int rank_grid[2];           //rank_grid: the position of each process on the new communicator

    MPI_Cart_create(MPI_COMM_WORLD,2,grid,periods,0,&CART_COMM);    //communicator creation
    MPI_Cart_coords(CART_COMM,rank,2,rank_grid);                        //rank mapping on the new communicator

    //----Compute local 2D-subdomain dimensions----//
    //----Test if the 2D-domain can be equally distributed to all processes----//
    //----If not, pad 2D-domain----//
    for (i=0;i<2;i++) {
        if (global[i]%grid[i]==0) {
            local[i]=global[i]/grid[i];
            global_padded[i]=global[i];
        }
        else {
            local[i]=(global[i]/grid[i])+1;
            global_padded[i]=local[i]*grid[i];
        }
    }

        //Initialization of omega
    omega=2.0/(1+sin(3.14/global[0]));

    //----Allocate global 2D-domain and initialize boundary values----//
    //----Rank 0 holds the global 2D-domain----//

    printf("Before allocation rank:%d\n", rank);
    U=allocate2d(global_padded[0],global_padded[1]);
    if (rank==0) {
        init2d(U,global[0],global[1]);
    }

    //----Allocate local 2D-subdomains u_current, u_previous----//
    //----Add a row/column on each size for ghost cells----//

    u_previous=allocate2d(local[0]+2,local[1]+2);
    u_current=allocate2d(local[0]+2,local[1]+2);

    //----Distribute global 2D-domain from rank 0 to all processes----//

        //----Appropriate datatypes are defined here----//
        /*****The usage of datatypes is optional*****/

    //----Datatype definition for the 2D-subdomain on the global matrix----//

    MPI_Datatype global_block;
    MPI_Type_vector(local[0],local[1],global_padded[1],MPI_DOUBLE,&dummy);
    MPI_Type_create_resized(dummy,0,sizeof(double),&global_block);
    MPI_Type_commit(&global_block);

    //----Datatype definition for the 2D-subdomain on the local matrix----//

    MPI_Datatype local_block;
    MPI_Type_vector(local[0],local[1],local[1]+2,MPI_DOUBLE,&dummy);
    MPI_Type_create_resized(dummy,0,sizeof(double),&local_block);
    MPI_Type_commit(&local_block);

    //----Rank 0 defines positions and counts of local blocks (2D-subdomains) on global matrix----//
    int * scatteroffset, * scattercounts;
    scatteroffset=(int*)malloc(size*sizeof(int));
    scattercounts=(int*)malloc(size*sizeof(int));
    if (rank==0) {

        for (i=0;i<grid[0];i++)
            for (j=0;j<grid[1];j++) {
                scattercounts[i*grid[1]+j]=1;
                scatteroffset[i*grid[1]+j]=(local[0]*local[1]*grid[1]*i+local[1]*j);
            }
    }


    //----Rank 0 scatters the global matrix----//

        //*************TODO*******************//

        /*Fill your code here*/
        printf("Before scatter rank: %d\n", rank);

        MPI_Scatterv(U[0], scattercounts, scatteroffset, global_block, &u_current[1][1], 1, local_block, 0, MPI_COMM_WORLD);
        MPI_Scatterv(U[0], scattercounts, scatteroffset, global_block, &u_previous[1][1], 1, local_block, 0, MPI_COMM_WORLD);

        /*Make sure u_current and u_previous are
                both initialized*/


        printf("After scatter rank: %d\n", rank);





     //************************************//


    if (rank==0)
        free2d(U);



        //----Define datatypes or allocate buffers for message passing----//

        //*************TODO*******************//
        MPI_Datatype row, column;

        MPI_Type_contiguous(local[1],MPI_DOUBLE,&dummy);
        MPI_Type_create_resized(dummy,0,sizeof(double),&row);
        MPI_Type_commit(&row);        
        
        MPI_Type_vector(local[0], 1, local[1]+2, MPI_DOUBLE,&dummy);
        MPI_Type_create_resized(dummy,0,sizeof(double),&column);
        MPI_Type_commit(&column);

        /*Fill your code here*/








        //************************************//


    //----Find the 4 neighbors with which a process exchanges messages----//

        //*************TODO*******************//
    int north, south, east, west;

        int test_rank[2];

        /*Fill your code here*/
        north = rank - grid[0];
        if(north<0) north=-1;

        south = rank + grid[0];
        if(south>=size) south=-1;
        
        east = rank + 1;
        if(east>=size) east =-1;
        else {
            MPI_Cart_coords(CART_COMM,east,2,test_rank);
            if(rank_grid[0]!=test_rank[0]) east=-1;
        }
        
        west = rank - 1;
        if(west<0) west =-1;
        else {
            MPI_Cart_coords(CART_COMM,west,2,test_rank);
            if(rank_grid[0]!=test_rank[0]) west=-1;        
        }
        /*Make sure you handle non-existing
                neighbors appropriately*/





        //************************************//



    //---Define the iteration ranges per process-----//
        //*************TODO*******************//

    int i_min,i_max,j_min,j_max;

    //internal proc
    i_min=1;
    j_min=1;

    i_max=local[0];
    j_max=local[1];

    //boundary proc

    if(north<0) i_min++;
    if(west<0) j_min++;

    if(south<0) i_max -= 1 + (global_padded[0]-global[0]); //handling padding
    if(east<0) j_max -= 1 + (global_padded[1]-global[1]); //handing padding

        /*Fill your code here*/


    struct timeval tcomstart,tcomfinish;
    double time_communication=0.0;

        /*Three types of ranges:
                -internal processes
                -boundary processes
                -boundary processes and padded global array
        */



    printf("Rank:%d Before Computation Core\n", rank);

    printf("Rank %d Neighbors: %d %d %d %d\n", rank, west, east, north,south);

        //************************************//




        //----Computational core----//
        gettimeofday(&tts, NULL);
    #ifdef TEST_CONV
    for (t=0;t<T && !global_converged;t++) {
    #endif
    #ifndef TEST_CONV
    #undef T
    #define T 256
    for (t=0;t<T;t++) {
    #endif


                //*************TODO*******************//
        
        swap=u_previous;
        u_previous=u_current;
        u_current=swap;        
        
        MPI_Request requests[8];
        int req_count=0;
        printf("Rank %d Start Transactions\n", rank);
        gettimeofday(&tcomstart, NULL);
        if(north>=0){
            MPI_Isend(&u_previous[1][1], 1, row, north, 0, MPI_COMM_WORLD, &requests[req_count++]);
            MPI_Irecv(&u_previous[0][1], 1, row, north, 0, MPI_COMM_WORLD, &requests[req_count++]);
        }

        if(south>=0){
            MPI_Isend(&u_previous[local[0]][1], 1, row, south, 0, MPI_COMM_WORLD, &requests[req_count++]);
            MPI_Irecv(&u_previous[local[0]+1][1], 1, row, south, 0, MPI_COMM_WORLD, &requests[req_count++]);
        }

        if(west>=0){
            MPI_Isend(&u_previous[1][1], 1, column, west, 0, MPI_COMM_WORLD, &requests[req_count++]);
            MPI_Irecv(&u_previous[0][0], 1, column, west, 0, MPI_COMM_WORLD, &requests[req_count++]);
        }

        if(east>=0){
            MPI_Isend(&u_previous[1][local[1]], 1, column, east, 0, MPI_COMM_WORLD, &requests[req_count++]);
            MPI_Irecv(&u_previous[0][local[1]+1], 1, column, east, 0, MPI_COMM_WORLD, &requests[req_count++]);
        }

        MPI_Waitall(req_count, requests, MPI_STATUSES_IGNORE);
        printf("Rank %d End Transactions\n", rank);

        gettimeofday(&tcomfinish, NULL);

        time_communication+=(tcomfinish.tv_sec-tcomstart.tv_sec)+(tcomfinish.tv_usec-tcomstart.tv_usec)*0.000001;

        gettimeofday(&tcs, NULL);

        int i,j;
        for (i=i_min;i<i_max;i++)
                for (j=j_min;j<j_max;j++)
                        u_current[i][j]=u_previous[i][j]+(u_current[i-1][j]+u_previous[i+1][j]+u_current[i][j-1]+u_previous[i][j+1]-4*u_previous[i][j])*omega/4.0;

        gettimeofday(&tcf, NULL);

        printf("Rank %d End Loop %d Computation\n", rank, t);

        tcomp+=(tcf.tv_sec-tcs.tv_sec)+(tcf.tv_usec-tcs.tv_usec)*0.000001;                
                /*Fill your code here*/


                /*Compute and Communicate*/

                /*Add appropriate timers for computation*/









                #ifdef TEST_CONV
        if (t%C==0) {
                        //*************TODO**************//
                        /*Test convergence*/
                converged=converge(u_previous,u_current,i_min,i_max,j_min,j_max);
            
                int convergance;

                MPI_Allreduce(converged, convergance, size, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

                global_converged = converged = size ? 1 : 0;

                }
                #endif


                //************************************//



    }
    gettimeofday(&ttf,NULL);

    ttotal=(ttf.tv_sec-tts.tv_sec)+(ttf.tv_usec-tts.tv_usec)*0.000001;

    printf("Rank %d After Computation Core\n", rank);

    MPI_Reduce(&ttotal,&total_time,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    MPI_Reduce(&tcomp,&comp_time,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);



    //----Rank 0 gathers local matrices back to the global matrix----//

    if (rank==0) {
            U=allocate2d(global_padded[0],global_padded[1]);
    }


        //*************TODO*******************//
    
    printf("Rank %d before Gather\n", rank);

    MPI_Gatherv(&u_current[1][1], 1, local_block, &U[0][0], scattercounts, scatteroffset, global_block, 0, MPI_COMM_WORLD);

        /*Fill your code here*/

    printf("Rank %d after Gather\n", rank);








     //************************************//





        //----Printing results----//

        //**************TODO: Change "Jacobi" to "GaussSeidelSOR" or "RedBlackSOR" for appropriate printing****************//
    if (rank==0) {
        printf("GaussSeidelSOR X %d Y %d Px %d Py %d Iter %d ComputationTime %lf TotalTime %lf midpoint %lf\n",global[0],global[1],grid[0],grid[1],t,comp_time,total_time,U[global[0]/2][global[1]/2]);

        #ifdef PRINT_RESULTS
        char * s=malloc(50*sizeof(char));
        sprintf(s,"resJacobiMPI_%dx%d_%dx%d",global[0],global[1],grid[0],grid[1]);
        fprint2d(s,U,global[0],global[1]);
        free(s);
        #endif

    }
    MPI_Finalize();
    return 0;
}
