#include <mpi.h>
#include <stdlib.h>
#include <float.h>
#include <stdio.h>

// Function to map a 1D index into a 3D process grid and return the process rank that owns that index.
// L: 1D index; nx, ny, nz: dimensions of the global grid;
// px, py, pz: dimensions of the process grid.
static inline int getProcessRankFrom1DIndex(int L, int nx, int ny, int nz, int px, int py, int pz)
{
    // Convert the 1D index L into 3D coordinates (i,j,k) in the global grid.
    int i = L % nx;
    int j = (L / nx) % ny;
    int k = L / (nx * ny);
    
    // Determine the block sizes (i.e. local subdomain sizes) for each process.
    int block_x = nx / px, block_y = ny / py, block_z = nz / pz;
    
    // Determine the process coordinates (proc_x, proc_y, proc_z) that own index (i,j,k)
    int proc_x = i / block_x;
    int proc_y = j / block_y;
    int proc_z = k / block_z;
    
    // Calculate the process rank based on the process grid layout.
    return (proc_z * py + proc_y) * px + proc_x;
}

int main(int argc, char** argv) {
    // Initialize the MPI environment.
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Start timer for the entire operation.
    double time1 = MPI_Wtime();

    // Check for the proper number of command-line arguments.
    if (argc != 10) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s <input> PX PY PZ NX NY NZ NC <output>\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Parse input arguments.
    char *input_file = argv[1];
    int PX = atoi(argv[2]), PY = atoi(argv[3]), PZ = atoi(argv[4]);
    int NX = atoi(argv[5]), NY = atoi(argv[6]), NZ = atoi(argv[7]);
    int NC = atoi(argv[8]);           // Number of channels (or components) per data element.
    int total = NX * NY * NZ;         // Total number of grid elements.
    char *output_file = argv[9];

    // Ensure the product of process grid dimensions equals the number of processes.
    if (PX * PY * PZ != size) {
        if (rank == 0)
            fprintf(stderr, "Error: PX*PY*PZ must equal the number of processes\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Arrays to store global minimum and maximum for each channel.
    float global_min[NC], global_max[NC];
    // Arrays to store counts of local minima and maxima for each channel.
    int local_min[NC], local_max[NC];
    for (int i = 0; i < NC; i++) {
        local_min[i] = local_max[i] = 0;
        global_min[i] = FLT_MAX;    // Initialize to maximum possible float value.
        global_max[i] = -FLT_MAX;   // Initialize to minimum possible float value.
    }

    // Array to keep track of positions in the global array for each process.
    int location[size];

    // Determine the 3D coordinate of this process in the process grid.
    int coords[3];
    coords[0] = rank % PX;
    coords[1] = (rank / PX) % PY;
    coords[2] = rank / (PX * PY);

    // Determine local subdomain dimensions.
    int x = NX / PX, y = NY / PY, z = NZ / PZ;

    // Split processes into subgroups:
    // Subgroup size will be PX * PY, creating a subgroup for each Z-layer.
    int subgroup_size = PX * PY;
    MPI_Comm reader_comm, subgroup_comm;

    // Identify "reader" processes: one per subgroup (every subgroup's first rank)
    int is_reader = (rank % subgroup_size == 0);
    MPI_Comm_split(MPI_COMM_WORLD, is_reader ? 1 : MPI_UNDEFINED, rank, &reader_comm);

    // Split into subgroups so that processes with the same z-layer (subgroup id) communicate together.
    int subgroup_id = rank / subgroup_size;
    MPI_Comm_split(MPI_COMM_WORLD, subgroup_id, rank, &subgroup_comm);

    // Initialize variables for file reading.
    MPI_Offset total_floats = 0;
    int per_process_count = 0; // not used further in the code

    // Allocate memory for storing the portion of the data that this process will receive.
    float *recvarr = malloc((total/size) * NC * sizeof(float));

    // Reader processes handle file input.
    if (is_reader)
    {
        MPI_File fh;
        // Open the input file in read-only mode using the reader communicator.
        MPI_File_open(reader_comm, input_file, MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);

        // Get the total file size in bytes.
        MPI_Offset file_size;
        MPI_File_get_size(fh, &file_size);
        // Calculate total number of floats in the file.
        total_floats = file_size / sizeof(float);

        // Divide the file into chunks across the PZ reader processes.
        MPI_Offset per_reader_count = total_floats / PZ;
        // Calculate the offset for this reader's chunk based on its subgroup.
        MPI_Offset reader_offset = subgroup_id * per_reader_count;

        // Allocate buffers for reading data.
        float *reader_buffer = malloc(per_reader_count * sizeof(float));
        float *array = malloc(per_reader_count * sizeof(float));

        // Set the file view, starting at the computed offset.
        MPI_File_set_view(fh, reader_offset * sizeof(float), MPI_FLOAT, MPI_FLOAT, "native", MPI_INFO_NULL);
        // Read the designated chunk from the file.
        MPI_File_read_all(fh, reader_buffer, per_reader_count, MPI_FLOAT, MPI_STATUS_IGNORE);
        // Close the file.
        MPI_File_close(&fh);

        // Array to keep track of data locations for each process in the subgroup.
        int locations[PX*PY];
        // Initialize the locations for each process.
        for(int i = 0; i < PX*PY; i++)
            locations[i] = i * (total / size);

        // Rearrange data from the reader buffer to match the global distribution.
        for(int i = 0; i < per_reader_count/NC; i++)
        {
            // Determine which process should receive this data element.
            int r = getProcessRankFrom1DIndex(i, NX, NY, NZ/PZ, PX, PY, 1);
            // Use the location array to determine the target index in the output array.
            int target = locations[r]++;
            // Copy each channel/component of the data.
            for(int ct = 0; ct < NC; ct++)
                array[target*NC + ct] = reader_buffer[i*NC + ct];
        }

        // Scatter the rearranged array to each process in the subgroup.
        MPI_Scatter(array, (total / size) * NC, MPI_FLOAT, recvarr,
                    (total / size) * NC, MPI_FLOAT, 0, subgroup_comm);

        // Free temporary buffers.
        free(reader_buffer);
        free(array);
    }
    else
        // Non-reader processes participate in the scatter using a dummy send buffer.
        MPI_Scatter(NULL, 0, MPI_FLOAT, recvarr,
                    (total / size) * NC, MPI_FLOAT, 0, subgroup_comm);

    // Allocate pointers for receiving boundary data from neighboring processes.
    float *x_minus_recv = NULL, *y_minus_recv = NULL, *z_minus_recv = NULL;
    float *x_plus_recv  = NULL, *y_plus_recv  = NULL, *z_plus_recv  = NULL;

    // Create arrays to hold MPI requests and statuses for non-blocking communication.
    MPI_Request request[12];
    MPI_Status status[12];
    int req = 0;

    // --- X-direction communication ---
    // Send and receive boundary data to/from the neighbor in the +X direction.
    if (coords[0] != PX - 1) {
        // Allocate buffer for receiving data from the right neighbor.
        x_plus_recv = (float *)malloc(y * z * NC * sizeof(float));
        
        // Create a derived MPI datatype to send a column slice from the local data.
        MPI_Datatype x_send_type;
        MPI_Type_vector(y * z, NC, x * NC, MPI_FLOAT, &x_send_type);
        MPI_Type_commit(&x_send_type);
        
        // Non-blocking send: Send the last column slice from this process.
        MPI_Isend(recvarr + (x - 1) * NC, 1, x_send_type, rank + 1, 0, MPI_COMM_WORLD, &request[req++]);
        // Non-blocking receive: Receive the first column slice from the right neighbor.
        MPI_Irecv(x_plus_recv, y * z * NC, MPI_FLOAT, rank + 1, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Type_free(&x_send_type);
    }
    // Send and receive boundary data to/from the neighbor in the -X direction.
    if (coords[0] != 0) {
        x_minus_recv = (float *)malloc(y * z * NC * sizeof(float));
        MPI_Datatype x_send_type;
        MPI_Type_vector(y * z, NC, x * NC, MPI_FLOAT, &x_send_type);
        MPI_Type_commit(&x_send_type);
        MPI_Isend(recvarr, 1, x_send_type, rank - 1, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Irecv(x_minus_recv, y * z * NC, MPI_FLOAT, rank - 1, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Type_free(&x_send_type);
    }

    // --- Y-direction communication ---
    // Communicate with neighbors along the Y axis.
    if (coords[1] != PY - 1) {
        // Allocate buffer for the top neighbor's data.
        y_plus_recv = (float *)malloc(x * z * NC * sizeof(float));
        MPI_Datatype y_send_type;
        MPI_Type_vector(z, x * NC, x * y * NC, MPI_FLOAT, &y_send_type);
        MPI_Type_commit(&y_send_type);
        // Send the last row (along Y) from the local subdomain.
        MPI_Isend(recvarr + (y - 1) * x * NC, 1, y_send_type, rank + PX, 0, MPI_COMM_WORLD, &request[req++]);
        // Receive the first row from the top neighbor.
        MPI_Irecv(y_plus_recv, x * z * NC, MPI_FLOAT, rank + PX, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Type_free(&y_send_type);
    }
    if (coords[1] != 0) {
        // Allocate buffer for the bottom neighbor's data.
        y_minus_recv = (float *)malloc(x * z * NC * sizeof(float));
        MPI_Datatype y_send_type;
        MPI_Type_vector(z, x * NC, x * y * NC, MPI_FLOAT, &y_send_type);
        MPI_Type_commit(&y_send_type);
        MPI_Isend(recvarr, 1, y_send_type, rank - PX, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Irecv(y_minus_recv, x * z * NC, MPI_FLOAT, rank - PX, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Type_free(&y_send_type);
    }

    // --- Z-direction communication ---
    // Communicate with neighbors along the Z axis.
    if (coords[2] != PZ - 1) {
        // Allocate buffer for the front neighbor's data.
        z_plus_recv = (float *)malloc(x * y * NC * sizeof(float));
        MPI_Datatype z_send_type;
        // Create datatype covering the full layer in the z-direction.
        MPI_Type_contiguous(x * y * NC, MPI_FLOAT, &z_send_type);
        MPI_Type_commit(&z_send_type);
        MPI_Isend(recvarr + (z - 1) * x * y * NC, 1, z_send_type, rank + PX * PY, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Irecv(z_plus_recv, x * y * NC, MPI_FLOAT, rank + PX * PY, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Type_free(&z_send_type);
    }
    if (coords[2] != 0) {
        // Allocate buffer for the back neighbor's data.
        z_minus_recv = (float *)malloc(x * y * NC * sizeof(float));
        MPI_Datatype z_send_type;
        MPI_Type_contiguous(x * y * NC, MPI_FLOAT, &z_send_type);
        MPI_Type_commit(&z_send_type);
        MPI_Isend(recvarr, 1, z_send_type, rank - PX * PY, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Irecv(z_minus_recv, x * y * NC, MPI_FLOAT, rank - PX * PY, 0, MPI_COMM_WORLD, &request[req++]);
        MPI_Type_free(&z_send_type);
    }

    // Wait for all non-blocking communications to complete.
    MPI_Waitall(req, request, status);

    // Record time after reading and communication are complete.
    double time2 = MPI_Wtime();

    // --- Processing local subdomain ---
    // Loop over each element of the local subdomain.
    for (int k = 0; k < z; k++) {
        for (int j = 0; j < y; j++) {
            for (int i = 0; i < x; i++) {
                int idx = i + j * x + k * x * y; // Linear index in the local subdomain.
                for (int ct = 0; ct < NC; ct++) {

                    float val = recvarr[idx * NC + ct];

                    // Update global min and max (local reduction).
                    if (val < global_min[ct]) global_min[ct] = val;
                    if (val > global_max[ct]) global_max[ct] = val;

                    // Assume current value is both a local minimum and maximum.
                    int is_min = 1, is_max = 1;

                    // --- Check left neighbor ---
                    if (i == 0 && coords[0] != 0)
                    {
                        // If on the boundary, use data received from the left neighbor.
                        if(val >= x_minus_recv[(y * k + j) * NC + ct]) is_min = 0;
                        if(val <= x_minus_recv[(y * k + j) * NC + ct]) is_max = 0;
                    }
                    else if(i != 0)
                    {
                        // Otherwise, check the left element in the local array.
                        if(val >= recvarr[(idx - 1) * NC + ct]) is_min = 0;
                        if(val <= recvarr[(idx - 1) * NC + ct]) is_max = 0;
                    }

                    // --- Check right neighbor ---
                    if (i == x - 1 && coords[0] != PX - 1)
                    {
                        if(val >= x_plus_recv[(y * k + j) * NC + ct]) is_min = 0;
                        if(val <= x_plus_recv[(y * k + j) * NC + ct]) is_max = 0;
                    }
                    else if(i != x - 1)
                    {
                        if(val >= recvarr[(idx + 1) * NC + ct]) is_min = 0;
                        if(val <= recvarr[(idx + 1) * NC + ct]) is_max = 0;
                    }

                    // --- Check bottom neighbor ---
                    if (j == 0 && coords[1] != 0)
                    {
                        if(val >= y_minus_recv[(k * x + i) * NC + ct]) is_min = 0;
                        if(val <= y_minus_recv[(k * x + i) * NC + ct]) is_max = 0;
                    }
                    else if(j != 0)
                    {
                        if(val >= recvarr[(idx - x) * NC + ct]) is_min = 0;
                        if(val <= recvarr[(idx - x) * NC + ct]) is_max = 0;
                    }

                    // --- Check top neighbor ---
                    if (j == y - 1 && coords[1] != PY - 1)
                    {
                        if(val >= y_plus_recv[(k * x + i) * NC + ct]) is_min = 0;
                        if(val <= y_plus_recv[(k * x + i) * NC + ct]) is_max = 0;
                    }
                    else if(j != y - 1)
                    {
                        if(val >= recvarr[(idx + x) * NC + ct]) is_min = 0;
                        if(val <= recvarr[(idx + x) * NC + ct]) is_max = 0;
                    }

                    // --- Check back neighbor ---
                    if (k == 0 && coords[2] != 0)
                    {
                        if(val >= z_minus_recv[(x * j + i) * NC + ct]) is_min = 0;
                        if(val <= z_minus_recv[(x * j + i) * NC + ct]) is_max = 0;
                    }
                    else if(k != 0)
                    {
                        if(val >= recvarr[(idx - x*y) * NC + ct]) is_min = 0;
                        if(val <= recvarr[(idx - x*y) * NC + ct]) is_max = 0;
                    }

                    // --- Check front neighbor ---
                    if (k == z - 1 && coords[2] != PZ - 1)
                    {
                        if(val >= z_plus_recv[(x * j + i) * NC + ct]) is_min = 0;
                        if(val <= z_plus_recv[(x * j + i) * NC + ct]) is_max = 0;
                    }
                    else if(k != z - 1)
                    {
                        if(val >= recvarr[(idx + x*y) * NC + ct]) is_min = 0;
                        if(val <= recvarr[(idx + x*y) * NC + ct]) is_max = 0;
                    }

                    // If value remains a minimum or maximum after neighbor comparisons, update local counters.
                    if (is_min) local_min[ct]++;
                    if (is_max) local_max[ct]++;
                }
            }
        }
    }

    // Record time after processing is complete.
    double time3 = MPI_Wtime();

    // Reduce the local minimum/maximum counts and global min/max values into the process with rank 0.
    int recv_local_min[NC], recv_local_max[NC];
    float recv_global_min[NC], recv_global_max[NC];
    MPI_Reduce(local_min, recv_local_min, NC, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_max, recv_local_max, NC, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(global_min, recv_global_min, NC, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(global_max, recv_global_max, NC, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);

    // Compute timing information.
    double max_total_time, total_time = time3 - time1;
    double max_main_time, main_time = time3 - time2;
    double max_read_time, read_time = time2 - time1;

    // Reduce to get the maximum times across all processes.
    MPI_Reduce(&read_time, &max_read_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&main_time, &max_main_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_time, &max_total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // On the root process, write the results to the output file.
    if (rank == 0)
    {
        FILE *fp = fopen(output_file, "w");
        if (fp == NULL)
        {
            printf("Error: Cannot open output file\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Write local min and max counts for each channel.
        for (int t = 0; t < NC; t++)
        {
            fprintf(fp, "(%d, %d)", recv_local_min[t], recv_local_max[t]);
            if (t < NC - 1)
                fprintf(fp, ", ");
        }
        fprintf(fp, "\n");

        // Write global minimum and maximum values for each channel.
        for (int t = 0; t < NC; t++)
        {
            fprintf(fp, "(%f, %f)", recv_global_min[t], recv_global_max[t]);
            if (t < NC - 1)
                fprintf(fp, ", ");
        }
        fprintf(fp, "\n");

        // Write timing information: read time, main processing time, and total time.
        fprintf(fp, "%lf, %lf, %lf\n", max_read_time, max_main_time, max_total_time);
        fclose(fp);
    }

    // Free all allocated buffers.
    free(recvarr);
    free(x_minus_recv); free(x_plus_recv);
    free(y_minus_recv); free(y_plus_recv);
    free(z_minus_recv); free(z_plus_recv);

    // Finalize the MPI environment.
    MPI_Finalize();
    return 0;
}