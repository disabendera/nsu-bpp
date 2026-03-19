#include <mpi.h>
#include <time.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

using std::cout;
using std::vector;

inline double &at(vector<double> &m, int cols, int i, int j) {
    return m[static_cast<size_t>(i) * cols + j];
}

inline const double &at(const vector<double> &m, int cols, int i, int j) {
    return m[static_cast<size_t>(i) * cols + j];
}

double seconds_since(const timespec &t0, const timespec &t1) {
    return static_cast<double>(t1.tv_sec - t0.tv_sec) +
           static_cast<double>(t1.tv_nsec - t0.tv_nsec) * 1e-9;
}

int block_size(int total, int parts, int idx) {
    int base = total / parts;
    int rem = total % parts;
    return base + (idx < rem ? 1 : 0);
}

int block_offset(int total, int parts, int idx) {
    int base = total / parts;
    int rem = total % parts;
    return idx * base + std::min(idx, rem);
}

void fill_matrix_A(vector<double> &A, int n1, int n2) {
    for (int i = 0; i < n1; ++i) {
        for (int j = 0; j < n2; ++j) {
            at(A, n2, i, j) = static_cast<double>((i + 1) * 1000 + (j + 1));
        }
    }
}

void fill_matrix_B(vector<double> &B, int n2, int n3) {
    for (int i = 0; i < n2; ++i) {
        for (int j = 0; j < n3; ++j) {
            at(B, n3, i, j) = static_cast<double>((i + 1) + 0.01 * (j + 1));
        }
    }
}

void local_matmul(const vector<double> &A_local,
                  const vector<double> &B_local,
                  vector<double> &C_local,
                  int local_rows, int n2, int local_cols) {
    std::fill(C_local.begin(), C_local.end(), 0.0);

    for (int i = 0; i < local_rows; ++i) {
        for (int k = 0; k < n2; ++k) {
            double a = at(A_local, n2, i, k);
            for (int j = 0; j < local_cols; ++j) {
                at(C_local, local_cols, i, j) += a * at(B_local, local_cols, k, j);
            }
        }
    }
}

void unpack_C_block_to_global(const vector<double> &C_local,
                              vector<double> &C_global,
                              int n3,
                              int row_offset, int col_offset,
                              int local_rows, int local_cols) {
    for (int i = 0; i < local_rows; ++i) {
        for (int j = 0; j < local_cols; ++j) {
            at(C_global, n3, row_offset + i, col_offset + j) =
                at(C_local, local_cols, i, j);
        }
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int world_size = 0;
    int world_rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    if (argc < 6) {
        MPI_Finalize();
        return 1;
    }

    const int n1 = std::atoi(argv[1]);
    const int n2 = std::atoi(argv[2]);
    const int n3 = std::atoi(argv[3]);
    const int p1 = std::atoi(argv[4]);
    const int p2 = std::atoi(argv[5]);

    if (n1 <= 0 || n2 <= 0 || n3 <= 0 || p1 <= 0 || p2 <= 0) {
        MPI_Finalize();
        return 1;
    }

    if (world_size != p1 * p2) {
        MPI_Finalize();
        return 1;
    }

    int dims[2] = {p1, p2};
    int periods[2] = {0, 0};
    int reorder = 0;

    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, reorder, &cart_comm);

    int cart_rank = 0;
    MPI_Comm_rank(cart_comm, &cart_rank);

    int coords[2] = {0, 0};
    MPI_Cart_coords(cart_comm, cart_rank, 2, coords);

    int x = coords[0];
    int y = coords[1];

    MPI_Comm row_comm;
    {
        int remain_dims[2] = {0, 1};
        MPI_Cart_sub(cart_comm, remain_dims, &row_comm);
    }

    MPI_Comm col_comm;
    {
        int remain_dims[2] = {1, 0};
        MPI_Cart_sub(cart_comm, remain_dims, &col_comm);
    }

    const int local_rows = block_size(n1, p1, x);
    const int local_cols = block_size(n3, p2, y);
    const int row_off = block_offset(n1, p1, x);
    const int col_off = block_offset(n3, p2, y);

    vector<double> A_local(static_cast<size_t>(local_rows) * n2, 0.0);
    vector<double> B_local(static_cast<size_t>(n2) * local_cols, 0.0);
    vector<double> C_local(static_cast<size_t>(local_rows) * local_cols, 0.0);

    vector<double> A_global;
    vector<double> B_global;
    vector<double> C_global;

    if (world_rank == 0) {
        A_global.resize(static_cast<size_t>(n1) * n2);
        B_global.resize(static_cast<size_t>(n2) * n3);
        C_global.resize(static_cast<size_t>(n1) * n3, 0.0);

        fill_matrix_A(A_global, n1, n2);
        fill_matrix_B(B_global, n2, n3);
    }

    timespec t0{}, t1{};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    MPI_Barrier(cart_comm);

    if (world_rank == 0) {
        for (int i = 0; i < p1; ++i) {
            int rows_i = block_size(n1, p1, i);
            int row_offset_i = block_offset(n1, p1, i);

            int dest_coords[2] = {i, 0};
            int dest_rank = 0;
            MPI_Cart_rank(cart_comm, dest_coords, &dest_rank);

            const double *src_ptr =
                A_global.data() + static_cast<size_t>(row_offset_i) * n2;

            if (dest_rank == 0) {
                std::memcpy(A_local.data(), src_ptr,
                            static_cast<size_t>(rows_i) * n2 * sizeof(double));
            } else {
                MPI_Send(src_ptr, rows_i * n2, MPI_DOUBLE, dest_rank, 100, cart_comm);
            }
        }
    } else if (y == 0) {
        MPI_Recv(A_local.data(), local_rows * n2, MPI_DOUBLE, 0, 100, cart_comm,
                 MPI_STATUS_IGNORE);
    }

    if (world_rank == 0) {
        for (int j = 0; j < p2; ++j) {
            int cols_j = block_size(n3, p2, j);
            int col_offset_j = block_offset(n3, p2, j);

            int dest_coords[2] = {0, j};
            int dest_rank = 0;
            MPI_Cart_rank(cart_comm, dest_coords, &dest_rank);

            MPI_Datatype b_vector_type;
            MPI_Datatype b_resized_type;

            MPI_Type_vector(n2, cols_j, n3, MPI_DOUBLE, &b_vector_type);

            MPI_Type_create_resized(
                b_vector_type,
                0,
                static_cast<MPI_Aint>(cols_j) * sizeof(double),
                &b_resized_type
            );

            MPI_Type_commit(&b_resized_type);

            const double *src_ptr = B_global.data() + col_offset_j;

            if (dest_rank == 0) {
                MPI_Sendrecv(src_ptr, 1, b_resized_type, 0, 200,
                             B_local.data(), n2 * cols_j, MPI_DOUBLE, 0, 200,
                             cart_comm, MPI_STATUS_IGNORE);
            } else {
                MPI_Send(src_ptr, 1, b_resized_type, dest_rank, 200, cart_comm);
            }

            MPI_Type_free(&b_resized_type);
            MPI_Type_free(&b_vector_type);
        }
    } else if (x == 0) {
        MPI_Recv(B_local.data(), n2 * local_cols, MPI_DOUBLE, 0, 200, cart_comm,
                 MPI_STATUS_IGNORE);
    }

    MPI_Bcast(A_local.data(), local_rows * n2, MPI_DOUBLE, 0, row_comm);

    MPI_Bcast(B_local.data(), n2 * local_cols, MPI_DOUBLE, 0, col_comm);

    local_matmul(A_local, B_local, C_local, local_rows, n2, local_cols);

    if (world_rank == 0) {
        unpack_C_block_to_global(C_local, C_global, n3, row_off, col_off,
                                 local_rows, local_cols);

        for (int src_rank = 1; src_rank < world_size; ++src_rank) {
            int src_coords[2] = {0, 0};
            MPI_Cart_coords(cart_comm, src_rank, 2, src_coords);

            int sx = src_coords[0];
            int sy = src_coords[1];

            int rows_s = block_size(n1, p1, sx);
            int cols_s = block_size(n3, p2, sy);
            int row_off_s = block_offset(n1, p1, sx);
            int col_off_s = block_offset(n3, p2, sy);

            vector<double> recv_buf(static_cast<size_t>(rows_s) * cols_s);
            MPI_Recv(recv_buf.data(), rows_s * cols_s, MPI_DOUBLE,
                     src_rank, 300, cart_comm, MPI_STATUS_IGNORE);

            unpack_C_block_to_global(recv_buf, C_global, n3,
                                     row_off_s, col_off_s, rows_s, cols_s);
        }
    } else {
        MPI_Send(C_local.data(), local_rows * local_cols, MPI_DOUBLE,
                 0, 300, cart_comm);
    }

    MPI_Barrier(cart_comm);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    const double elapsed = seconds_since(t0, t1);

    if (world_rank == 0) {
        cout << "Time: " << elapsed << " sec\n";
    }

    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);
    MPI_Comm_free(&cart_comm);

    MPI_Finalize();
    return 0;
}