#include <mpi.h>
#include <time.h>

#include <algorithm>
#include <cstdlib>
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

    const int base_rows = n1 / p1;
    const int rem_rows  = n1 % p1;
    const int base_cols = n3 / p2;
    const int rem_cols  = n3 % p2;

    int dims[2] = {p1, p2};
    int periods[2] = {0, 0};
    int reorder = 0;

    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, reorder, &cart_comm);

    int cart_rank = 0;
    MPI_Comm_rank(cart_comm, &cart_rank);

    int coords[2] = {0, 0};
    MPI_Cart_coords(cart_comm, cart_rank, 2, coords);

    const int x = coords[0];
    const int y = coords[1];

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

    MPI_Comm roots_row_comm = MPI_COMM_NULL;
    MPI_Comm_split(cart_comm, (y == 0 ? 0 : MPI_UNDEFINED), x, &roots_row_comm);

    MPI_Comm roots_col_comm = MPI_COMM_NULL;
    MPI_Comm_split(cart_comm, (x == 0 ? 0 : MPI_UNDEFINED), y, &roots_col_comm);

    MPI_Comm roots_extra_col_comm = MPI_COMM_NULL;
    MPI_Comm_split(
        cart_comm,
        (x == 0 && y < rem_cols ? 0 : MPI_UNDEFINED),
        y,
        &roots_extra_col_comm
    );

    const int local_rows = block_size(n1, p1, x);
    const int local_cols = block_size(n3, p2, y);
    const int row_off    = block_offset(n1, p1, x);
    const int col_off    = block_offset(n3, p2, y);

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

    if (y == 0 && roots_row_comm != MPI_COMM_NULL) {
        int rr_rank = 0;
        MPI_Comm_rank(roots_row_comm, &rr_rank);

        vector<int> sendcountsA;
        vector<int> displsA;

        if (rr_rank == 0) {
            sendcountsA.resize(p1);
            displsA.resize(p1);
            for (int i = 0; i < p1; ++i) {
                sendcountsA[i] = block_size(n1, p1, i) * n2;
                displsA[i] = block_offset(n1, p1, i) * n2;
            }
        }

        MPI_Scatterv(
            rr_rank == 0 ? A_global.data() : nullptr,
            rr_rank == 0 ? sendcountsA.data() : nullptr,
            rr_rank == 0 ? displsA.data() : nullptr,
            MPI_DOUBLE,
            A_local.data(),
            local_rows * n2,
            MPI_DOUBLE,
            0,
            roots_row_comm
        );
    }

    MPI_Bcast(A_local.data(), local_rows * n2, MPI_DOUBLE, 0, row_comm);

    if (base_cols > 0 && x == 0 && roots_col_comm != MPI_COMM_NULL) {
        int rc_rank = 0;
        MPI_Comm_rank(roots_col_comm, &rc_rank);

        MPI_Datatype b_base_type;
        MPI_Datatype b_base_resized;

        MPI_Type_vector(n2, base_cols, n3, MPI_DOUBLE, &b_base_type);

        MPI_Type_create_resized(
            b_base_type,
            0,
            static_cast<MPI_Aint>(sizeof(double)),
            &b_base_resized
        );
        MPI_Type_commit(&b_base_resized);

        vector<int> sendcountsB;
        vector<int> displsB;

        if (rc_rank == 0) {
            sendcountsB.assign(p2, 1);
            displsB.resize(p2);
            for (int j = 0; j < p2; ++j) {
                displsB[j] = block_offset(n3, p2, j);
            }
        }

        MPI_Scatterv(
            rc_rank == 0 ? B_global.data() : nullptr,
            rc_rank == 0 ? sendcountsB.data() : nullptr,
            rc_rank == 0 ? displsB.data() : nullptr,
            b_base_resized,
            B_local.data(),
            n2 * base_cols,
            MPI_DOUBLE,
            0,
            roots_col_comm
        );

        MPI_Type_free(&b_base_resized);
        MPI_Type_free(&b_base_type);
    }

    if (rem_cols > 0 && x == 0 && y < rem_cols && roots_extra_col_comm != MPI_COMM_NULL) {
        int rec_rank = 0;
        MPI_Comm_rank(roots_extra_col_comm, &rec_rank);

        MPI_Datatype one_col_type;
        MPI_Datatype one_col_resized;

        MPI_Type_vector(n2, 1, n3, MPI_DOUBLE, &one_col_type);
        MPI_Type_create_resized(
            one_col_type,
            0,
            static_cast<MPI_Aint>(sizeof(double)),
            &one_col_resized
        );
        MPI_Type_commit(&one_col_resized);

        vector<int> sendcountsExtra;
        vector<int> displsExtra;
        vector<double> extra_col(static_cast<size_t>(n2), 0.0);

        if (rec_rank == 0) {
            sendcountsExtra.assign(rem_cols, 1);
            displsExtra.resize(rem_cols);
            for (int j = 0; j < rem_cols; ++j) {
                displsExtra[j] = block_offset(n3, p2, j) + base_cols;
            }
        }

        MPI_Scatterv(
            rec_rank == 0 ? B_global.data() : nullptr,
            rec_rank == 0 ? sendcountsExtra.data() : nullptr,
            rec_rank == 0 ? displsExtra.data() : nullptr,
            one_col_resized,
            extra_col.data(),
            n2,
            MPI_DOUBLE,
            0,
            roots_extra_col_comm
        );

        for (int i = 0; i < n2; ++i) {
            at(B_local, local_cols, i, base_cols) = extra_col[i];
        }

        MPI_Type_free(&one_col_resized);
        MPI_Type_free(&one_col_type);
    }

    MPI_Bcast(B_local.data(), n2 * local_cols, MPI_DOUBLE, 0, col_comm);

    local_matmul(A_local, B_local, C_local, local_rows, n2, local_cols);

    if (base_rows > 0 && base_cols > 0) {
        MPI_Datatype c_send_base_type;
        MPI_Datatype c_send_base_resized;

        MPI_Type_vector(base_rows, base_cols, local_cols, MPI_DOUBLE, &c_send_base_type);
        MPI_Type_create_resized(
            c_send_base_type,
            0,
            static_cast<MPI_Aint>(sizeof(double)),
            &c_send_base_resized
        );
        MPI_Type_commit(&c_send_base_resized);

        MPI_Datatype c_recv_base_type;
        MPI_Datatype c_recv_base_resized;

        int sizes[2]    = {n1, n3};
        int subsizes[2] = {base_rows, base_cols};
        int starts[2]   = {0, 0};

        MPI_Type_create_subarray(
            2, sizes, subsizes, starts,
            MPI_ORDER_C, MPI_DOUBLE, &c_recv_base_type
        );
        MPI_Type_create_resized(
            c_recv_base_type,
            0,
            static_cast<MPI_Aint>(sizeof(double)),
            &c_recv_base_resized
        );
        MPI_Type_commit(&c_recv_base_resized);

        vector<int> recvcountsC;
        vector<int> displsC;

        if (world_rank == 0) {
            recvcountsC.assign(world_size, 1);
            displsC.resize(world_size);

            for (int r = 0; r < world_size; ++r) {
                int cc[2] = {0, 0};
                MPI_Cart_coords(cart_comm, r, 2, cc);
                int ro = block_offset(n1, p1, cc[0]);
                int co = block_offset(n3, p2, cc[1]);
                displsC[r] = ro * n3 + co;
            }
        }

        MPI_Gatherv(
            C_local.data(),
            1,
            c_send_base_resized,
            world_rank == 0 ? C_global.data() : nullptr,
            world_rank == 0 ? recvcountsC.data() : nullptr,
            world_rank == 0 ? displsC.data() : nullptr,
            c_recv_base_resized,
            0,
            cart_comm
        );

        MPI_Type_free(&c_recv_base_resized);
        MPI_Type_free(&c_recv_base_type);
        MPI_Type_free(&c_send_base_resized);
        MPI_Type_free(&c_send_base_type);
    }

    const bool has_extra = (local_rows > base_rows) || (local_cols > base_cols);

    auto write_extras = [&](const vector<double> &buf,
                            int rows, int cols,
                            int global_row_off, int global_col_off) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                if (i < base_rows && j < base_cols) {
                    continue;
                }
                at(C_global, n3, global_row_off + i, global_col_off + j) =
                    at(buf, cols, i, j);
            }
        }
    };

    if (world_rank == 0) {
        if (has_extra) {
            write_extras(C_local, local_rows, local_cols, row_off, col_off);
        }

        for (int src = 1; src < world_size; ++src) {
            int cc[2] = {0, 0};
            MPI_Cart_coords(cart_comm, src, 2, cc);

            int rows_s = block_size(n1, p1, cc[0]);
            int cols_s = block_size(n3, p2, cc[1]);
            int row_off_s = block_offset(n1, p1, cc[0]);
            int col_off_s = block_offset(n3, p2, cc[1]);

            if (rows_s > base_rows || cols_s > base_cols) {
                vector<double> tmp(static_cast<size_t>(rows_s) * cols_s);
                MPI_Recv(
                    tmp.data(),
                    rows_s * cols_s,
                    MPI_DOUBLE,
                    src,
                    300,
                    cart_comm,
                    MPI_STATUS_IGNORE
                );
                write_extras(tmp, rows_s, cols_s, row_off_s, col_off_s);
            }
        }
    } else if (has_extra) {
        MPI_Send(
            C_local.data(),
            local_rows * local_cols,
            MPI_DOUBLE,
            0,
            300,
            cart_comm
        );
    }

    MPI_Barrier(cart_comm);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    const double elapsed = seconds_since(t0, t1);

    if (world_rank == 0) {
        cout << "Time: " << elapsed << " sec\n";
    }

    if (roots_row_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&roots_row_comm);
    }
    if (roots_col_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&roots_col_comm);
    }
    if (roots_extra_col_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&roots_extra_col_comm);
    }

    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);
    MPI_Comm_free(&cart_comm);

    MPI_Finalize();
    return 0;
}