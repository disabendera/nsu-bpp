#include <mpi.h>
#include <vector>
#include <cmath>
#include <iostream>
#include <algorithm>
#include <time.h>

using namespace std;

static inline double A_ij(int i, int j) {
    return (i == j) ? 2.0 : 1.0;
}

static double seconds_since(const timespec& t0, const timespec& t1) {
    long sec  = t1.tv_sec  - t0.tv_sec;
    long nsec = t1.tv_nsec - t0.tv_nsec;
    return (double)sec + (double)nsec * 1e-9;
}

static void mat_mul_local_ring(int N,
                               const vector<double>& x_local,
                               vector<double>& y_local,
                               int row_start,
                               int local_n,
                               const vector<int>& counts,
                               const vector<int>& displs,
                               int rank,
                               int size,
                               MPI_Comm comm,
							   int tag_base)
{
    y_local.assign(local_n, 0.0);

    vector<double> x_block = x_local;

    vector<double> x_recv;
    x_recv.reserve(*max_element(counts.begin(), counts.end()));

    int owner = rank;

    for (int step = 0; step < size; ++step) {
        const int col_start = displs[owner];
        const int col_n     = counts[owner];

        for (int li = 0; li < local_n; ++li) {
            int i = row_start + li;
            double sum = y_local[li];

            for (int k = 0; k < col_n; ++k) {
                int j = col_start + k;
                sum += A_ij(i, j) * x_block[k];
            }
            y_local[li] = sum;
        }

        if (size == 1) break;

        int send_to   = (rank + 1) % size;
        int recv_from = (rank - 1 + size) % size;

        int next_owner = (owner - 1 + size) % size;
        int recv_n = counts[next_owner];

        x_recv.assign(recv_n, 0.0);
		int tag = tag_base + step;
        MPI_Sendrecv(
            x_block.data(), col_n,  MPI_DOUBLE, send_to,   tag,
            x_recv.data(),  recv_n, MPI_DOUBLE, recv_from, tag,
            comm, MPI_STATUS_IGNORE
        );

        x_block.swap(x_recv);
        owner = next_owner;
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 220000;
    const double eps = 1e-5;
    const int maxIter = 200000;

    int base = N / size;
    int rem  = N % size;

    int local_n = base + (rank < rem ? 1 : 0);
    int row_start = rank * base + min(rank, rem);

    vector<int> counts(size), displs(size);
    for (int p = 0; p < size; ++p) {
        counts[p] = base + (p < rem ? 1 : 0);
        displs[p] = p * base + min(p, rem);
    }

    vector<double> x_local(local_n, 0.0);
    vector<double> b(N, (double)(N + 1));

    const double bNorm = (double)(N + 1) * sqrt((double)N);

    vector<double> Ax_local, y_local, Ay_local;

    timespec t0{}, t1{};
    MPI_Barrier(MPI_COMM_WORLD);
    clock_gettime(CLOCK_MONOTONIC, &t0);

    double rel = 0.0;
    int iter = 0;

    for (iter = 0; iter < maxIter; ++iter) {
        mat_mul_local_ring(N, x_local, Ax_local, row_start, local_n,
                           counts, displs, rank, size, MPI_COMM_WORLD, 1000);

        y_local.resize(local_n);
        for (int li = 0; li < local_n; ++li) {
            int i = row_start + li;
            y_local[li] = Ax_local[li] - b[i];
        }

        double local_sq = 0.0;
        for (double v : y_local) local_sq += v * v;

        double global_sq = 0.0;
        MPI_Allreduce(&local_sq, &global_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        rel = sqrt(global_sq) / bNorm;
        if (rel < eps) break;

        mat_mul_local_ring(N, y_local, Ay_local, row_start, local_n,
                           counts, displs, rank, size, MPI_COMM_WORLD, 2000);

        double num_local = 0.0;
        double den_local = 0.0;
        for (int li = 0; li < local_n; ++li) {
            double yv  = y_local[li];
            double ayv = Ay_local[li];
            num_local += yv * ayv;
            den_local += ayv * ayv;
        }

        double buf_local[2]  = { num_local, den_local };
		double buf_global[2] = { 0.0, 0.0 };

		MPI_Allreduce(buf_local, buf_global, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

		double num = buf_global[0];
		double den = buf_global[1];
		double tau = num / den;

        for (int li = 0; li < local_n; ++li) {
            x_local[li] -= tau * y_local[li];
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = seconds_since(t0, t1);

    if (rank == 0) {
        cout << "Final rel: " << rel << "\n";
        cout << "Time: " << elapsed << " sec\n";
    }

    MPI_Finalize();
    return 0;
}
