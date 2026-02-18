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

static void mat_mul_local(int N,
                          const vector<double>& x_full,
                          vector<double>& y_local,
                          int row_start,
                          int local_n) {
    y_local.assign(local_n, 0.0);
    for (int li = 0; li < local_n; ++li) {
        int i = row_start + li;
        double sum = 0.0;
        for (int j = 0; j < N; ++j) {
            sum += A_ij(i, j) * x_full[j];
        }
        y_local[li] = sum;
    }
}

static double seconds_since(const timespec& t0, const timespec& t1) {
    long sec  = t1.tv_sec  - t0.tv_sec;
    long nsec = t1.tv_nsec - t0.tv_nsec;
    return (double)sec + (double)nsec * 1e-9;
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

    vector<double> x(N, 0.0);
    vector<double> b(N, (double)(N + 1));

    const double bNorm = (double)(N + 1) * sqrt((double)N);

    vector<double> Ax_local, y_local, Ay_local;
    vector<double> y_full(N);

    timespec t0{}, t1{};
    MPI_Barrier(MPI_COMM_WORLD);
    clock_gettime(CLOCK_MONOTONIC, &t0);

    double rel = 0.0;
    int iter = 0;

    for (iter = 0; iter < maxIter; ++iter) {
        mat_mul_local(N, x, Ax_local, row_start, local_n);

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

        MPI_Allgatherv(
            y_local.data(), local_n, MPI_DOUBLE,
            y_full.data(), counts.data(), displs.data(), MPI_DOUBLE,
            MPI_COMM_WORLD
        );

        mat_mul_local(N, y_full, Ay_local, row_start, local_n);

        double num_local = 0.0;
        double den_local = 0.0;
        for (int li = 0; li < local_n; ++li) {
            double yv  = y_local[li];
            double ayv = Ay_local[li];
            num_local += yv * ayv;
            den_local += ayv * ayv;
        }

        double num = 0.0, den = 0.0;
        MPI_Allreduce(&num_local, &num, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&den_local, &den, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        double tau = num / den;

        for (int i = 0; i < N; ++i) {
            x[i] -= tau * y_full[i];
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
