#include <mpi.h>
#include <cmath>
#include <vector>
#include <iostream>
#include <algorithm>
#include <cstdlib>

double phi_exact(double x, double y, double z) {
    return x * x + y * y + z * z;
}

double rho_value(double x, double y, double z, double a) {
    return 6.0 - a * phi_exact(x, y, z);
}

int idx(int i, int j, int k, int nx, int ny) {
    return (k * ny + j) * nx + i;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double x0 = -1.0;
    double y0 = -1.0;
    double z0 = -1.0;
    double Dx = 2.0;
    double Dy = 2.0;
    double Dz = 2.0;

    int nx = 128;
    int ny = 128;
    int nz = 128;

    double a = 100000.0;
    double eps = 1e-8;
    int max_iters = 1000000;

    if (argc >= 4) {
        nx = std::atoi(argv[1]);
        ny = std::atoi(argv[2]);
        nz = std::atoi(argv[3]);
    }
    if (argc >= 5) {
        eps = std::atof(argv[4]);
    }

    double hx = Dx / (nx - 1);
    double hy = Dy / (ny - 1);
    double hz = Dz / (nz - 1);

    double hx2 = hx * hx;
    double hy2 = hy * hy;
    double hz2 = hz * hz;

    double coef = 2.0 / hx2 + 2.0 / hy2 + 2.0 / hz2 + a;

    int base = nz / size;
    int rem = nz % size;

    int local_nz = base + (rank < rem ? 1 : 0);
    int start_k = rank * base + std::min(rank, rem);

    int prev = (rank == 0 ? MPI_PROC_NULL : rank - 1);
    int next_rank = (rank == size - 1 ? MPI_PROC_NULL : rank + 1);

    std::vector<double> data((local_nz + 2) * ny * nx, 0.0);
    std::vector<double> next((local_nz + 2) * ny * nx, 0.0);

    for (int lk = 1; lk <= local_nz; lk++) {
        int gk = start_k + (lk - 1);
        double z = z0 + gk * hz;

        for (int j = 0; j < ny; j++) {
            double y = y0 + j * hy;

            for (int i = 0; i < nx; i++) {
                double x = x0 + i * hx;

                if (i == 0 || i == nx - 1 ||
                    j == 0 || j == ny - 1 ||
                    gk == 0 || gk == nz - 1) {
                    double val = phi_exact(x, y, z);
                    data[idx(i, j, lk, nx, ny)] = val;
                    next[idx(i, j, lk, nx, ny)] = val;
                } else {
                    data[idx(i, j, lk, nx, ny)] = 0.0;
                    next[idx(i, j, lk, nx, ny)] = 0.0;
                }
            }
        }
    }

    if (prev == MPI_PROC_NULL) {
        int gk = start_k - 1;
        if (gk >= 0) {
            double z = z0 + gk * hz;
            for (int j = 0; j < ny; j++) {
                double y = y0 + j * hy;
                for (int i = 0; i < nx; i++) {
                    double x = x0 + i * hx;
                    data[idx(i, j, 0, nx, ny)] = phi_exact(x, y, z);
                }
            }
        }
    }

    if (next_rank == MPI_PROC_NULL) {
        int gk = start_k + local_nz;
        if (gk < nz) {
            double z = z0 + gk * hz;
            for (int j = 0; j < ny; j++) {
                double y = y0 + j * hy;
                for (int i = 0; i < nx; i++) {
                    double x = x0 + i * hx;
                    data[idx(i, j, local_nz + 1, nx, ny)] = phi_exact(x, y, z);
                }
            }
        }
    }

    {
        MPI_Request reqs[4];
        int r = 0;

        MPI_Irecv(&data[idx(0, 0, 0, nx, ny)], nx * ny, MPI_DOUBLE, prev, 0, MPI_COMM_WORLD, &reqs[r++]);
        MPI_Irecv(&data[idx(0, 0, local_nz + 1, nx, ny)], nx * ny, MPI_DOUBLE, next_rank, 1, MPI_COMM_WORLD, &reqs[r++]);
        MPI_Isend(&data[idx(0, 0, 1, nx, ny)], nx * ny, MPI_DOUBLE, prev, 1, MPI_COMM_WORLD, &reqs[r++]);
        MPI_Isend(&data[idx(0, 0, local_nz, nx, ny)], nx * ny, MPI_DOUBLE, next_rank, 0, MPI_COMM_WORLD, &reqs[r++]);

        MPI_Waitall(r, reqs, MPI_STATUSES_IGNORE);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    double global_diff = 0.0;
    int iter = 0;

    do {
        double local_diff = 0.0;

        auto update_layer = [&](int lk) {
            int gk = start_k + (lk - 1);
            double z = z0 + gk * hz;

            for (int j = 1; j < ny - 1; j++) {
                double y = y0 + j * hy;

                for (int i = 1; i < nx - 1; i++) {
                    double x = x0 + i * hx;

                    double new_val =
                        ((data[idx(i - 1, j, lk, nx, ny)] + data[idx(i + 1, j, lk, nx, ny)]) / hx2 +
                         (data[idx(i, j - 1, lk, nx, ny)] + data[idx(i, j + 1, lk, nx, ny)]) / hy2 +
                         (data[idx(i, j, lk - 1, nx, ny)] + data[idx(i, j, lk + 1, nx, ny)]) / hz2 -
                         rho_value(x, y, z, a)) / coef;

                    next[idx(i, j, lk, nx, ny)] = new_val;

                    double diff = std::fabs(new_val - data[idx(i, j, lk, nx, ny)]);
                    if (diff > local_diff) local_diff = diff;
                }
            }
        };

        if (local_nz == 1) {
            int gk = start_k;
            if (gk != 0 && gk != nz - 1) {
                update_layer(1);
            }
        } else {
            int gk1 = start_k;
            int gk2 = start_k + local_nz - 1;

            if (gk1 != 0 && gk1 != nz - 1) update_layer(1);
            if (gk2 != 0 && gk2 != nz - 1) update_layer(local_nz);
        }

        MPI_Request reqs[4];
        int r = 0;

        MPI_Irecv(&next[idx(0, 0, 0, nx, ny)], nx * ny, MPI_DOUBLE, prev, 0, MPI_COMM_WORLD, &reqs[r++]);
        MPI_Irecv(&next[idx(0, 0, local_nz + 1, nx, ny)], nx * ny, MPI_DOUBLE, next_rank, 1, MPI_COMM_WORLD, &reqs[r++]);
        MPI_Isend(&next[idx(0, 0, 1, nx, ny)], nx * ny, MPI_DOUBLE, prev, 1, MPI_COMM_WORLD, &reqs[r++]);
        MPI_Isend(&next[idx(0, 0, local_nz, nx, ny)], nx * ny, MPI_DOUBLE, next_rank, 0, MPI_COMM_WORLD, &reqs[r++]);

        for (int lk = 2; lk <= local_nz - 1; lk++) {
            int gk = start_k + (lk - 1);
            if (gk == 0 || gk == nz - 1) continue;
            update_layer(lk);
        }

        MPI_Waitall(r, reqs, MPI_STATUSES_IGNORE);

        MPI_Allreduce(&local_diff, &global_diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        data.swap(next);
        iter++;
    } while (global_diff >= eps && iter < max_iters);

    double t2 = MPI_Wtime();
    double local_time = t2 - t1;
    double total_time = 0.0;

    MPI_Reduce(&local_time, &total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << total_time << std::endl;
    }

    MPI_Finalize();
    return 0;
}