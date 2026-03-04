#include <iostream>
#include <vector>
#include <cmath>
#include <time.h>
#include <omp.h>

using namespace std;

static inline double A_ij(int i, int j) {
    return (i == j) ? 2.0 : 1.0;
}

static double seconds_since(const timespec& t0, const timespec& t1) {
    long sec = t1.tv_sec - t0.tv_sec;
    long nsec = t1.tv_nsec - t0.tv_nsec;
    return (double)sec + (double)nsec * 1e-9;
}

static void mat_vec_mul(int N, const vector<double>& x, vector<double>& y) {
    y.assign(N, 0.0);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int j = 0; j < N; ++j) {
            s += A_ij(i, j) * x[j];
        }
        y[i] = s;
    }
}

static double scalar_mul(const vector<double>& a, const vector<double>& b) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static)
    for (int i = 0; i < (int)a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static double norm2(const vector<double>& a) {
    return sqrt(scalar_mul(a, a));
}

int main() {
    const int N = 220000;
    const double eps = 1e-5;
    const int maxIter = 200000;

    vector<double> x(N, 0.0);
    vector<double> b(N, (double)(N + 1));

    const double bNorm = norm2(b);

    vector<double> Ax(N), y(N), Ay(N);

    timespec t0{}, t1{};
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int iter = 0;
    double rel = 0.0;

    for (int k = 0; k < maxIter; ++k) {
        mat_vec_mul(N, x, Ax);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            y[i] = Ax[i] - b[i];
        }

        rel = norm2(y) / bNorm;
        iter = k;

        if (rel < eps) break;

        mat_vec_mul(N, y, Ay);

        const double num = scalar_mul(y, Ay);
        const double den = scalar_mul(Ay, Ay);
        const double tau = num / den;

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            x[i] -= tau * y[i];
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double elapsed = seconds_since(t0, t1);

    cout << "Final rel: " << rel << "\n";
    cout << "Time: " << elapsed << " sec\n";
    return 0;
}