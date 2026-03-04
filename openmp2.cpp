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

int main() {
    const int N = 220000;
    const double eps = 1e-5;
    const int maxIter = 200000;

    vector<double> x(N, 0.0);
    vector<double> b(N, (double)(N + 1));

    double bNormSq = 0.0;
    #pragma omp parallel for reduction(+:bNormSq) schedule(static)
    for (int i = 0; i < N; ++i) bNormSq += b[i] * b[i];
    const double bNorm = sqrt(bNormSq);

    vector<double> Ax(N), y(N), Ay(N);

    timespec t0{}, t1{};
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int iter = 0;
    double rel = 0.0;

    #pragma omp parallel default(none) shared(x,b,Ax,y,Ay,iter,rel,cout) firstprivate(N,eps,maxIter,bNorm)
    {
        for (int k = 0; k < maxIter; ++k) {
            #pragma omp for schedule(static)
            for (int i = 0; i < N; ++i) {
                double sum = 0.0;
                for (int j = 0; j < N; ++j) {
                    sum += A_ij(i, j) * x[j];
                }
                Ax[i] = sum;
            }

            #pragma omp for schedule(static)
            for (int i = 0; i < N; ++i) {
                y[i] = Ax[i] - b[i];
            }

            double yNormSqLocal = 0.0;
            #pragma omp for reduction(+:yNormSqLocal) schedule(static)
            for (int i = 0; i < N; ++i) {
                yNormSqLocal += y[i] * y[i];
            }

            #pragma omp single
            {
                rel = sqrt(yNormSqLocal) / bNorm;
                iter = k;
            }

            #pragma omp barrier
            if (rel < eps) break;

            #pragma omp for schedule(static)
            for (int i = 0; i < N; ++i) {
                double sum = 0.0;
                for (int j = 0; j < N; ++j) {
                    sum += A_ij(i, j) * y[j];
                }
                Ay[i] = sum;
            }

            double num = 0.0;
            double den = 0.0;
            #pragma omp for reduction(+:num,den) schedule(static)
            for (int i = 0; i < N; ++i) {
                num += y[i] * Ay[i];
                den += Ay[i] * Ay[i];
            }

            double tau = 0.0;
            #pragma omp single
            {
                tau = num / den;
            }

            #pragma omp barrier

            #pragma omp for schedule(static)
            for (int i = 0; i < N; ++i) {
                x[i] -= tau * y[i];
            }

            #pragma omp barrier
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = seconds_since(t0, t1);

    cout << "Final rel: " << rel << "\n";
    cout << "Time: " << elapsed << " sec\n";

    return 0;
}
