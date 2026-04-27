#include <mpi.h>
#include <pthread.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TAG_REQUEST 1
#define TAG_COUNT   2
#define TAG_TASKS   3
#define TAG_IDLE    4
#define TAG_RESUME  5
#define TAG_FINISH  6

typedef struct {
    int id;
    int repeatNum;
} Task;

typedef struct {
    int rank, size, iter;

    MPI_Comm comm;
    MPI_Datatype mpi_task;

    Task *tasks;
    int taskCount;
    int taskCapacity;

    pthread_mutex_t mutex;
    pthread_cond_t cond;

    int finishIter;
    int stopServer;
    int idleSent;

    double localRes;
    int executed;

    int *idleFlags;
    int idleCount;
} Context;

void push_task(Context *ctx, Task t) {
    if (ctx->taskCount == ctx->taskCapacity) {
        ctx->taskCapacity *= 2;
        ctx->tasks = realloc(ctx->tasks, ctx->taskCapacity * sizeof(Task));
        if (!ctx->tasks) {
            perror("realloc");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    ctx->tasks[ctx->taskCount++] = t;
}

int pop_task(Context *ctx, Task *t) {
    if (ctx->taskCount == 0) return 0;
    *t = ctx->tasks[ctx->taskCount - 1];
    ctx->taskCount--;
    return 1;
}

int take_half(Context *ctx, Task **part) {
    if (ctx->taskCount <= 1) {
        *part = NULL;
        return 0;
    }

    int count = ctx->taskCount / 2;
    *part = malloc(count * sizeof(Task));
    if (!*part) {
        perror("malloc");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    memcpy(*part, ctx->tasks + (ctx->taskCount - count), count * sizeof(Task));
    ctx->taskCount -= count;
    return count;
}

double do_task(Task t) {
    double s = 0.0;
    for (int i = 0; i < t.repeatNum; i++) {
        s += sqrt((double)i);
    }
    return s;
}

void generate_tasks(Context *ctx, int tasksPerProc, int baseRepeat) {
    pthread_mutex_lock(&ctx->mutex);

    ctx->taskCount = 0;

    int wave = abs(ctx->rank - (ctx->iter % ctx->size)) + 1;

    for (int i = 0; i < tasksPerProc; i++) {
        Task t;
        t.id = ctx->iter * 100000 + ctx->rank * 1000 + i;
        t.repeatNum = baseRepeat * wave * (1 + i % 5);
        push_task(ctx, t);
    }

    ctx->finishIter = 0;
    ctx->stopServer = 0;
    ctx->idleSent = 0;

    ctx->localRes = 0.0;
    ctx->executed = 0;

    pthread_mutex_unlock(&ctx->mutex);

    if (ctx->rank == 0) {
        for (int i = 0; i < ctx->size; i++) {
            ctx->idleFlags[i] = 0;
        }
        ctx->idleCount = 0;
    }
}

void mark_idle_rank0(Context *ctx, int proc) {
    if (ctx->idleFlags[proc] == 0) {
        ctx->idleFlags[proc] = 1;
        ctx->idleCount++;
    }

    if (ctx->idleCount == ctx->size) {
        pthread_mutex_lock(&ctx->mutex);
        ctx->finishIter = 1;
        pthread_cond_broadcast(&ctx->cond);
        pthread_mutex_unlock(&ctx->mutex);

        for (int i = 1; i < ctx->size; i++) {
            MPI_Send(NULL, 0, MPI_BYTE, i, TAG_FINISH, ctx->comm);
        }
    }
}

void mark_resume_rank0(Context *ctx, int proc) {
    if (ctx->idleFlags[proc] == 1) {
        ctx->idleFlags[proc] = 0;
        ctx->idleCount--;
    }
}

void* server_thread(void *arg) {
    Context *ctx = (Context*)arg;

    while (1) {
        pthread_mutex_lock(&ctx->mutex);
        int stop = ctx->stopServer;
        pthread_mutex_unlock(&ctx->mutex);

        if (stop) {
            break;
        }

        int flag;
        MPI_Status status;
        MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, ctx->comm, &flag, &status);

        if (!flag) {
            struct timespec ts;
            ts.tv_sec = 0;
            ts.tv_nsec = 1000000;
            nanosleep(&ts, NULL);
            continue;
        }

        if (status.MPI_TAG == TAG_REQUEST) {
            int x;
            MPI_Recv(&x, 1, MPI_INT, status.MPI_SOURCE, TAG_REQUEST, ctx->comm, MPI_STATUS_IGNORE);

            Task *part = NULL;
            int count = 0;

            pthread_mutex_lock(&ctx->mutex);
            count = take_half(ctx, &part);
            pthread_mutex_unlock(&ctx->mutex);

            MPI_Send(&count, 1, MPI_INT, status.MPI_SOURCE, TAG_COUNT, ctx->comm);

            if (count > 0) {
                MPI_Send(part, count, ctx->mpi_task, status.MPI_SOURCE, TAG_TASKS, ctx->comm);
                free(part);

                if (ctx->rank == 0) {
                    mark_resume_rank0(ctx, status.MPI_SOURCE);
                } else {
                    int proc = status.MPI_SOURCE;
                    MPI_Send(&proc, 1, MPI_INT, 0, TAG_RESUME, ctx->comm);
                }
            }
        }
        else if (status.MPI_TAG == TAG_IDLE) {
            int proc;
            MPI_Recv(&proc, 1, MPI_INT, status.MPI_SOURCE, TAG_IDLE, ctx->comm, MPI_STATUS_IGNORE);

            if (ctx->rank == 0) {
                mark_idle_rank0(ctx, proc);
            }
        }
        else if (status.MPI_TAG == TAG_RESUME) {
            int proc;
            MPI_Recv(&proc, 1, MPI_INT, status.MPI_SOURCE, TAG_RESUME, ctx->comm, MPI_STATUS_IGNORE);

            if (ctx->rank == 0) {
                mark_resume_rank0(ctx, proc);
            }
        }
        else if (status.MPI_TAG == TAG_FINISH) {
            MPI_Recv(NULL, 0, MPI_BYTE, status.MPI_SOURCE, TAG_FINISH, ctx->comm, MPI_STATUS_IGNORE);

            pthread_mutex_lock(&ctx->mutex);
            ctx->finishIter = 1;
            pthread_cond_broadcast(&ctx->cond);
            pthread_mutex_unlock(&ctx->mutex);
        }
    }

    return NULL;
}

int request_work(Context *ctx) {
    if (ctx->size == 1) {
        return 0;
    }

    for (int step = 1; step < ctx->size; step++) {
        int victim = (ctx->rank + step) % ctx->size;

        int req = 1;
        MPI_Send(&req, 1, MPI_INT, victim, TAG_REQUEST, ctx->comm);

        int count = 0;
        MPI_Recv(&count, 1, MPI_INT, victim, TAG_COUNT, ctx->comm, MPI_STATUS_IGNORE);

        if (count > 0) {
            Task *arr = malloc(count * sizeof(Task));
            if (!arr) {
                perror("malloc");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            MPI_Recv(arr, count, ctx->mpi_task, victim, TAG_TASKS, ctx->comm, MPI_STATUS_IGNORE);

            pthread_mutex_lock(&ctx->mutex);
            for (int i = 0; i < count; i++) {
                push_task(ctx, arr[i]);
            }
            ctx->idleSent = 0;
            pthread_cond_signal(&ctx->cond);
            pthread_mutex_unlock(&ctx->mutex);

            free(arr);
            return 1;
        }
    }

    return 0;
}

void* worker_thread(void *arg) {
    Context *ctx = (Context*)arg;

    while (1) {
        Task t;
        int ok;

        pthread_mutex_lock(&ctx->mutex);
        ok = pop_task(ctx, &t);
        int finish = ctx->finishIter;
        pthread_mutex_unlock(&ctx->mutex);

        if (ok) {
            double r = do_task(t);
            ctx->localRes += r;
            ctx->executed++;
            continue;
        }

        if (finish) {
            break;
        }

        if (request_work(ctx)) {
            continue;
        }

        pthread_mutex_lock(&ctx->mutex);

        if (ctx->taskCount == 0 && ctx->finishIter == 0 && ctx->idleSent == 0) {
            int proc = ctx->rank;
            ctx->idleSent = 1;
            pthread_mutex_unlock(&ctx->mutex);

            MPI_Send(&proc, 1, MPI_INT, 0, TAG_IDLE, ctx->comm);

            pthread_mutex_lock(&ctx->mutex);
        }

        while (ctx->taskCount == 0 && ctx->finishIter == 0) {
            pthread_cond_wait(&ctx->cond, &ctx->mutex);
        }

        pthread_mutex_unlock(&ctx->mutex);
    }

    return NULL;
}

int main(int argc, char **argv) {
    int required = MPI_THREAD_MULTIPLE;
    int provided;

    MPI_Init_thread(&argc, &argv, required, &provided);

    if (provided < MPI_THREAD_MULTIPLE) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) {
            printf("MPI_THREAD_MULTIPLE is not supported\n");
        }
        MPI_Finalize();
        return 1;
    }

    Context ctx;

    MPI_Comm_rank(MPI_COMM_WORLD, &ctx.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ctx.size);

    ctx.comm = MPI_COMM_WORLD;

    MPI_Type_contiguous(2, MPI_INT, &ctx.mpi_task);
    MPI_Type_commit(&ctx.mpi_task);

    pthread_mutex_init(&ctx.mutex, NULL);
    pthread_cond_init(&ctx.cond, NULL);

    ctx.taskCapacity = 100;
    ctx.tasks = malloc(ctx.taskCapacity * sizeof(Task));
    if (!ctx.tasks) {
        perror("malloc");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (ctx.rank == 0) {
        ctx.idleFlags = malloc(ctx.size * sizeof(int));
        if (!ctx.idleFlags) {
            perror("malloc");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    } else {
        ctx.idleFlags = NULL;
    }

    int iters = 5;
    int tasksPerProc = 40;
    int baseRepeat = 50000;

    if (argc > 1) iters = atoi(argv[1]);
    if (argc > 2) tasksPerProc = atoi(argv[2]);
    if (argc > 3) baseRepeat = atoi(argv[3]);

    if (ctx.rank == 0) {
        printf("iters=%d tasks=%d baseRepeat=%d procs=%d\n",
               iters, tasksPerProc, baseRepeat, ctx.size);
    }

    double programStart = MPI_Wtime();

    for (ctx.iter = 0; ctx.iter < iters; ctx.iter++) {
        generate_tasks(&ctx, tasksPerProc, baseRepeat);

        pthread_t worker, server;

        double t1 = MPI_Wtime();

        pthread_create(&server, NULL, server_thread, &ctx);
        pthread_create(&worker, NULL, worker_thread, &ctx);

        pthread_join(worker, NULL);

        pthread_mutex_lock(&ctx.mutex);
        ctx.stopServer = 1;
        pthread_mutex_unlock(&ctx.mutex);

        pthread_join(server, NULL);

        double t2 = MPI_Wtime();

        double totalRes = 0.0;
        int totalExecuted = 0;

        MPI_Reduce(&ctx.localRes, &totalRes, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&ctx.executed, &totalExecuted, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

        printf("iter=%d rank=%d executed=%d time=%lf\n",
               ctx.iter, ctx.rank, ctx.executed, t2 - t1);

        MPI_Barrier(MPI_COMM_WORLD);

        if (ctx.rank == 0) {
            printf("SUMMARY iter=%d totalExecuted=%d totalRes=%lf\n\n",
                   ctx.iter, totalExecuted, totalRes);
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    double localProgramTime = MPI_Wtime() - programStart;
    double maxProgramTime = 0.0;

    MPI_Reduce(&localProgramTime, &maxProgramTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (ctx.rank == 0) {
        printf("TOTAL PROGRAM TIME = %lf\n", maxProgramTime);
    }

    free(ctx.tasks);
    if (ctx.idleFlags) {
        free(ctx.idleFlags);
    }

    pthread_cond_destroy(&ctx.cond);
    pthread_mutex_destroy(&ctx.mutex);

    MPI_Type_free(&ctx.mpi_task);
    MPI_Finalize();
    return 0;
}