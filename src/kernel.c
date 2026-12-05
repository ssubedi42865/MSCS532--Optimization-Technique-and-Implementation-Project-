/* Same kinetic-energy kernel in C, to remove interpreter overhead.
 * Build: gcc -O3 -march=native -ffast-math kernel.c -o kernel */
/* FLOW: for each size, allocate the three layouts, fill them with the same values, shuffle the linked list, time the kernel on each, print CSV rows, free memory. */
#define _POSIX_C_SOURCE 199309L
/* Printing, memory allocation and the clock. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* P is one particle (80 bytes). Node adds a pointer to the next node. */
typedef struct { double x, y, z, vx, vy, vz, mass, charge, temp, pid; } P;
typedef struct Node { P p; struct Node *next; } Node;

/* Current time in seconds from a clock that never jumps backwards. */
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
/* Ordering rule so qsort can sort timings and we can take the median. */
static int cmp(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}
/* BENCH is a reusable timing wrapper: 'body' is the loop being tested. */
#define REPS 15
#define BENCH(label, body) do {                                   \
    /* s holds the elapsed time of each repetition. */ \
    double s[REPS], out = 0;                                      \
    /* Repeat: reset the sum, read the clock, run the loop, record the time. */ \
    for (int r = 0; r < REPS; r++) {                              \
        double t0 = now(), e = 0; body; s[r] = now() - t0;        \
        /* Keep the answer and use it, so the compiler cannot delete the loop. */ \
        out = e; sink += e;                                       \
    }                                                             \
    /* Sort the timings; the middle one is the median. */ \
    qsort(s, REPS, sizeof *s, cmp);                               \
    /* Print size, layout, median time and mean energy as one CSV row. */ \
    printf("%zu,%s,%.9f,%.6f\n", n, label, s[REPS / 2], out / n); \
} while (0)

/* Program entry point. */
int main(void) {
    /* volatile forces every write to sink to really happen. */
    volatile double sink = 0;
    size_t sizes[] = {1000, 10000, 100000, 1000000, 4000000};
    printf("n,layout,seconds,mean_ke\n");
    /* Outer loop: one complete experiment per problem size. */
    for (int k = 0; k < 5; k++) {
        size_t n = sizes[k];
        /* a is the AoS array. nodes backs the linked list. order records the shuffled visiting sequence. m, vx, vy, vz are the SoA arrays. */
        P *a = malloc(n * sizeof *a);
        Node *nodes = malloc(n * sizeof *nodes);
        size_t *order = malloc(n * sizeof *order);
        double *m = malloc(n * 8), *vx = malloc(n * 8),
               *vy = malloc(n * 8), *vz = malloc(n * 8);
        /* Stop if any allocation failed. */
        if (!a || !nodes || !order || !m || !vx || !vy || !vz) return 1;
        /* Fixed seed, so each run uses the same data. */
        srand(42);
        /* Fill AoS and SoA with identical values. */
        for (size_t i = 0; i < n; i++) {
            double r = (double)rand() / RAND_MAX;
            P p = {r, r, r, r, 1 - r, r / 2, 1 + r, r, r, (double)i};
            a[i] = p;
            m[i] = p.mass; vx[i] = p.vx; vy[i] = p.vy; vz[i] = p.vz;
            order[i] = i;
        }
        /* Swap each position with a random earlier one (or itself). */
        for (size_t i = n - 1; i > 0; i--) {   /* Fisher-Yates shuffle */
            size_t j = (((size_t)rand() << 31) | (size_t)rand()) % (i + 1);
            size_t t = order[i]; order[i] = order[j]; order[j] = t;
        }
        /* Copy particles into the nodes and chain them in shuffled order. The last node points to NULL. */
        for (size_t i = 0; i < n; i++) {
            nodes[order[i]].p = a[i];
            nodes[order[i]].next = i + 1 < n ? &nodes[order[i + 1]] : NULL;
        }
        /* Traversal starts at the first entry of the shuffled order. */
        Node *head = &nodes[order[0]];
        /* Test 1: follow pointers from node to node. */
        BENCH("linked",
            for (Node *q = head; q; q = q->next)
                e += 0.5 * q->p.mass * (q->p.vx * q->p.vx +
                     q->p.vy * q->p.vy + q->p.vz * q->p.vz));
        /* Test 2: step through whole records in order. */
        BENCH("aos",
            for (size_t i = 0; i < n; i++)
                e += 0.5 * a[i].mass * (a[i].vx * a[i].vx +
                     a[i].vy * a[i].vy + a[i].vz * a[i].vz));
        /* Test 3: step through four packed arrays. */
        BENCH("soa",
            for (size_t i = 0; i < n; i++)
                e += 0.5 * m[i] * (vx[i] * vx[i] +
                     vy[i] * vy[i] + vz[i] * vz[i]));
        /* Release this size's memory before the next, larger one. */
        free(a); free(nodes); free(order);
        free(m); free(vx); free(vy); free(vz);
    }
    /* All sizes finished successfully. */
    return 0;
}
