/* Memory needed by the two ways of computing the PageRank vector.
 *
 *   1. storing the matrix: GD in compressed row storage, and the vector z
 *   2. without matrices:   the lists L[j] and their lengths n[j]
 *
 * Compile and run from this folder:
 *   gcc -O2 memory.c -o memory -lm
 *   ./memory
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define M 0.15
#define TOL 1e-10

/* allocates memory and adds its size to a counter */
void *alloc(size_t count, size_t size, size_t *total)
{
    void *p = calloc(count > 0 ? count : 1, size);
    if (p == NULL) {
        printf("not enough memory\n");
        exit(1);
    }
    *total += count * size;
    return p;
}

/* largest difference between two vectors */
double max_diff(double *a, double *b, int n)
{
    double d = 0;
    for (int i = 0; i < n; i++)
        if (fabs(a[i] - b[i]) > d)
            d = fabs(a[i] - b[i]);
    return d;
}

int main(void)
{
    /* ---- read the links: each line "i j" is a link from page i to page j ---- */
    FILE *f = fopen("p2p-Gnutella30.mtx", "r");
    if (f == NULL) {
        printf("data file not found\n");
        return 1;
    }
    char line[256];
    do {
        if (fgets(line, sizeof line, f) == NULL)
            return 1;
    } while (line[0] == '%');

    int n, cols, links;
    if (sscanf(line, "%d %d %d", &n, &cols, &links) != 3)
        return 1;

    size_t reading = 0, matrix = 0, lists = 0, vectors = 0;
    int *from = alloc(links, sizeof(int), &reading);
    int *to = alloc(links, sizeof(int), &reading);
    for (int k = 0; k < links; k++) {
        if (fscanf(f, "%d %d", &from[k], &to[k]) != 2)
            return 1;
        from[k]--;              /* pages numbered from 0 */
        to[k]--;
    }
    fclose(f);

    /* ---- 1. storing the matrix GD and the vector z ---- */
    int *nj = alloc(n, sizeof(int), &reading);
    for (int k = 0; k < links; k++)
        nj[from[k]]++;

    double *value = alloc(links, sizeof(double), &matrix);
    int *column = alloc(links, sizeof(int), &matrix);
    int *row_start = alloc(n + 1, sizeof(int), &matrix);
    double *z = alloc(n, sizeof(double), &matrix);

    for (int k = 0; k < links; k++)
        row_start[to[k] + 1]++;
    for (int i = 0; i < n; i++)
        row_start[i + 1] += row_start[i];
    int *next = alloc(n, sizeof(int), &reading);
    for (int k = 0; k < links; k++) {
        int pos = row_start[to[k]] + next[to[k]]++;
        column[pos] = from[k];
        value[pos] = 1.0 / nj[from[k]];
    }
    for (int j = 0; j < n; j++)
        z[j] = nj[j] > 0 ? M / n : 1.0 / n;

    /* ---- 2. without matrices: the lists L[j] and the values len[j] ---- */
    int **L = alloc(n, sizeof(int *), &lists);
    int *len = alloc(n, sizeof(int), &lists);
    for (int j = 0; j < n; j++)
        L[j] = alloc(nj[j], sizeof(int), &lists);
    for (int k = 0; k < links; k++) {
        int j = from[k];
        L[j][len[j]++] = to[k];
    }

    /* ---- power method with both storages ---- */
    double *x = alloc(n, sizeof(double), &vectors);
    double *y = alloc(n, sizeof(double), &vectors);
    double *x1 = alloc(n, sizeof(double), &reading);     /* result of method 1 */
    int iterations[2];

    for (int method = 0; method < 2; method++) {
        for (int i = 0; i < n; i++)
            x[i] = 1.0 / n;
        double diff = 1;
        int it = 0;
        while (diff >= TOL) {
            if (method == 0) {
                double zx = 0;
                for (int j = 0; j < n; j++)
                    zx += z[j] * x[j];
                for (int i = 0; i < n; i++) {
                    double s = 0;
                    for (int k = row_start[i]; k < row_start[i + 1]; k++)
                        s += value[k] * x[column[k]];
                    y[i] = (1 - M) * s + zx;
                }
            } else {
                for (int i = 0; i < n; i++)
                    y[i] = 0;
                for (int j = 0; j < n; j++) {
                    if (len[j] == 0) {
                        for (int i = 0; i < n; i++)
                            y[i] += x[j] / n;
                    } else {
                        for (int k = 0; k < len[j]; k++)
                            y[L[j][k]] += x[j] / len[j];
                    }
                }
                for (int i = 0; i < n; i++)
                    y[i] = (1 - M) * y[i] + M / n;
            }
            diff = max_diff(x, y, n);
            for (int i = 0; i < n; i++)
                x[i] = y[i];
            it++;
        }
        iterations[method] = it;
        if (method == 0)
            for (int i = 0; i < n; i++)
                x1[i] = x[i];
    }

    /* ---- results, on screen and in results.txt ---- */
    FILE *out = fopen("results.txt", "w");
    if (out == NULL)
        return 1;
    FILE *where[2] = {stdout, out};
    for (int w = 0; w < 2; w++) {
        fprintf(where[w], "pages = %d, links = %d\n\n", n, links);
        fprintf(where[w], "storing the matrix (GD and z): %zu bytes = %.2f MB\n",
                matrix, matrix / 1e6);
        fprintf(where[w], "without matrices (L and n):    %zu bytes = %.2f MB\n",
                lists, lists / 1e6);
        fprintf(where[w], "vectors x and y, both methods: %zu bytes = %.2f MB\n",
                vectors, vectors / 1e6);
        fprintf(where[w], "full matrix n x n, not built:  %.0f bytes = %.2f GB\n\n",
                (double)n * n * sizeof(double), (double)n * n * sizeof(double) / 1e9);
        fprintf(where[w], "iterations: %d and %d\n", iterations[0], iterations[1]);
        fprintf(where[w], "largest difference between the two vectors = %.3e\n",
                max_diff(x1, x, n));
        fprintf(where[w], "score of page 433 = %.6e\n", x[432]);
    }
    fclose(out);

    for (int j = 0; j < n; j++)
        free(L[j]);
    free(L); free(len); free(value); free(column); free(row_start); free(z);
    free(from); free(to); free(nj); free(next); free(x); free(y); free(x1);
    return 0;
}
