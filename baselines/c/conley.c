#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define HDR_SIZE 64
#define PI_VAL 3.14159265358979323846

static void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory");
    return p;
}

static void *xcalloc(size_t count, size_t size) {
    void *p = calloc(count ? count : 1, size ? size : 1);
    if (!p) die("out of memory");
    return p;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void invert_matrix(const double *a, double *inv, uint64_t k) {
    double *aug = (double *)xmalloc(k * (2 * k) * sizeof(double));
    for (uint64_t i = 0; i < k; i++) {
        for (uint64_t j = 0; j < k; j++) {
            aug[i * 2 * k + j] = a[i * k + j];
            aug[i * 2 * k + k + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (uint64_t col = 0; col < k; col++) {
        uint64_t piv = col;
        double max_val = fabs(aug[col * 2 * k + col]);
        for (uint64_t row = col + 1; row < k; row++) {
            double v = fabs(aug[row * 2 * k + col]);
            if (v > max_val) {
                max_val = v;
                piv = row;
            }
        }
        if (!isfinite(max_val) || max_val < 1e-14) die("singular matrix");
        if (piv != col) {
            for (uint64_t j = 0; j < 2 * k; j++) {
                double tmp = aug[col * 2 * k + j];
                aug[col * 2 * k + j] = aug[piv * 2 * k + j];
                aug[piv * 2 * k + j] = tmp;
            }
        }
        double inv_piv = 1.0 / aug[col * 2 * k + col];
        for (uint64_t j = 0; j < 2 * k; j++) aug[col * 2 * k + j] *= inv_piv;
        for (uint64_t row = 0; row < k; row++) {
            if (row == col) continue;
            double factor = aug[row * 2 * k + col];
            if (factor == 0.0) continue;
            for (uint64_t j = 0; j < 2 * k; j++) {
                aug[row * 2 * k + j] -= factor * aug[col * 2 * k + j];
            }
        }
    }
    for (uint64_t i = 0; i < k; i++) {
        for (uint64_t j = 0; j < k; j++) inv[i * k + j] = aug[i * 2 * k + k + j];
    }
    free(aug);
}

static void sandwich(const double *bread, const double *meat, double *out, double scale, uint64_t k) {
    double *tmp = (double *)xcalloc(k * k, sizeof(double));
    for (uint64_t i = 0; i < k; i++) {
        for (uint64_t l = 0; l < k; l++) {
            double bil = bread[i * k + l];
            for (uint64_t j = 0; j < k; j++) tmp[i * k + j] += bil * meat[l * k + j];
        }
    }
    for (uint64_t i = 0; i < k; i++) {
        for (uint64_t j = 0; j < k; j++) {
            double s = 0.0;
            for (uint64_t l = 0; l < k; l++) s += tmp[i * k + l] * bread[j * k + l];
            out[i * k + j] = scale * s;
        }
    }
    free(tmp);
}

static void sort_idx_by_lat(const double *lat_rad, uint32_t *idx, uint32_t *tmp, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) idx[i] = (uint32_t)i;
    for (uint64_t width = 1; width < n; width *= 2) {
        for (uint64_t left = 0; left < n; left += 2 * width) {
            uint64_t mid = left + width;
            if (mid > n) mid = n;
            uint64_t right = left + 2 * width;
            if (right > n) right = n;
            uint64_t i = left, j = mid, out = left;
            while (i < mid && j < right) {
                if (lat_rad[idx[i]] <= lat_rad[idx[j]]) {
                    tmp[out++] = idx[i++];
                } else {
                    tmp[out++] = idx[j++];
                }
            }
            while (i < mid) tmp[out++] = idx[i++];
            while (j < right) tmp[out++] = idx[j++];
        }
        memcpy(idx, tmp, n * sizeof(uint32_t));
    }
}

typedef struct {
    double r2;
    uint64_t n_pairs;
    double *beta;
    double *v_hc1;
    double *v_conley;
} KernelOut;

static void run_conley_kernel(
    const double *x,
    const double *y,
    const double *lat_deg,
    const double *lon_deg,
    const int64_t *time_arr,
    uint64_t n,
    uint64_t k,
    uint64_t kernel_id,
    uint64_t time_lags,
    double cutoff_km,
    double radius_km,
    uint64_t flags,
    int has_time,
    KernelOut *out
) {
    double *xtx = (double *)xcalloc(k * k, sizeof(double));
    double *xty = (double *)xcalloc(k, sizeof(double));
    double y_sum = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        const double *xi = x + i * k;
        double yi = y[i];
        y_sum += yi;
        for (uint64_t a = 0; a < k; a++) {
            double xa = xi[a];
            xty[a] += xa * yi;
            for (uint64_t b = a; b < k; b++) {
                xtx[a * k + b] += xa * xi[b];
            }
        }
    }
    for (uint64_t a = 0; a < k; a++) {
        for (uint64_t b = 0; b < a; b++) xtx[a * k + b] = xtx[b * k + a];
    }

    double *bread = (double *)xmalloc(k * k * sizeof(double));
    invert_matrix(xtx, bread, k);
    memset(out->beta, 0, k * sizeof(double));
    for (uint64_t a = 0; a < k; a++) {
        for (uint64_t b = 0; b < k; b++) out->beta[a] += bread[a * k + b] * xty[b];
    }

    double y_mean = y_sum / (double)n;
    double sse = 0.0, sst = 0.0;
    double *scores = (double *)xmalloc(n * k * sizeof(double));
    double *meat_hc = (double *)xcalloc(k * k, sizeof(double));
    double *lat_rad = (double *)xmalloc(n * sizeof(double));
    double *ux = (double *)xmalloc(n * sizeof(double));
    double *uy = (double *)xmalloc(n * sizeof(double));
    double *uz = (double *)xmalloc(n * sizeof(double));
    const double deg2rad = PI_VAL / 180.0;

    for (uint64_t i = 0; i < n; i++) {
        const double *xi = x + i * k;
        double yhat = 0.0;
        for (uint64_t a = 0; a < k; a++) yhat += xi[a] * out->beta[a];
        double u = y[i] - yhat;
        sse += u * u;
        double dy = y[i] - y_mean;
        sst += dy * dy;
        double *si = scores + i * k;
        for (uint64_t a = 0; a < k; a++) si[a] = xi[a] * u;
        for (uint64_t a = 0; a < k; a++) {
            double sa = si[a];
            for (uint64_t b = a; b < k; b++) meat_hc[a * k + b] += sa * si[b];
        }
        double la = lat_deg[i] * deg2rad;
        double lo = lon_deg[i] * deg2rad;
        lat_rad[i] = la;
        double cl = cos(la);
        ux[i] = cl * cos(lo);
        uy[i] = cl * sin(lo);
        uz[i] = sin(la);
    }
    for (uint64_t a = 0; a < k; a++) {
        for (uint64_t b = 0; b < a; b++) meat_hc[a * k + b] = meat_hc[b * k + a];
    }

    uint32_t *perm = (uint32_t *)xmalloc(n * sizeof(uint32_t));
    uint32_t *tmp_perm = (uint32_t *)xmalloc(n * sizeof(uint32_t));
    sort_idx_by_lat(lat_rad, perm, tmp_perm, n);

    double *s_lat = (double *)xmalloc(n * sizeof(double));
    double *s_ux = (double *)xmalloc(n * sizeof(double));
    double *s_uy = (double *)xmalloc(n * sizeof(double));
    double *s_uz = (double *)xmalloc(n * sizeof(double));
    double *s_scores = (double *)xmalloc(n * k * sizeof(double));
    int64_t *s_time = has_time ? (int64_t *)xmalloc(n * sizeof(int64_t)) : NULL;

    for (uint64_t pos = 0; pos < n; pos++) {
        uint32_t idx = perm[pos];
        s_lat[pos] = lat_rad[idx];
        s_ux[pos] = ux[idx];
        s_uy[pos] = uy[idx];
        s_uz[pos] = uz[idx];
        if (has_time) s_time[pos] = time_arr[idx];
        memcpy(s_scores + pos * k, scores + (uint64_t)idx * k, k * sizeof(double));
    }

    double *meat_conley = (double *)xcalloc(k * k, sizeof(double));
    double *ws_acc = (double *)xmalloc(k * sizeof(double));
    double dlat_max = cutoff_km / radius_km + 1e-12;
    double ratio = cutoff_km / (2.0 * radius_km);
    if (ratio > 0.5 * PI_VAL) ratio = 0.5 * PI_VAL;
    double u_max = sin(ratio);
    double c2_max = 4.0 * u_max * u_max + 1e-12;
    double inv_time_denom = 1.0 / (double)(time_lags + 1);
    double inv_cutoff = 1.0 / cutoff_km;
    uint64_t n_pairs = 0;

    for (uint64_t i = 0; i < n; i++) {
        const double *si = s_scores + i * k;
        for (uint64_t a = 0; a < k; a++) {
            double sa = si[a];
            for (uint64_t b = a; b < k; b++) meat_conley[a * k + b] += sa * si[b];
        }
        memset(ws_acc, 0, k * sizeof(double));
        double li = s_lat[i];
        double uxi = s_ux[i], uyi = s_uy[i], uzi = s_uz[i];
        int64_t ti = has_time ? s_time[i] : 0;

        for (uint64_t j = i + 1; j < n; j++) {
            if (s_lat[j] - li > dlat_max) break;
            double dx = uxi - s_ux[j];
            double dy = uyi - s_uy[j];
            double dz = uzi - s_uz[j];
            double c2 = dx * dx + dy * dy + dz * dz;
            if (c2 > c2_max) continue;

            double wt = 1.0;
            if (has_time) {
                int64_t dt = ti - s_time[j];
                uint64_t abs_dt = (uint64_t)(dt < 0 ? -dt : dt);
                if (abs_dt > time_lags) continue;
                wt = 1.0 - (double)abs_dt * inv_time_denom;
            }

            double u = 0.5 * sqrt(c2);
            if (u > 1.0) u = 1.0;
            double d = 2.0 * radius_km * asin(u);
            if (d > cutoff_km) continue;

            double ws = 1.0;
            if (kernel_id == 0) {
                ws = 1.0 - d * inv_cutoff;
            } else if (kernel_id == 2) {
                double uk = d * inv_cutoff;
                ws = 1.0 - uk * uk;
            }
            double w = ws * wt;
            if (w <= 0.0) continue;

            n_pairs++;
            const double *sj = s_scores + j * k;
            for (uint64_t a = 0; a < k; a++) {
                ws_acc[a] += w * sj[a];
            }
        }
        for (uint64_t a = 0; a < k; a++) {
            double sia = si[a];
            double va = ws_acc[a];
            for (uint64_t b = a; b < k; b++) {
                meat_conley[a * k + b] += sia * ws_acc[b] + va * si[b];
            }
        }
    }
    for (uint64_t a = 0; a < k; a++) {
        for (uint64_t b = 0; b < a; b++) meat_conley[a * k + b] = meat_conley[b * k + a];
    }

    double dof_scale = ((flags & 1ULL) != 0 && n > k) ? ((double)n / (double)(n - k)) : 1.0;
    sandwich(bread, meat_hc, out->v_hc1, dof_scale, k);
    sandwich(bread, meat_conley, out->v_conley, dof_scale, k);

    out->r2 = (sst > 0.0) ? (1.0 - sse / sst) : 0.0;
    out->n_pairs = n_pairs;

    free(xtx);
    free(xty);
    free(bread);
    free(scores);
    free(meat_hc);
    free(lat_rad);
    free(ux);
    free(uy);
    free(uz);
    free(perm);
    free(tmp_perm);
    free(s_lat);
    free(s_ux);
    free(s_uy);
    free(s_uz);
    free(s_scores);
    free(s_time);
    free(meat_conley);
    free(ws_acc);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin> [--warmup W] [--repeats R]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int warmup = 0;
    int repeats = 1;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
            repeats = atoi(argv[++i]);
            if (repeats < 1) repeats = 1;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    struct stat st;
    if (stat(path, &st) != 0) die("stat failed");
    uint64_t file_size = (uint64_t)st.st_size;
    if (file_size < HDR_SIZE) die("file too small");

    FILE *fp = fopen(path, "rb");
    if (!fp) die("fopen failed");
    uint8_t *raw = (uint8_t *)xmalloc(file_size);
    if (fread(raw, 1, file_size, fp) != file_size) die("fread failed");
    fclose(fp);

    if (memcmp(raw, "CONLEY01", 8) != 0) die("invalid magic");
    uint64_t n, k, kernel_id, time_lags, flags;
    double cutoff_km, radius_km;
    memcpy(&n, raw + 8, 8);
    memcpy(&k, raw + 16, 8);
    memcpy(&kernel_id, raw + 24, 8);
    memcpy(&time_lags, raw + 32, 8);
    memcpy(&cutoff_km, raw + 40, 8);
    memcpy(&radius_km, raw + 48, 8);
    memcpy(&flags, raw + 56, 8);

    if (n == 0 || k == 0 || kernel_id > 2 || !isfinite(cutoff_km) || cutoff_km <= 0.0 || !isfinite(radius_km) || radius_km <= 0.0) {
        die("invalid header");
    }
    int has_time = (flags & 2ULL) != 0;
    uint64_t expected = HDR_SIZE + (n * k + 3 * n) * sizeof(double) + (has_time ? n * sizeof(int64_t) : 0);
    if (file_size != expected) die("size mismatch");

    const double *x = (const double *)(raw + HDR_SIZE);
    const double *y = x + n * k;
    const double *lat_deg = y + n;
    const double *lon_deg = lat_deg + n;
    const int64_t *time_arr = has_time ? (const int64_t *)(lon_deg + n) : NULL;

    for (uint64_t i = 0; i < n * k; i++) if (!isfinite(x[i])) die("non-finite X");
    for (uint64_t i = 0; i < n; i++) {
        if (!isfinite(y[i]) || !isfinite(lat_deg[i]) || !isfinite(lon_deg[i])) die("non-finite y/coords");
    }

    KernelOut out;
    out.beta = (double *)xmalloc(k * sizeof(double));
    out.v_hc1 = (double *)xmalloc(k * k * sizeof(double));
    out.v_conley = (double *)xmalloc(k * k * sizeof(double));

    for (int w = 0; w < warmup; w++) {
        run_conley_kernel(x, y, lat_deg, lon_deg, time_arr, n, k, kernel_id, time_lags, cutoff_km, radius_km, flags, has_time, &out);
    }

    double *times_ms = (double *)xmalloc((size_t)repeats * sizeof(double));
    for (int r = 0; r < repeats; r++) {
        double t0 = now_ms();
        run_conley_kernel(x, y, lat_deg, lon_deg, time_arr, n, k, kernel_id, time_lags, cutoff_km, radius_km, flags, has_time, &out);
        double t1 = now_ms();
        times_ms[r] = t1 - t0;
    }

    qsort(times_ms, (size_t)repeats, sizeof(double), cmp_double);
    double med_ms = (repeats % 2 == 1)
        ? times_ms[repeats / 2]
        : 0.5 * (times_ms[repeats / 2 - 1] + times_ms[repeats / 2]);

    printf("N_OBS=%llu\n", (unsigned long long)n);
    printf("K_FEATURES=%llu\n", (unsigned long long)k);
    printf("KERNEL_ID=%llu\n", (unsigned long long)kernel_id);
    printf("TIME_LAGS=%llu\n", (unsigned long long)time_lags);
    printf("CUTOFF_KM=%.6f\n", cutoff_km);
    printf("N_PAIRS=%llu\n", (unsigned long long)out.n_pairs);
    printf("KERNEL_MEDIAN_MS=%.6f\n", med_ms);
    printf("KERNEL_MIN_MS=%.6f\n", times_ms[0]);
    printf("KERNEL_MAX_MS=%.6f\n", times_ms[repeats - 1]);
    printf("R2=%.15f\n", out.r2);
    for (uint64_t j = 0; j < k; j++) printf("BETA_%llu=%.15f\n", (unsigned long long)j, out.beta[j]);
    for (uint64_t j = 0; j < k; j++) printf("SE_HC1_%llu=%.15f\n", (unsigned long long)j, sqrt(out.v_hc1[j * k + j]));
    for (uint64_t j = 0; j < k; j++) printf("SE_CONLEY_%llu=%.15f\n", (unsigned long long)j, sqrt(out.v_conley[j * k + j]));
    for (uint64_t a = 0; a < k; a++) {
        for (uint64_t b = a; b < k; b++) {
            printf("V_CONLEY_%llu_%llu=%.15f\n", (unsigned long long)a, (unsigned long long)b, out.v_conley[a * k + b]);
        }
    }

    free(times_ms);
    free(out.beta);
    free(out.v_hc1);
    free(out.v_conley);
    free(raw);
    return 0;
}
