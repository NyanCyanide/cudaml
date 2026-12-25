// cifar.cu - CIFAR-10 image classifier in plain C + CUDA. No ML libraries.
//
//   nvcc -O3 -o cifar cifar.cu
//   ./cifar train          train, print test accuracy, save model.bin
//   ./cifar infer 7        classify test image number 7
//
// Network: 6 convolutions (3x3, ReLU), with a 2x2 max pool after every second one,
//          then one linear layer -> softmax
//          3x32x32 -> 32x32x32 -> 32x16x16 -> 64x16x16 -> 64x8x8 -> 128x8x8 -> 128x4x4 -> 10
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

#define CONVS  6
#define PIXELS 3072              // 3 x 32 x 32
#define FEAT   2048              // 128 x 4 x 4
#define OUT    10
#define BATCH  64
#define EPOCHS 40
#define LR     0.01f
#define MOM    0.9f
#define DECAY  5e-4f

static const int CH[CONVS + 1] = { 3, 32, 32, 64, 64, 128, 128 };  // channels
static const int SZ[CONVS + 1] = { 32, 32, 16, 16, 8, 8, 4 };      // image width = height
static const char *NAME[OUT] = { "airplane", "automobile", "bird", "cat", "deer",
                                 "dog", "frog", "horse", "ship", "truck" };

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error line %d: %s\n", __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

#define THREAD_ID (blockIdx.x * blockDim.x + threadIdx.x)
#define BLOCKS(n) (((n) + 255) / 256), 256

// Images are stored as [image][channel][y][x].
// Conv weights: each output channel owns C*9 weights followed by 1 bias.
// Linear weights: [input][output], with one extra input row holding the biases.

/* ------------------------------ GPU kernels ------------------------------ */

// 3x3 convolution with padding 1. One thread per output pixel.
__global__ void conv(const float *in, const float *W, float *out, int B, int C, int O, int S) {
    int t = THREAD_ID; if (t >= B * O * S * S) return;
    int x = t % S, y = t / S % S, o = t / (S * S) % O, i = t / (S * S * O);
    const float *w = W + o * (C * 9 + 1);
    float s = w[C * 9];
    for (int c = 0; c < C; c++)
        for (int ky = 0; ky < 3; ky++)
            for (int kx = 0; kx < 3; kx++) {
                int yy = y + ky - 1, xx = x + kx - 1;
                if (yy >= 0 && yy < S && xx >= 0 && xx < S)
                    s += w[c * 9 + ky * 3 + kx] * in[((i * C + c) * S + yy) * S + xx];
            }
    out[t] = s;
}

// index of the largest value in the KxK window that belongs to pooled pixel t
__device__ int pool_max(const float *z, int t, int S, int K) {
    int P = S / K, x = t % P, y = t / P % P, m = t / (P * P);
    int first = (m * S + K * y) * S + K * x, best = first;
    for (int j = 0; j < K; j++)
        for (int i = 0; i < K; i++)
            if (z[first + j * S + i] > z[best]) best = first + j * S + i;
    return best;
}

// ReLU + KxK max pool (K = 1 means no pooling). One thread per pooled pixel.
__global__ void relu_pool(const float *z, float *out, int n, int S, int K) {
    int t = THREAD_ID; if (t >= n) return;
    out[t] = fmaxf(z[pool_max(z, t, S, K)], 0.0f);
}

// Backward of relu_pool: only the winning pixel receives the error. (dz is zeroed first.)
__global__ void relu_pool_error(const float *z, const float *dout, float *dz, int n, int S, int K) {
    int t = THREAD_ID; if (t >= n) return;
    int m = pool_max(z, t, S, K);
    if (z[m] > 0) dz[m] = dout[t];
}

// Backward of conv: error of the conv's input. One thread per input pixel.
__global__ void conv_error(const float *dz, const float *W, float *din, int B, int C, int O, int S) {
    int t = THREAD_ID; if (t >= B * C * S * S) return;
    int x = t % S, y = t / S % S, c = t / (S * S) % C, i = t / (S * S * C);
    float s = 0;
    for (int o = 0; o < O; o++)
        for (int ky = 0; ky < 3; ky++)
            for (int kx = 0; kx < 3; kx++) {
                int yy = y - ky + 1, xx = x - kx + 1;
                if (yy >= 0 && yy < S && xx >= 0 && xx < S)
                    s += W[o * (C * 9 + 1) + c * 9 + ky * 3 + kx] * dz[((i * O + o) * S + yy) * S + xx];
            }
    din[t] = s;
}

// Conv weight gradient. One thread per (image, weight).
__global__ void conv_grad(const float *in, const float *dz, float *g, int B, int C, int O, int S) {
    int nw = O * (C * 9 + 1);
    int t = THREAD_ID; if (t >= B * nw) return;
    int i = t / nw, o = t % nw / (C * 9 + 1), r = t % nw % (C * 9 + 1);
    const float *d = dz + (i * O + o) * S * S;
    float s = 0;
    if (r == C * 9) {                                        // bias
        for (int k = 0; k < S * S; k++) s += d[k];
    } else {
        const float *a = in + (i * C + r / 9) * S * S;
        int dy = r % 9 / 3 - 1, dx = r % 3 - 1;
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++) {
                int yy = y + dy, xx = x + dx;
                if (yy >= 0 && yy < S && xx >= 0 && xx < S) s += d[y * S + x] * a[yy * S + xx];
            }
    }
    g[t] = s;
}

// Linear layer + softmax. One thread per image.
__global__ void linear_softmax(const float *in, const float *W, float *p, int B) {
    int i = THREAD_ID; if (i >= B) return;
    float z[OUT], mx = -1e30f, s = 0;
    for (int j = 0; j < OUT; j++) {
        z[j] = W[FEAT * OUT + j];
        for (int k = 0; k < FEAT; k++) z[j] += in[i * FEAT + k] * W[k * OUT + j];
        mx = fmaxf(mx, z[j]);
    }
    for (int j = 0; j < OUT; j++) s += expf(z[j] - mx);
    for (int j = 0; j < OUT; j++) p[i * OUT + j] = expf(z[j] - mx) / s;
}

// Softmax + cross-entropy error: (p - onehot(y)) / B
__global__ void output_error(const float *p, const int *y, float *d, int B) {
    int t = THREAD_ID; if (t >= B * OUT) return;
    d[t] = (p[t] - (t % OUT == y[t / OUT] ? 1.0f : 0.0f)) / B;
}

// Backward of linear: error of its input
__global__ void linear_error(const float *d, const float *W, float *din, int B) {
    int t = THREAD_ID; if (t >= B * FEAT) return;
    float s = 0;
    for (int j = 0; j < OUT; j++) s += d[t / FEAT * OUT + j] * W[t % FEAT * OUT + j];
    din[t] = s;
}

// Linear weight gradient. One thread per (image, weight).
__global__ void linear_grad(const float *in, const float *d, float *g, int B) {
    int nw = (FEAT + 1) * OUT;
    int t = THREAD_ID; if (t >= B * nw) return;
    int i = t / nw, k = t % nw / OUT, j = t % nw % OUT;
    g[t] = d[i * OUT + j] * (k == FEAT ? 1.0f : in[i * FEAT + k]);
}

// SGD with momentum and weight decay; adds up the per-image gradients
__global__ void update(float *W, float *V, const float *g, int B, int nw, float lr) {
    int t = THREAD_ID; if (t >= nw) return;
    float s = DECAY * W[t];
    for (int i = 0; i < B; i++) s += g[i * nw + t];
    V[t] = MOM * V[t] - lr * s;
    W[t] += V[t];
}

/* --------------------------------- model --------------------------------- */

// Everything here lives on the GPU. Layers 0..CONVS-1 are conv, layer CONVS is linear.
static float *W[CONVS + 1], *V[CONVS + 1];   // weights, momentum
static float *a[CONVS + 1], *da[CONVS + 1];  // a[0] = images, a[l+1] = output of conv layer l
static float *z[CONVS], *dz[CONVS];          // conv output before ReLU + pool
static float *p, *dp, *g;                    // probabilities, their error, per-image gradients
static int   *y;

static int weights(int l) { return l < CONVS ? CH[l + 1] * (CH[l] * 9 + 1) : (FEAT + 1) * OUT; }
static int act(int l)     { return CH[l] * SZ[l] * SZ[l]; }          // values per image in a[l]
static int pre(int l)     { return CH[l + 1] * SZ[l] * SZ[l]; }      // values per image in z[l]
static int pool(int l)    { return SZ[l] / SZ[l + 1]; }              // pool window: 1 or 2

static float *gpu_floats(size_t n) {
    float *q; CK(cudaMalloc(&q, n * sizeof(float))); CK(cudaMemset(q, 0, n * sizeof(float))); return q;
}

static void model_init(void) {
    int most = 0;
    for (int l = 0; l <= CONVS; l++) {
        int nw = weights(l), nin = l < CONVS ? CH[l] * 9 : FEAT;
        W[l] = gpu_floats(nw);  V[l] = gpu_floats(nw);
        a[l] = gpu_floats(BATCH * act(l));  da[l] = gpu_floats(BATCH * act(l));
        if (l < CONVS) { z[l] = gpu_floats(BATCH * pre(l)); dz[l] = gpu_floats(BATCH * pre(l)); }
        if (nw > most) most = nw;

        float *t = (float *)malloc(nw * sizeof(float)), r = sqrtf(6.0f / nin);
        for (int i = 0; i < nw; i++) {                       // small random weights, zero biases
            int bias = l < CONVS ? i % (nin + 1) == nin : i >= FEAT * OUT;
            t[i] = bias ? 0 : r * (2.0f * rand() / RAND_MAX - 1.0f);
        }
        CK(cudaMemcpy(W[l], t, nw * sizeof(float), cudaMemcpyHostToDevice));
        free(t);
    }
    p = gpu_floats(BATCH * OUT);  dp = gpu_floats(BATCH * OUT);
    g = gpu_floats((size_t)BATCH * most);
    CK(cudaMalloc(&y, BATCH * sizeof(int)));
}

// run B images through the network; copy probabilities back to probs
static void predict(const float *images, int B, float *probs) {
    CK(cudaMemcpy(a[0], images, B * PIXELS * sizeof(float), cudaMemcpyHostToDevice));
    for (int l = 0; l < CONVS; l++) {
        int n = B * act(l + 1);
        conv<<<BLOCKS(B * pre(l))>>>(a[l], W[l], z[l], B, CH[l], CH[l + 1], SZ[l]);
        relu_pool<<<BLOCKS(n)>>>(z[l], a[l + 1], n, SZ[l], pool(l));
    }
    linear_softmax<<<BLOCKS(B)>>>(a[CONVS], W[CONVS], p, B);
    CK(cudaGetLastError());
    CK(cudaMemcpy(probs, p, B * OUT * sizeof(float), cudaMemcpyDeviceToHost));
}

// call after predict() on the same batch
static void backward(const int *labels, int B, float lr) {
    CK(cudaMemcpy(y, labels, B * sizeof(int), cudaMemcpyHostToDevice));
    int nw = weights(CONVS);
    output_error<<<BLOCKS(B * OUT)>>>(p, y, dp, B);
    linear_error<<<BLOCKS(B * FEAT)>>>(dp, W[CONVS], da[CONVS], B);
    linear_grad<<<BLOCKS(B * nw)>>>(a[CONVS], dp, g, B);
    update<<<BLOCKS(nw)>>>(W[CONVS], V[CONVS], g, B, nw, lr);
    for (int l = CONVS - 1; l >= 0; l--) {
        int n = B * act(l + 1);
        nw = weights(l);
        CK(cudaMemset(dz[l], 0, B * pre(l) * sizeof(float)));
        relu_pool_error<<<BLOCKS(n)>>>(z[l], da[l + 1], dz[l], n, SZ[l], pool(l));
        if (l > 0) conv_error<<<BLOCKS(B * act(l))>>>(dz[l], W[l], da[l], B, CH[l], CH[l + 1], SZ[l]);
        conv_grad<<<BLOCKS(B * nw)>>>(a[l], dz[l], g, B, CH[l], CH[l + 1], SZ[l]);
        update<<<BLOCKS(nw)>>>(W[l], V[l], g, B, nw, lr);
    }
    CK(cudaGetLastError());
}

/* --------------------------------- files --------------------------------- */

static FILE *open_file(const char *path, const char *mode) {
    FILE *f = fopen(path, mode);
    if (!f) { perror(path); exit(1); }
    return f;
}
static void read_all(void *buf, size_t n, FILE *f) {
    if (fread(buf, 1, n, f) != n) { fprintf(stderr, "file is truncated\n"); exit(1); }
}

// Each CIFAR file holds 10000 records of 1 label byte + 3072 pixel bytes
#define RECORD (1 + PIXELS)
static unsigned char *load_cifar(int training) {
    int files = training ? 5 : 1;
    unsigned char *d = (unsigned char *)malloc((size_t)files * 10000 * RECORD);
    for (int i = 0; i < files; i++) {
        char path[64];
        if (training) sprintf(path, "cifar-10-batches-bin/data_batch_%d.bin", i + 1);
        else          sprintf(path, "cifar-10-batches-bin/test_batch.bin");
        FILE *f = open_file(path, "rb");
        read_all(d + (size_t)i * 10000 * RECORD, 10000 * RECORD, f);
        fclose(f);
    }
    return d;
}

// bytes -> floats around zero, returns the label.
// augment: shift by up to 4 pixels and mirror at random, so training never sees the same image twice
static int get_image(const unsigned char *data, int n, int augment, float *out) {
    const unsigned char *r = data + (size_t)n * RECORD;
    int dx = 0, dy = 0, flip = 0;
    if (augment) { dx = rand() % 9 - 4; dy = rand() % 9 - 4; flip = rand() & 1; }
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < 32; y++)
            for (int x = 0; x < 32; x++) {
                int yy = y + dy, xx = (flip ? 31 - x : x) + dx;
                int inside = yy >= 0 && yy < 32 && xx >= 0 && xx < 32;
                *out++ = inside ? (r[1 + (c * 32 + yy) * 32 + xx] / 255.0f - 0.5f) * 4 : 0;
            }
    return r[0];
}

static void save_model(void) {
    FILE *f = open_file("model.bin", "wb");
    for (int l = 0; l <= CONVS; l++) {
        size_t bytes = weights(l) * sizeof(float);
        float *t = (float *)malloc(bytes);
        CK(cudaMemcpy(t, W[l], bytes, cudaMemcpyDeviceToHost));
        if (fwrite(t, 1, bytes, f) != bytes) { perror("model.bin"); exit(1); }
        free(t);
    }
    if (fclose(f)) { perror("model.bin"); exit(1); }
}
static void load_model(void) {
    FILE *f = open_file("model.bin", "rb");
    for (int l = 0; l <= CONVS; l++) {
        size_t bytes = weights(l) * sizeof(float);
        float *t = (float *)malloc(bytes);
        read_all(t, bytes, f);
        CK(cudaMemcpy(W[l], t, bytes, cudaMemcpyHostToDevice));
        free(t);
    }
    fclose(f);
}

/* ---------------------------- train and infer ---------------------------- */

static float bx[BATCH * PIXELS], probs[BATCH * OUT];         // current batch (CPU)
static int   by[BATCH];

static int argmax(const float *v) {
    int m = 0;
    for (int c = 1; c < OUT; c++) if (v[c] > v[m]) m = c;
    return m;
}

static float accuracy(const unsigned char *data, int n) {
    int ok = 0;
    for (int s = 0; s < n; s += BATCH) {
        int B = n - s < BATCH ? n - s : BATCH;
        for (int i = 0; i < B; i++) by[i] = get_image(data, s + i, 0, bx + i * PIXELS);
        predict(bx, B, probs);
        for (int i = 0; i < B; i++) ok += argmax(probs + i * OUT) == by[i];
    }
    return 100.0f * ok / n;
}

static void train(void) {
    const int N = 50000;
    unsigned char *data = load_cifar(1), *test = load_cifar(0);
    int *order = (int *)malloc(N * sizeof(int));
    for (int i = 0; i < N; i++) order[i] = i;

    for (int ep = 1; ep <= EPOCHS; ep++) {
        float lr = LR * 0.5f * (1 + cosf(3.14159265f * (ep - 1) / EPOCHS));   // shrinks towards 0
        for (int i = N - 1; i > 0; i--) {                    // shuffle
            int j = rand() % (i + 1), t = order[i]; order[i] = order[j]; order[j] = t;
        }
        double loss = 0; int seen = 0;
        for (int s = 0; s + BATCH <= N; s += BATCH) {
            for (int i = 0; i < BATCH; i++) by[i] = get_image(data, order[s + i], 1, bx + i * PIXELS);
            predict(bx, BATCH, probs);
            for (int i = 0; i < BATCH; i++) loss -= logf(probs[i * OUT + by[i]] + 1e-12f);
            backward(by, BATCH, lr);
            seen += BATCH;
        }
        printf("epoch %2d  loss %.4f  test accuracy %.2f%%\n", ep, loss / seen, accuracy(test, 10000));
        fflush(stdout);
    }
    save_model();
    printf("saved model.bin\n");
    free(data); free(test); free(order);
}

static void infer(int n) {
    unsigned char *test = load_cifar(0);
    load_model();
    int label = get_image(test, n, 0, bx);
    predict(bx, 1, probs);
    int d = argmax(probs);
    printf("image %d: predicted %s (%.1f%% sure), actual %s\n", n, NAME[d], 100 * probs[d], NAME[label]);
    free(test);
}

int main(int argc, char **argv) {
    int do_train = argc == 2 && !strcmp(argv[1], "train");
    int do_infer = argc == 3 && !strcmp(argv[1], "infer");
    int n = do_infer ? atoi(argv[2]) : 0;
    if ((!do_train && !do_infer) || n < 0 || n > 9999) {
        fprintf(stderr, "usage: %s train | infer <0-9999>\n", argv[0]);
        return 1;
    }
    srand(42);
    model_init();
    if (do_train) train(); else infer(n);
    return 0;
}
