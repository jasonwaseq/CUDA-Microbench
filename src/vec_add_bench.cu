#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>

#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define CUDA_CHECK(call) do {                                      \
  cudaError_t e = (call);                                          \
  if (e != cudaSuccess) {                                          \
    fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
            __FILE__, __LINE__, cudaGetErrorString(e));            \
    exit(1);                                                       \
  }                                                                \
} while (0)

__global__ void vadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

static double cpu_vadd_ms(const float* a, const float* b, float* c, int n) {
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < n; i++) c[i] = a[i] + b[i];
  auto t1 = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> ms = t1 - t0;
  return ms.count();
}

static float gpu_vadd_ms(const float* d_a, const float* d_b, float* d_c, int n,
                         int threads) {
  int blocks = (n + threads - 1) / threads;

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaEventRecord(start));
  vadd<<<blocks, threads>>>(d_a, d_b, d_c, n);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return ms;
}

static void usage(const char* prog) {
  printf("Usage: %s [--n <elements>] [--iters <k>] [--csv <path>]\n", prog);
  printf("  --n     number of float elements (default: 1048576)\n");
  printf("  --iters repetitions for GPU timing per thread setting (default: 50)\n");
  printf("  --csv   write results to CSV (default: results/vec_add.csv)\n");
}

int main(int argc, char** argv) {
  int n = 1 << 20;
  int iters = 50;
  const char* csv_path = "results/vec_add.csv";

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--n") && i + 1 < argc) n = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv_path = argv[++i];
    else if (!strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
    else { printf("Unknown arg: %s\n", argv[i]); usage(argv[0]); return 1; }
  }

  const size_t bytes = (size_t)n * sizeof(float);
  printf("Vector Add Benchmark | n=%d floats (%.2f MB)\n", n, bytes / (1024.0 * 1024.0));

  // Host buffers
  std::vector<float> h_a(n), h_b(n), h_c(n), h_ref(n);
  for (int i = 0; i < n; i++) {
    h_a[i] = 0.5f * i;
    h_b[i] = 2.0f * i;
  }

  // CPU baseline
  double cpu_ms = cpu_vadd_ms(h_a.data(), h_b.data(), h_ref.data(), n);
  printf("CPU time: %.3f ms\n", cpu_ms);

  // Device buffers
  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));

  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

  // Thread/block sweep
  int thread_opts[] = {64, 128, 256, 512, 1024};

  // Ensure results directory exists (best effort)
  // Ensure results directory exists (best effort)
  struct stat st = {0};
  if (stat("results", &st) == -1) {
    mkdir("results", 0755);
  }

  FILE* f = fopen(csv_path, "w");
  if (!f) { perror("fopen(csv)"); return 1; }
  fprintf(f, "threads,gpu_ms,cpu_ms,speedup\n");

  for (int threads : thread_opts) {
    // Warmup
    (void)gpu_vadd_ms(d_a, d_b, d_c, n, threads);

    // Average over iters
    double sum = 0.0;
    for (int k = 0; k < iters; k++) sum += gpu_vadd_ms(d_a, d_b, d_c, n, threads);
    double gpu_ms = sum / iters;

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // Verify a few points
    bool ok = true;
    for (int idx : {0, 1, 2, 123, n - 1}) {
      if (fabs(h_c[idx] - h_ref[idx]) > 1e-4f) ok = false;
    }

    double speedup = cpu_ms / gpu_ms;
    printf("threads=%4d | GPU %.4f ms | speedup %.2fx | %s\n",
           threads, gpu_ms, speedup, ok ? "OK" : "FAIL");

    fprintf(f, "%d,%.6f,%.6f,%.6f\n", threads, gpu_ms, cpu_ms, speedup);
  }

  fclose(f);
  cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);

  printf("Wrote CSV: %s\n", csv_path);
  return 0;
}
