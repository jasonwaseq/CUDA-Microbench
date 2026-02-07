#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do {                                      \
  cudaError_t e = (call);                                          \
  if (e != cudaSuccess) {                                          \
    fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
            __FILE__, __LINE__, cudaGetErrorString(e));            \
    exit(1);                                                       \
  }                                                                \
} while (0)

__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= N || col >= N) return;

  float sum = 0.0f;
  for (int k = 0; k < N; k++) sum += A[row * N + k] * B[k * N + col];
  C[row * N + col] = sum;
}

template<int TILE>
__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;

  float sum = 0.0f;
  int tiles = (N + TILE - 1) / TILE;

  for (int t = 0; t < tiles; t++) {
    int a_col = t * TILE + threadIdx.x;
    int b_row = t * TILE + threadIdx.y;

    As[threadIdx.y][threadIdx.x] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;

    __syncthreads();

    #pragma unroll
    for (int k = 0; k < TILE; k++) sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];

    __syncthreads();
  }

  if (row < N && col < N) C[row * N + col] = sum;
}

static double cpu_matmul_ms(const float* A, const float* B, float* C, int N) {
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      float sum = 0.0f;
      for (int k = 0; k < N; k++) sum += A[i*N + k] * B[k*N + j];
      C[i*N + j] = sum;
    }
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> ms = t1 - t0;
  return ms.count();
}

static float time_naive(const float* dA, const float* dB, float* dC, int N, dim3 block, dim3 grid) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  matmul_naive<<<grid, block>>>(dA, dB, dC, N);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return ms;
}

template<int TILE>
static float time_tiled(const float* dA, const float* dB, float* dC, int N, dim3 block, dim3 grid) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  matmul_tiled<TILE><<<grid, block>>>(dA, dB, dC, N);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return ms;
}

static void usage(const char* prog) {
  printf("Usage: %s [--N <size>] [--iters <k>] [--csv <path>]\n", prog);
  printf("  --N     matrix dimension NxN (default: 512)\n");
  printf("  --iters repetitions per kernel (default: 20)\n");
  printf("  --csv   write results to CSV (default: results/matmul.csv)\n");
}

static bool spot_check(const std::vector<float>& A, const std::vector<float>& B,
                       const std::vector<float>& C, int N) {
  int checks[][2] = {{0,0},{1,2},{7,9},{N/2,N/2},{N-1,N-1}};
  for (auto &p : checks) {
    int r = p[0], c = p[1];
    double ref = 0.0;
    for (int k = 0; k < N; k++) ref += (double)A[r*N + k] * (double)B[k*N + c];
    if (fabs(C[r*N + c] - (float)ref) > 1e-1f) return false;
  }
  return true;
}

int main(int argc, char** argv) {
  int N = 512;
  int iters = 20;
  const char* csv_path = "results/matmul.csv";

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--N") && i + 1 < argc) N = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv_path = argv[++i];
    else if (!strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
    else { printf("Unknown arg: %s\n", argv[i]); usage(argv[0]); return 1; }
  }

  size_t bytes = (size_t)N * (size_t)N * sizeof(float);
  printf("MatMul Benchmark | N=%d (%.2f MB per matrix)\n", N, bytes / (1024.0 * 1024.0));

  std::vector<float> hA(N*N), hB(N*N), hC(N*N), hRef(N*N);
  for (int i = 0; i < N*N; i++) {
    hA[i] = (i % 101) * 0.01f;
    hB[i] = (i % 97)  * 0.01f;
  }

  double cpu_ms = -1.0;
  if (N <= 512) {
    cpu_ms = cpu_matmul_ms(hA.data(), hB.data(), hRef.data(), N);
    printf("CPU time: %.3f ms\n", cpu_ms);
  } else {
    printf("CPU time: (skipped for N > 512)\n");
  }

  float *dA=nullptr, *dB=nullptr, *dC=nullptr;
  CUDA_CHECK(cudaMalloc(&dA, bytes));
  CUDA_CHECK(cudaMalloc(&dB, bytes));
  CUDA_CHECK(cudaMalloc(&dC, bytes));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));


  FILE* f = fopen(csv_path, "w");
  if (!f) { perror("fopen(csv)"); return 1; }
  fprintf(f, "N,kernel,tile,ms,gflops\n");

  auto gflops_from_ms = [&](double ms) {
    // Matmul ~ 2*N^3 floating ops
    double ops = 2.0 * (double)N * (double)N * (double)N;
    return (ops / (ms * 1e-3)) / 1e9;
  };

  // Naive uses 16x16 blocks as a fair baseline
  {
    dim3 block(16, 16);
    dim3 grid((N + 15)/16, (N + 15)/16);

    (void)time_naive(dA, dB, dC, N, block, grid);

    double sum = 0.0;
    for (int k = 0; k < iters; k++) sum += time_naive(dA, dB, dC, N, block, grid);
    double ms = sum / iters;

    fprintf(f, "%d,naive,0,%.6f,%.3f\n", N, ms, gflops_from_ms(ms));
    printf("GPU naive  (block 16x16): %.3f ms | %.2f GFLOP/s\n", ms, gflops_from_ms(ms));
  }

  // Tiled sweeps
  struct TileCfg { int tile; };
  TileCfg tiles[] = {{8},{16},{32}};

  for (auto cfg : tiles) {
    if (cfg.tile == 8) {
      const int TILE = 8;
      dim3 block(TILE, TILE);
      dim3 grid((N + TILE - 1)/TILE, (N + TILE - 1)/TILE);

      (void)time_tiled<TILE>(dA, dB, dC, N, block, grid);

      double sum = 0.0;
      for (int k = 0; k < iters; k++) sum += time_tiled<TILE>(dA, dB, dC, N, block, grid);
      double ms = sum / iters;

      CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
      bool ok = spot_check(hA, hB, hC, N);

      fprintf(f, "%d,tiled,%d,%.6f,%.3f\n", N, TILE, ms, gflops_from_ms(ms));
      printf("GPU tiled  (tile %2d):     %.3f ms | %.2f GFLOP/s | %s\n", TILE, ms, gflops_from_ms(ms), ok ? "OK" : "FAIL");
    } else if (cfg.tile == 16) {
      const int TILE = 16;
      dim3 block(TILE, TILE);
      dim3 grid((N + TILE - 1)/TILE, (N + TILE - 1)/TILE);

      (void)time_tiled<TILE>(dA, dB, dC, N, block, grid);

      double sum = 0.0;
      for (int k = 0; k < iters; k++) sum += time_tiled<TILE>(dA, dB, dC, N, block, grid);
      double ms = sum / iters;

      CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
      bool ok = spot_check(hA, hB, hC, N);

      fprintf(f, "%d,tiled,%d,%.6f,%.3f\n", N, TILE, ms, gflops_from_ms(ms));
      printf("GPU tiled  (tile %2d):     %.3f ms | %.2f GFLOP/s | %s\n", TILE, ms, gflops_from_ms(ms), ok ? "OK" : "FAIL");
    } else if (cfg.tile == 32) {
      const int TILE = 32;
      dim3 block(TILE, TILE);
      dim3 grid((N + TILE - 1)/TILE, (N + TILE - 1)/TILE);

      (void)time_tiled<TILE>(dA, dB, dC, N, block, grid);

      double sum = 0.0;
      for (int k = 0; k < iters; k++) sum += time_tiled<TILE>(dA, dB, dC, N, block, grid);
      double ms = sum / iters;

      CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
      bool ok = spot_check(hA, hB, hC, N);

      fprintf(f, "%d,tiled,%d,%.6f,%.3f\n", N, TILE, ms, gflops_from_ms(ms));
      printf("GPU tiled  (tile %2d):     %.3f ms | %.2f GFLOP/s | %s\n", TILE, ms, gflops_from_ms(ms), ok ? "OK" : "FAIL");
    }
  }

  fclose(f);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);

  printf("Wrote CSV: %s\n", csv_path);
  return 0;
}
