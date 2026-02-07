# CUDA Microbenchmarking on NVIDIA Jetson Orin Nano

This project investigates low-level GPU performance and energy efficiency on the NVIDIA Jetson Orin Nano by designing and benchmarking custom CUDA kernels rather than relying on prebuilt frameworks. I implemented vector addition and matrix multiplication kernels from scratch, including both naive global-memory and shared-memory tiled matrix multiply, to study how thread organization, memory hierarchy, and tiling strategies impact execution. By sweeping block sizes and tile dimensions, I identified an optimal 16×16 shared-memory tile that maximized occupancy and minimized global memory traffic, achieving a 2.2× speedup over the naive GPU implementation and over 240× speedup compared to a CPU baseline for a 512×512 matrix. Performance was quantified in GFLOP/s, and power consumption was measured directly on the device using tegrastats, allowing calculation of performance-per-watt on real embedded hardware. The optimized kernel sustained approximately 250 GFLOP/s at an average board power of ~6.3 W, corresponding to nearly 40 GFLOP/s/W, demonstrating how memory-aware kernel design enables high computational efficiency on edge-class GPUs under strict power constraints.

## Hardware & Software
- Board: NVIDIA Jetson Orin Nano
- OS: JetPack / Ubuntu (L4T)
- CUDA: nvcc (JetPack default)
- CPU: ARM Cortex-A78AE
- GPU: NVIDIA Ampere-class embedded GPU

## Benchmarks Implemented

### 1. Vector Addition
- Custom CUDA kernel
- Block-size sweep (64–1024 threads)
- CPU vs GPU comparison
- CSV output for reproducibility

### 2. Matrix Multiplication
- Naive global-memory implementation
- Shared-memory tiled implementation
- Tile size sweep: 8×8, 16×16, 32×32
- GFLOP/s calculation
- Correctness verification via spot checks

## Key Results (N = 512)

### Matrix Multiply Performance
| Kernel | Tile | Time (ms) | GFLOP/s |
|------|------|----------:|--------:|
| CPU (single-thread) | – | 364.9 | ~0.7 |
| GPU Naive | – | 3.13 | 85.7 |
| GPU Tiled | 8 | 2.25 | 119.3 |
| **GPU Tiled** | **16** | **1.07** | **250.2** |
| GPU Tiled | 32 | 1.28 | 210.1 |

### Power & Efficiency
- Power measured using `tegrastats`
- Metric: `VDD_IN` (total board power)
- Average power during tiled kernel execution: **~6.26 W**

**Performance per watt:**

