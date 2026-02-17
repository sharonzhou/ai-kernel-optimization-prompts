# Prompt: End-to-End DeepSeek R1 Inference Optimization on MI355X

## Task

You are an expert GPU systems engineer. Your task is to perform a **holistic, end-to-end optimization** of DeepSeek R1 inference on **8x AMD Instinct MI355X** GPUs using SGLang as the serving framework. This goes beyond individual kernel optimization to include inter-kernel scheduling, memory management, parallelism strategy, and pipeline optimization. The optimization must include **both kernel/code modifications and tuned configurations**.

## Target Hardware

- **System**: 8x AMD Instinct MI355X GPUs
- **Architecture**: CDNA4, `gfx950`
- **Per-GPU**: 256 CUs, 288 GB HBM3E, 8 TB/s bandwidth
- **Total system memory**: 2.3 TB HBM3E
- **Inter-GPU**: AMD Infinity Fabric, fully-meshed topology
- **Peak FP8 (per GPU)**: 10.1 PFLOPS
- **Peak FP8 (system)**: 80.8 PFLOPS

## Model

- **Model**: DeepSeek R1 (671B parameters, ~37B active per token)
- **Architecture**: DeepSeek-V3 with Mixture-of-Experts
  - 256 routed experts + shared experts, top-k=8
  - Multi-Head Latent Attention (MLA) with compressed KV cache
  - 61 transformer layers
- **Precision**: FP8 w8a8
- **Parallelism**: Tensor Parallelism (TP=8) across 8 GPUs

## Workload

- **Input tokens**: 1024
- **Output tokens**: 1024
- **Concurrency**: 32 concurrent requests
- **Max sequence length**: 131072

## Optimization Scope

### 1. Kernel-Level (modify code + configs)

Optimize the following kernels (in order of typical inference time contribution):

| Priority | Kernel | File Path | Notes |
|----------|--------|-----------|-------|
| P0 | Fused MoE GEMM | `layers/moe/fused_moe_triton/fused_moe_triton_kernels.py` | Largest time consumer — 256 experts, two-stage GEMM |
| P0 | Attention | `layers/attention/triton_ops/` | MLA attention — prefill and decode paths |
| P1 | FP8 Quant/Dequant | Quantization kernels in sgl-kernel/ | Runs between every GEMM |
| P1 | AllReduce | Collective communication | TP=8 all-reduce after attention and MoE |
| P2 | Activation (SiLU/GELU) | `fused_moe_triton_kernels.py: act_and_mul_kernel` | Fused with MoE gate/up |
| P2 | RMSNorm | Normalization kernels | Per-layer normalization |
| P3 | Expert routing | `moe_align_block_size.py` | Token-to-expert assignment and sorting |

### 2. Pipeline-Level (modify orchestration code)

- **CUDA graph / HIP graph optimization**: Maximize graph-captured regions to reduce kernel launch overhead; identify and eliminate graph-breaking operations
- **Overlap strategy**: Overlap computation with communication — pipeline MoE expert computation with all-reduce
- **Memory pool optimization**: Tune SGLang's memory allocator for MI355X's 288 GB HBM3E; optimize KV cache block size and pre-allocation
- **Batch scheduling**: Optimize continuous batching for 1024-token input/output mix — tune chunk prefill sizes, decode batch grouping
- **Expert parallelism**: Evaluate expert-parallel (EP) vs tensor-parallel (TP) tradeoffs for 256 experts across 8 GPUs; consider hybrid EP+TP

### 3. System-Level Configuration

```yaml
# SGLang server configuration
tensor_parallel_size: 8
max_num_seqs: 32
max_model_len: 131072
dtype: fp8
quantization: fp8
gpu_memory_utilization: 0.92
enable_chunked_prefill: true
max_num_batched_tokens: 8192

# ROCm environment
HSA_OVERRIDE_GFX_VERSION: "9.5.0"
HIP_FORCE_DEV_KERNARG: 1
GPU_MAX_HW_QUEUES: 4
TRITON_HIP_USE_BLOCK_POINTER: 1
```

## Deliverables

1. **Modified kernel files** with CDNA4/gfx950 optimizations for each P0/P1 kernel
2. **Tuning config JSONs** for MoE and attention kernels
3. **SGLang configuration** optimized for MI355X x8 with DeepSeek R1
4. **Pipeline optimization patches** for orchestration-level improvements
5. **Performance analysis report** with:
   - Per-kernel time breakdown (baseline vs optimized)
   - Expected throughput improvement (tokens/sec)
   - Bottleneck analysis and Amdahl's law projections

## Validation with Magpie

### Kernel-level validation (per kernel):

```bash
# Analyze each optimized kernel
magpie analyze --kernel-config moe_kernel_config.yaml
magpie analyze --kernel-config attention_kernel_config.yaml

# Compare baseline vs optimized for each
magpie compare baseline_moe.py optimized_moe.py
magpie compare baseline_attention.py optimized_attention.py
```

### End-to-end benchmark:

```yaml
# magpie_e2e_benchmark.yaml
framework: sglang
model: deepseek-ai/DeepSeek-R1
precision: fp8
envs:
  TP: 8
  CONC: 32
  ISL: 1024
  OSL: 1024
  MAX_MODEL_LEN: 131072
timeout_seconds: 3600
profiler:
  torch_profiler: true
  system_profiler: true
```

```bash
# Full end-to-end benchmark
magpie benchmark --benchmark-config magpie_e2e_benchmark.yaml
```

### Target metrics:

| Metric | Description | Target |
|--------|-------------|--------|
| Throughput | Total output tokens/sec across 32 concurrent requests | Maximize |
| TTFT | Time to first token (prefill latency for 1024 input tokens) | Minimize |
| ITL | Inter-token latency (per-token decode latency) | Minimize |
| MoE kernel time | Time per fused MoE GEMM call | < baseline |
| Attention kernel time | Time per attention call | < baseline |
| MBU | Memory bandwidth utilization | > 70% of 8 TB/s |
| Compute utilization | FP8 matrix core utilization | > 50% of 10.1 PFLOPS |
