# Prompt: Optimize FP8 Quantization/Dequantization Kernels for MI355X

## Task

You are an expert GPU kernel engineer. Your task is to optimize the **FP8 quantization and dequantization kernels** used in SGLang's inference pipeline for DeepSeek R1 on the **AMD Instinct MI355X** GPU. These kernels are critical-path operations that run between every layer's GEMM computations. The optimization must include **both kernel code modifications and tuned configurations**.

## Target Hardware

- **GPU**: AMD Instinct MI355X
- **Architecture**: CDNA4
- **LLVM target / `--offload-arch`**: `gfx950`
- **Compute Units**: 256 CUs (8 XCDs x 32 CUs each)
- **Memory**: 288 GB HBM3E
- **Memory Bandwidth**: 8 TB/s
- **L1 Cache**: 32 KB per CU
- **L2 Cache**: 4 MB per XCD
- **Infinity Cache**: 256 MB shared across 8 XCDs
- **Peak FP8 Performance**: 10.1 PFLOPS

## Source Kernels

The FP8 quantization kernels in SGLang:

```
Repository: https://github.com/sgl-project/sglang
Key functions:
  - scaled_fp8_quant()
  - sglang_per_token_group_quant_fp8()
  - Per-channel and block-wise FP8 quantization in fused_moe_triton_kernels.py
```

Also look for:
```
  - sgl-kernel/  (compiled CUDA/HIP kernels for quantization)
  - python/sglang/srt/layers/quantization/
```

## Precision & Quantization Details

- **Format**: FP8 E4M3 (weights) and FP8 E4M3 (activations) — w8a8
- **Scaling modes**:
  - Per-tensor: single scale factor for entire tensor
  - Per-token (per-row): one scale per token/row for activations
  - Per-channel: one scale per output channel for weights
  - Block-wise: scale per `[group_k, group_n]` block
- **Dynamic quantization**: activations are quantized on-the-fly at inference time
- **Static quantization**: weights are pre-quantized with stored scale factors

## Model & Workload

- **Model**: DeepSeek R1
  - 256 experts, top-k=8 active per token
  - Quantization runs before every MoE GEMM (2x per MoE layer: w1 and w2)
  - Quantization also runs for attention QKV and output projections
- **Input tokens**: 1024
- **Output tokens**: 1024
- **Batch sizes**: variable (1 to 1024+ concurrent tokens)

## Optimization Requirements

### 1. Kernel Code Modifications

- **Vectorized FP8 conversion**: Use CDNA4's native FP8 conversion instructions; ensure 128-bit or 256-bit vectorized loads/stores for FP8 data
- **Fused quantize-transpose**: Fuse the quantization with any required layout transposition to eliminate extra memory round-trips
- **Fused quantize-GEMM**: Where possible, fuse the quantization into the leading edge of the GEMM kernel to eliminate a standalone kernel launch
- **Scale computation optimization**: Optimize the absmax reduction for scale factor computation — use warp-level reductions exploiting 64-wide wavefronts
- **Memory bandwidth optimization**: These kernels are memory-bandwidth bound — maximize HBM3E utilization with coalesced access patterns and appropriate prefetching
- **Block-wise quantization tuning**: Optimize group sizes (`group_k`, `group_n`) for MI355X L2 cache (4 MB per XCD) and register file
- **Occupancy optimization**: Minimize register pressure to maximize concurrent wavefronts per CU
- **Kernel launch overhead reduction**: Consider batching multiple quantization operations into a single kernel launch

### 2. Tuned Configurations

```json
{
  "BLOCK_SIZE": <value>,
  "GROUP_K": <value>,
  "GROUP_N": <value>,
  "num_warps": <value>,
  "VECTOR_SIZE": <value>
}
```

## Deliverables

1. **Modified quantization kernel files** with CDNA4/gfx950 optimizations
2. **Tuning configs** for different quantization granularities (per-tensor, per-token, block-wise)
3. **Summary** of changes and expected impact on end-to-end inference latency

## Validation with Magpie

### Kernel-level:

```yaml
kernel:
  id: "fp8_quant_mi355x_optimized"
  type: hip
  source_files:
    - "./quantization_kernels.py"
  testcase_command: "python test_fp8_quant.py"
  env:
    HIP_VISIBLE_DEVICES: "0"
```

```bash
magpie analyze --kernel-config quant_kernel_config.yaml
magpie compare baseline_quant.py optimized_quant.py
```

### Key metrics:
- **Quantization throughput**: GB/s of data quantized
- **Kernel execution time**: us per quantization call
- **Memory bandwidth utilization**: % of peak 8 TB/s
- **End-to-end impact**: reduction in total inference latency from faster quantization
