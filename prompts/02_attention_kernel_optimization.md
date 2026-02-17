# Prompt: Optimize Attention Kernel for MI355X (FP8 w8a8, DeepSeek R1)

## Task

You are an expert GPU kernel engineer. Your task is to optimize the **attention kernel** used in SGLang's inference engine for the **DeepSeek R1** model, targeting the **AMD Instinct MI355X** GPU. The optimization must include **both kernel code modifications and tuned configurations**.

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
- **Wavefront width**: 64 (CDNA4 wavefronts are 64-wide)

## Source Kernel

The baseline attention kernels in SGLang:

```
Repository: https://github.com/sgl-project/sglang
Paths:
  - python/sglang/srt/layers/attention/triton_ops/
  - python/sglang/srt/layers/attention/
```

Look for Triton-based attention kernels, FlashAttention integration, and any ROCm-specific attention backends (e.g., composable_kernel, CK-based FlashAttention, Triton FlashAttention).

## Model & Workload

- **Model**: DeepSeek R1
  - Multi-Head Latent Attention (MLA) — not standard MHA/GQA
  - Compressed KV cache via latent projection
  - KV compression ratio significantly reduces memory footprint
  - Absorption of up-projection into attention weights
- **Precision**: FP8 w8a8
- **Input tokens**: 1024
- **Output tokens**: 1024
- **Max sequence length**: 131072

## Optimization Requirements

### 1. Kernel Code Modifications

- **MLA-specific optimizations**: DeepSeek R1 uses Multi-Head Latent Attention, not standard MHA. Optimize the latent projection and absorption computations for MI355X matrix cores
- **CDNA4 wavefront scheduling**: Optimize for 64-wide wavefronts — ensure attention tile sizes are multiples of 64 for full wavefront utilization
- **KV cache access patterns**: Optimize memory access for the compressed KV cache — exploit HBM3E bandwidth and Infinity Cache for KV lookups
- **Softmax numerical stability**: Ensure FP8 attention score computation maintains numerical stability with online softmax
- **Prefill vs decode specialization**: Create separate optimized code paths for prefill (compute-bound, 1024 tokens) and decode (memory-bound, sequential generation)
- **Block-sparse attention**: If applicable to DeepSeek R1's architecture, optimize sparse attention patterns for CDNA4
- **Register tiling**: Optimize register allocation for attention score accumulation given CDNA4's register file size per CU

### 2. Tuned Configurations

Produce tuned block sizes and scheduling parameters for the attention kernel:

```json
{
  "BLOCK_M": <value>,
  "BLOCK_N": <value>,
  "BLOCK_DMODEL": <value>,
  "num_warps": <value>,
  "num_stages": <value>,
  "waves_per_eu": <value>
}
```

## Deliverables

1. **Modified attention kernel files** with CDNA4/gfx950 optimizations, annotated with comments
2. **Tuning config** for MI355X with DeepSeek R1 MLA dimensions
3. **Summary** of changes, expected impact, and MI355X hardware rationale

## Validation with Magpie

### Kernel-level:

```bash
magpie analyze --kernel-config attention_kernel_config.yaml
magpie compare baseline_attention.py optimized_attention.py
```

### End-to-end:

```yaml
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
```

```bash
magpie benchmark --benchmark-config magpie_benchmark_config.yaml
```

### Key metrics:
- **Kernel-level**: attention kernel execution time (us), HBM bandwidth utilization (%), compute utilization (%)
- **End-to-end**: tokens/sec, TTFT, ITL, total latency for 1024-in/1024-out
