# AI Kernel Optimization Prompts

Prompts for LLM agents to optimize GPU inference kernels. Targeting **DeepSeek R1** on **AMD Instinct MI355X** (CDNA4, `gfx950`) with **FP8 w8a8** precision.

## Prompts

| # | Prompt | Scope |
|---|--------|-------|
| 01 | [Fused MoE Kernel Optimization](prompts/01_fused_moe_kernel_optimization.md) | Optimize the fused MoE Triton GEMM kernel — the single largest time contributor in DeepSeek R1 inference |
| 02 | [Attention Kernel Optimization](prompts/02_attention_kernel_optimization.md) | Optimize Multi-Head Latent Attention (MLA) kernels for prefill and decode |
| 03 | [Quantization Kernel Optimization](prompts/03_quantization_kernel_optimization.md) | Optimize FP8 quantization/dequantization kernels that run between every GEMM |
| 04 | [End-to-End Optimization](prompts/04_end_to_end_optimization.md) | Holistic optimization across all kernels, pipeline scheduling, and system config |
| 05 | [Iterative Optimization Agent](prompts/05_iterative_kernel_optimization_agent.md) | Autonomous agent loop: profile → identify bottleneck → modify kernel → measure → repeat |

## Common Parameters

All prompts share these specifications:

```
GPU:             AMD Instinct MI355X (CDNA4, gfx950)
CUs:             256 (8 XCDs x 32 CUs)
Memory:          288 GB HBM3E @ 8 TB/s
FP8 Peak:        10.1 PFLOPS
Model:           DeepSeek R1 (671B params, ~37B active)
Precision:       FP8 w8a8
Input tokens:    1024
Output tokens:   1024
Parallelism:     TP=8 (8 GPUs)
```

## Source Kernel

```
https://github.com/sgl-project/sglang
python/sglang/srt/layers/moe/fused_moe_triton/
```

## Evaluation Tool

[Magpie](https://github.com/AMD-AGI/Magpie) — GPU kernel evaluation framework from AMD-AGI.

```bash
pip install git+https://github.com/AMD-AGI/Magpie.git

# Kernel-level: analyze, compare
magpie analyze --kernel-config kernel_config.yaml
magpie compare baseline.py optimized.py

# End-to-end: benchmark DeepSeek R1
magpie benchmark --benchmark-config benchmark_config.yaml
```

## Key Principle

Every prompt requires **kernel code modifications**, not just tuned configurations. Config-only tuning is insufficient — the agent must modify Triton kernel source code with hardware-aware optimizations for CDNA4/gfx950.
